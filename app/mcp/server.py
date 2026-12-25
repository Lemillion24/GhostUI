"""Runs the tools of app/mcp/tools.py for MCP clients, over the streamable HTTP transport."""

import asyncio
import inspect
import json
import logging
import mimetypes
import os
import time
import uuid
from io import BytesIO
from typing import Any

import av
from aiohttp import web
from PIL import Image

import comfy.model_management
import comfyui_version
import execution
import folder_paths
import nodes
from app.frontend_management import FrontendManager
from app.mcp import tools
from comfy_api_nodes.util import openrouter, openrouter_spending
from comfy_api_nodes.util.openrouter_prices import prompt_prices
from comfy_execution import jobs
from server import PromptServer, _remove_sensitive_from_queue

MAX_COST_SETTING = "GhostUI.OpenRouter.AgentMaxCost"
MAX_WAIT_SECONDS = 50
INTERFACE_TIMEOUT = 30
MAX_OPTIONS = 40
PREVIEW_SIZE = 1024

_interface_replies: dict[str, asyncio.Future] = {}


class ToolError(Exception):
    """Something the agent can fix or tell the user."""


def _node_class(node_class: str) -> type:
    if node_class not in nodes.NODE_CLASS_MAPPINGS:
        raise ToolError(f"There is no node {node_class}. Use search_nodes to find its class.")
    return nodes.NODE_CLASS_MAPPINGS[node_class]


def _max_cost() -> float:
    return float(openrouter.get_setting(MAX_COST_SETTING) or 0)


async def system_info() -> dict[str, Any]:
    server = PromptServer.instance
    device = comfy.model_management.get_torch_device()
    return {
        "version": comfyui_version.__version__,
        "device": comfy.model_management.get_torch_device_name(device),
        "memory_gb": round(comfy.model_management.get_total_memory(device) / 1024 ** 3, 1),
        "input_directory": folder_paths.get_input_directory(),
        "output_directory": folder_paths.get_output_directory(),
        "jobs_in_queue": server.prompt_queue.get_tasks_remaining(),
        "open_in_browser": bool(_interface_tabs()),
        "openrouter": {
            "has_key": openrouter.get_api_key() is not None,
            "max_dollars_per_workflow": _max_cost(),
            "daily_budget_dollars": openrouter_spending.daily_budget() or None,
            "spent_today_dollars": round(openrouter_spending.spent_today(), 4),
        },
    }


async def search_nodes(query: str, limit: int = 20) -> list[dict[str, Any]]:
    words = query.lower().split()
    found = []
    for name, node in nodes.NODE_CLASS_MAPPINGS.items():
        if getattr(node, "DEPRECATED", False) or getattr(node, "DEV_ONLY", False):
            continue
        title = nodes.NODE_DISPLAY_NAME_MAPPINGS.get(name, name)
        description = getattr(node, "DESCRIPTION", "")
        names = " ".join([name, title, *getattr(node, "SEARCH_ALIASES", [])]).lower()
        details = f"{getattr(node, 'CATEGORY', '')} {description}".lower()
        score = sum(3 if word in names else word in details for word in words)
        if score:
            summary = {"node_class": name, "title": title, "description": description[:200]}
            found.append((score, summary | ({"paid": True} if getattr(node, "API_NODE", False) else {})))
    found.sort(key=lambda match: -match[0])
    return [summary for _, summary in found[:limit]]


def _describe_input(spec: tuple, option: str | None) -> dict[str, Any]:
    io_type, options = spec[0], dict(spec[1]) if len(spec) > 1 else {}
    choices = io_type if isinstance(io_type, (list, tuple)) else options.pop("options", None)
    described = {"type": "COMBO" if isinstance(io_type, (list, tuple)) else io_type}
    described |= {k: options[k] for k in ("default", "min", "max", "tooltip") if options.get(k) is not None}
    if not choices:
        return described | {k: options[k] for k in ("template",) if k in options}
    if not isinstance(choices[0], dict):
        described["options"] = list(choices[:MAX_OPTIONS])
    else:  # each option of a dynamic combo has its own inputs
        described["options"] = [choice["key"] for choice in choices]
        for choice in choices:
            if choice["key"] == option:
                described["inputs_of_option"] = _describe_inputs(choice["inputs"], option)
    if len(choices) > len(described["options"]):
        described["more_options"] = len(choices) - MAX_OPTIONS
    return described


def _describe_inputs(inputs: dict[str, Any], option: str | None) -> dict[str, Any]:
    return {
        kind: {name: _describe_input(spec, option) for name, spec in inputs[kind].items()}
        for kind in ("required", "optional") if inputs.get(kind)
    }


async def get_node(node_class: str, option: str | None = None) -> dict[str, Any]:
    node = _node_class(node_class)
    types = [t if isinstance(t, str) else "COMBO" for t in node.RETURN_TYPES]
    names = getattr(node, "RETURN_NAMES", None) or types
    return {
        "node_class": node_class,
        "description": getattr(node, "DESCRIPTION", ""),
        "inputs": _describe_inputs(node.INPUT_TYPES(), option),
        "outputs": [{"index": i, "name": name, "type": io_type} for i, (name, io_type) in enumerate(zip(names, types))],
        "output_node": bool(getattr(node, "OUTPUT_NODE", False)),
        "paid": bool(getattr(node, "API_NODE", False)),
    }


async def list_models(folder: str | None = None) -> Any:
    if folder is None:
        counts = {name: len(folder_paths.get_filename_list(name)) for name in folder_paths.folder_names_and_paths if name != "custom_nodes"}
        return {name: count for name, count in counts.items() if count}
    if folder not in folder_paths.folder_names_and_paths:
        raise ToolError(f"There is no model folder {folder}.")
    return folder_paths.get_filename_list(folder)


async def _validate(workflow: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    """The id of the job to create, the output nodes to run and the errors."""
    if "nodes" in workflow or not all(isinstance(node, dict) and "inputs" in node for node in workflow.values()):
        raise ToolError(
            "The workflow is not in API format. For one saved from the interface, use open_workflow to convert it."
        )
    PromptServer.instance.node_replace_manager.apply_replacements(workflow)
    prompt_id = str(uuid.uuid4())
    valid, error, outputs, node_errors = await execution.validate_prompt(prompt_id, workflow, None)
    errors = [
        f"Node {node_id} ({info['class_type']}): {e['message']}. {e['details']}"
        for node_id, info in node_errors.items() for e in info["errors"]
    ]
    if not valid and not errors:
        errors = [f"{error['message']} {error['details']}"]
    return prompt_id, outputs, errors


async def _estimate(workflow: dict[str, Any]) -> dict[str, Any]:
    paid = {i for i, node in workflow.items() if getattr(_node_class(node["class_type"]), "API_NODE", False)}
    if not paid:
        return {"paid_nodes": {}, "max_dollars": 0.0, "unknown": []}
    if openrouter.get_api_key() is None:
        raise ToolError(openrouter.KEY_NEEDED)
    # Nodes encode their images to know their price, which would block the server.
    prices = await asyncio.to_thread(asyncio.run, prompt_prices(workflow))
    return {
        "paid_nodes": {i: prices.get(i, {}).get("text", "unknown price") for i in sorted(paid)},
        "max_dollars": round(sum(price.get("max", 0.0) for price in prices.values()), 4),
        "unknown": sorted(i for i in paid if "max" not in prices.get(i, {})),
    }


async def check_workflow(workflow: dict[str, Any]) -> dict[str, Any]:
    _, _, errors = await _validate(workflow)
    if errors:
        return {"valid": False, "errors": errors}
    return {"valid": True, "price": await _estimate(workflow), "max_dollars_allowed": _max_cost()}


async def run_workflow(workflow: dict[str, Any], allow_unknown_cost: bool = False) -> dict[str, Any]:
    prompt_id, outputs, errors = await _validate(workflow)
    if errors:
        raise ToolError("\n".join(errors))
    price = await _estimate(workflow)
    limit = _max_cost()
    if price["paid_nodes"] and (not limit or price["max_dollars"] > limit):
        raise ToolError(
            f"The user allows ${limit:.2f} per workflow and this one may cost ${price['max_dollars']:.4f}: "
            f"{json.dumps(price['paid_nodes'])}. Only the user can change this limit, in Settings > OpenRouter."
        )
    if price["unknown"] and not allow_unknown_cost:
        raise ToolError(
            f"The price of these nodes is not known before they run: {json.dumps(price['paid_nodes'])}. Set max_tokens "
            "on an OpenRouter LLM node, or ask the user before using allow_unknown_cost."
        )
    server = PromptServer.instance
    extra_data = {"create_time": int(time.time() * 1000), "comfy_usage_source": "ghostui-mcp"}
    server.prompt_queue.put((server.number, prompt_id, workflow, extra_data, outputs, {}))
    server.number += 1
    return {"prompt_id": prompt_id, "max_dollars": price["max_dollars"]}


def _find_job(prompt_id: str) -> dict[str, Any]:
    queue = PromptServer.instance.prompt_queue
    running, queued = (_remove_sensitive_from_queue(items) for items in queue.get_current_queue_volatile())
    job = jobs.get_job(prompt_id, running, queued, queue.get_history(prompt_id=prompt_id))
    if job is None:
        raise ToolError(f"There is no job {prompt_id}. GhostUI forgets its jobs when it restarts.")
    return job


async def get_job(prompt_id: str, wait_seconds: float = 0) -> dict[str, Any]:
    deadline = time.monotonic() + min(wait_seconds, MAX_WAIT_SECONDS)
    job = _find_job(prompt_id)
    while job["status"] in (jobs.JobStatus.PENDING, jobs.JobStatus.IN_PROGRESS) and time.monotonic() < deadline:
        await asyncio.sleep(0.5)
        job = _find_job(prompt_id)
    described = {"status": job["status"], "files": [], "texts": []}
    for node_outputs in job.get("outputs", {}).values():
        for items in node_outputs.values():
            for item in items if isinstance(items, (list, tuple)) else []:
                if isinstance(item, str):
                    described["texts"].append(item)
                elif isinstance(item, dict) and folder_paths.get_directory_by_type(item.get("type")):
                    file = {k: item.get(k, "") for k in ("filename", "subfolder", "type")}
                    directory = folder_paths.get_directory_by_type(file["type"])
                    file["path"] = os.path.join(directory, file["subfolder"], file["filename"])
                    described["files"].append(file)
    error = job.get("execution_error")
    if error:
        described["error"] = f"Node {error['node_id']} ({error['node_type']}): {error['exception_message'].strip()}"
    return described


async def cancel_job(prompt_id: str) -> dict[str, Any]:
    queue = PromptServer.instance.prompt_queue
    cancelled = queue.delete_queue_item(lambda item: item[1] == prompt_id) or queue.interrupt_if_running(prompt_id)
    return {"cancelled": cancelled}


def _file_path(filename: str, subfolder: str, type: str) -> str:
    directory = folder_paths.get_directory_by_type(type)
    path = os.path.join(directory or "", subfolder, filename)
    if directory is None or not folder_paths.is_within_directory(directory, path) or not os.path.isfile(path):
        raise ToolError(f"There is no file {os.path.join(subfolder, filename)} in the {type} directory.")
    return path


def _video_frames(path: str) -> Image.Image:
    """Four frames spread over the video, in a two by two grid."""
    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        for i in range(4):
            target = (container.duration or 0) / av.time_base * (i + 0.5) / 4
            container.seek(int(target * av.time_base))
            for frame in container.decode(stream):
                if frame.time is None or frame.time >= target:
                    break
            frames.append(frame.to_image())
    width, height = frames[0].size
    grid = Image.new("RGB", (width * 2, height * 2))
    for i, frame in enumerate(frames):
        grid.paste(frame, (i % 2 * width, i // 2 * height))
    return grid


def _preview(path: str) -> bytes:
    kind = (mimetypes.guess_type(path)[0] or "").split("/")[0]
    if kind not in ("image", "video"):
        raise ToolError(f"Only images and videos can be viewed. The file is {path}")
    image = _video_frames(path) if kind == "video" else Image.open(path)
    image.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
    data = BytesIO()
    image.convert("RGB").save(data, "JPEG", quality=85)
    return data.getvalue()


async def view_output(filename: str, subfolder: str = "", type: str = "output") -> bytes:
    return await asyncio.to_thread(_preview, _file_path(filename, subfolder, type))


def _saved_workflows() -> dict[str, str]:
    directory = os.path.join(folder_paths.get_public_user_directory("default"), "workflows")
    return {
        os.path.relpath(os.path.join(root, file), directory).replace(os.sep, "/").removesuffix(".json"): os.path.join(root, file)
        for root, _, files in os.walk(directory) for file in files if file.endswith(".json")
    }


async def list_workflows(query: str = "", limit: int = 20) -> list[dict[str, Any]]:
    found = [{"source": "saved", "name": name} for name in sorted(_saved_workflows())]
    with open(FrontendManager.template_asset_map()["index.json"], encoding="utf-8") as f:
        for category in json.load(f):
            for template in category["templates"]:
                keys = ("name", "title", "description", "models", "tags")
                found.append({"source": "template", **{k: template[k] for k in keys if k in template}})
    words = query.lower().split()
    return [w for w in found if all(word in json.dumps(w, ensure_ascii=False).lower() for word in words)][:limit]


def _interface_tabs() -> list[str]:
    """Browser tabs, oldest first. Other websocket clients do not send feature flags."""
    return [sid for sid, metadata in PromptServer.instance.sockets_metadata.items() if metadata["feature_flags"]]


async def _ask_interface(action: str, **data: Any) -> dict[str, Any]:
    tabs = _interface_tabs()
    if not tabs:
        raise ToolError("GhostUI is not open in a browser. Ask the user to open it, then try again.")
    request_id = uuid.uuid4().hex
    reply = _interface_replies[request_id] = asyncio.get_running_loop().create_future()
    try:
        await PromptServer.instance.send("mcp_request", {"request_id": request_id, "action": action, **data}, tabs[-1])
        answer = await asyncio.wait_for(reply, INTERFACE_TIMEOUT)
    except asyncio.TimeoutError:
        raise ToolError("The browser tab of GhostUI did not answer. Ask the user to bring it to the front, then try again.") from None
    finally:
        del _interface_replies[request_id]
    if "error" in answer:
        raise ToolError(f"The interface could not do it: {answer['error']}")
    return {"name": answer["name"], "workflow": answer["workflow"]}


async def open_workflow(name: str, source: str | None = None, workflow: dict[str, Any] | None = None) -> dict[str, Any]:
    if source is None:
        if workflow is None:
            raise ToolError("Give a source or a workflow.")
        return await _ask_interface("open", name=name, api_workflow=workflow)
    path = _saved_workflows().get(name) if source == "saved" else FrontendManager.template_asset_map().get(f"{name}.json")
    if path is None:
        raise ToolError(f"There is no {source} workflow {name}. Use list_workflows to find its name.")
    with open(path, encoding="utf-8") as f:
        return await _ask_interface("open", name=name, workflow=json.load(f))


def _embedded_workflow(path: str) -> dict[str, Any]:
    if (mimetypes.guess_type(path)[0] or "").startswith("video/"):
        with av.open(path) as container:
            prompt = container.metadata.get("prompt")
    else:
        with Image.open(path) as image:
            prompt = image.info.get("prompt")
    if prompt is None:
        raise ToolError("This file does not contain its workflow.")
    return json.loads(prompt)


async def read_workflow(prompt_id: str | None = None, filename: str | None = None, subfolder: str = "", type: str = "output") -> dict[str, Any]:
    if prompt_id is not None:
        job = _find_job(prompt_id)
        if "workflow" not in job:
            raise ToolError("The job is not finished.")
        return {"workflow": job["workflow"]["prompt"]}
    if filename is not None:
        return {"workflow": _embedded_workflow(_file_path(filename, subfolder, type))}
    return await _ask_interface("read")


_HANDLERS = {
    f.__name__: f for f in (
        system_info, search_nodes, get_node, list_models, check_workflow, run_workflow, get_job, cancel_job, view_output,
        list_workflows, open_workflow, read_workflow,
    )
}


async def _call_tool(message: dict[str, Any]) -> dict[str, Any]:
    name = message["params"]["name"]
    arguments = message["params"].get("arguments") or {}
    try:
        if name not in _HANDLERS:
            raise ToolError(f"There is no tool {name}.")
        try:
            inspect.signature(_HANDLERS[name]).bind(**arguments)
        except TypeError as e:
            raise ToolError(f"Wrong arguments: {e}.") from e
        return tools.tool_result(message, await _HANDLERS[name](**arguments))
    except ToolError as e:
        return tools.tool_result(message, str(e), is_error=True)
    except Exception as e:
        logging.exception("The MCP tool %s failed.", name)
        return tools.tool_result(message, f"{e.__class__.__name__}: {e}", is_error=True)


async def _post(request: web.Request) -> web.Response:
    # Only browsers send an origin, and a web page must not control GhostUI.
    if "Origin" in request.headers:
        return web.Response(status=403)
    message = await request.json()
    reply = await _call_tool(message) if message.get("method") == "tools/call" else tools.answer(message)
    return web.json_response(reply) if reply else web.Response(status=202)


async def _get(request: web.Request) -> web.Response:
    return web.Response(status=405)  # MCP: the server never sends messages on its own


async def _post_reply(request: web.Request) -> web.Response:
    body = await request.json()
    reply = _interface_replies.get(body["request_id"])
    if reply is None or reply.done():
        return web.Response(status=404)
    reply.set_result(body)
    return web.Response(status=200)


def add_routes(server: PromptServer) -> None:
    nodes.EXTENSION_WEB_DIRS["mcp"] = os.path.join(os.path.dirname(__file__), "web")
    server.app.router.add_post("/api/mcp", _post)
    server.app.router.add_get("/api/mcp", _get)
    server.app.router.add_post("/api/mcp/reply", _post_reply)
