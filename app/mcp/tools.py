"""What GhostUI offers to MCP clients.

mcp_launcher.py answers with it while GhostUI is still starting, so this module must not import the rest of GhostUI.
"""

import base64
import json
from typing import Any

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = """\
GhostUI, based on ComfyUI, runs workflows of nodes that generate images, videos, audio and text.

A workflow is in API format: {"1": {"class_type": "NodeClass", "inputs": {"name": value}}}. A link to the output of \
another node is ["node id", output index]. At least one node must be an output node, such as SaveImage.

1. Start from list_workflows and open_workflow, or build a workflow with search_nodes and get_node.
2. Use check_workflow to get its errors and its price in US dollars. Tell the user the price of a paid workflow.
3. Use run_workflow, then get_job until the job is finished, and view_output to look at the result.

To use a local file, copy it to the input directory given by system_info and pass its name to a node such as LoadImage.\
"""

_WORKFLOW = {"type": "object", "description": "Workflow in API format."}
_FILE = {
    "filename": {"type": "string"},
    "subfolder": {"type": "string", "default": ""},
    "type": {"type": "string", "enum": ["output", "temp", "input"], "default": "output"},
}


def _tool(name: str, description: str, properties: dict[str, Any], required: tuple[str, ...] = (), **hints: bool) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False},
        "annotations": hints,
    }


TOOLS = [
    _tool(
        "system_info",
        "Version, device, directories, queue and spending limits of GhostUI.",
        {}, readOnlyHint=True,
    ),
    _tool(
        "search_nodes",
        "Search the available nodes by words of their name, category or description.",
        {"query": {"type": "string"}, "limit": {"type": "integer", "default": 20}},
        ("query",), readOnlyHint=True,
    ),
    _tool(
        "get_node",
        "Inputs and outputs of a node. For an input with several options, inputs that depend on the option are named "
        "\"input.name\" in a workflow. Pass option to see the inputs of one option.",
        {"node_class": {"type": "string"}, "option": {"type": "string"}},
        ("node_class",), readOnlyHint=True,
    ),
    _tool(
        "list_models",
        "Model files of a folder such as checkpoints or loras. Without a folder, the number of files in each folder.",
        {"folder": {"type": "string"}}, readOnlyHint=True,
    ),
    _tool(
        "check_workflow",
        "Validate a workflow and estimate its price, without running it.",
        {"workflow": _WORKFLOW}, ("workflow",), readOnlyHint=True,
    ),
    _tool(
        "run_workflow",
        "Add a workflow to the queue and return its prompt_id. Paid nodes are refused above the limit set by the user.",
        {
            "workflow": _WORKFLOW,
            "allow_unknown_cost": {
                "type": "boolean", "default": False,
                "description": "Run paid nodes whose price cannot be estimated. Only with the agreement of the user.",
            },
        },
        ("workflow",), readOnlyHint=False, destructiveHint=False, openWorldHint=True,
    ),
    _tool(
        "get_job",
        "Status, errors, files and texts of a job.",
        {
            "prompt_id": {"type": "string"},
            "wait_seconds": {"type": "number", "default": 0, "maximum": 50, "description": "Wait for the end of the job, 50 seconds at most."},
        },
        ("prompt_id",), readOnlyHint=True,
    ),
    _tool(
        "cancel_job",
        "Stop a running job or remove it from the queue.",
        {"prompt_id": {"type": "string"}}, ("prompt_id",), readOnlyHint=False, destructiveHint=True,
    ),
    _tool(
        "view_output",
        "Look at an image, or at four frames of a video.",
        _FILE, ("filename",), readOnlyHint=True,
    ),
    _tool(
        "list_workflows",
        "Search the templates and the workflows saved by the user.",
        {"query": {"type": "string", "default": ""}, "limit": {"type": "integer", "default": 20}}, readOnlyHint=True,
    ),
    _tool(
        "open_workflow",
        "Show a workflow in a new tab of the interface and return it in API format. Give either the source and name "
        "from list_workflows, or a workflow. GhostUI must be open in a browser.",
        {
            "source": {"type": "string", "enum": ["template", "saved"]},
            "name": {"type": "string", "description": "Also the title of the tab."},
            "workflow": _WORKFLOW,
        },
        ("name",), readOnlyHint=False, destructiveHint=False,
    ),
    _tool(
        "read_workflow",
        "A workflow in API format: the one of a job with prompt_id, the one saved in a PNG or video file with filename, "
        "or without either the one the user has open in the interface.",
        {"prompt_id": {"type": "string"}, **_FILE}, readOnlyHint=True,
    ),
]


def answer(message: dict[str, Any]) -> dict[str, Any] | None:
    """The reply to any message except tools/call, or None for a notification."""
    if "id" not in message:
        return None
    method = message.get("method")
    if method == "initialize":
        version = message["params"]["protocolVersion"]
        return result(message, {
            "protocolVersion": version if version in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "ghostui", "version": "1.0.0"},
            "instructions": INSTRUCTIONS,
        })
    if method == "ping":
        return result(message, {})
    if method == "tools/list":
        return result(message, {"tools": TOOLS})
    return {"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": f"Unknown method: {method}"}}


def result(message: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message["id"], "result": value}


def tool_result(message: dict[str, Any], value: Any, is_error: bool = False) -> dict[str, Any]:
    """``value`` is a text, the bytes of a JPEG image, or anything else to send as JSON."""
    if isinstance(value, bytes):
        content = {"type": "image", "data": base64.b64encode(value).decode(), "mimeType": "image/jpeg"}
    else:
        content = {"type": "text", "text": value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}
    return result(message, {"content": [content], "isError": is_error})
