import asyncio
import inspect
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import av
import pytest
import torch
from aiohttp import web
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths
from app.mcp import server as mcp
from app.mcp import tools

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKFLOW = {"1": {"class_type": "PaidNode", "inputs": {}}}


def call(name, **arguments):
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    result = asyncio.run(mcp._call_tool(message))["result"]
    return result["isError"], result["content"][0]


@pytest.fixture
def ghostui(monkeypatch):
    queued = []
    instance = SimpleNamespace(
        number=0,
        node_replace_manager=SimpleNamespace(apply_replacements=lambda workflow: None),
        prompt_queue=SimpleNamespace(put=queued.append),
        sockets_metadata={},
        queued=queued,
    )
    monkeypatch.setattr(mcp.PromptServer, "instance", instance, raising=False)
    return instance


@pytest.mark.parametrize("tool", tools.TOOLS, ids=lambda tool: tool["name"])
def test_schema_matches_the_handler(tool):
    parameters = inspect.signature(mcp._HANDLERS[tool["name"]]).parameters
    assert set(tool["inputSchema"]["properties"]) == set(parameters)
    assert set(tool["inputSchema"]["required"]) == {n for n, p in parameters.items() if p.default is p.empty}


def test_handlers_are_all_offered():
    assert set(mcp._HANDLERS) == {tool["name"] for tool in tools.TOOLS}


@pytest.mark.parametrize("limit, price, allow_unknown_cost, error", [
    (0, {"text": "~$0.10", "max": 0.1}, False, "allows $0.00"),
    (0, {"text": "$1/1M tokens"}, True, "allows $0.00"),
    (0.05, {"text": "~$0.10", "max": 0.1}, True, "allows $0.05"),
    (1, {"text": "$1/1M tokens"}, False, "not known"),
    (1, {"text": "$1/1M tokens"}, True, None),
    (1, {"text": "~$0.10", "max": 0.1}, False, None),
])
def test_paid_workflows_stay_under_the_limit(ghostui, monkeypatch, limit, price, allow_unknown_cost, error):
    async def validate_prompt(*_):
        return True, None, ["1"], {}

    async def prompt_prices(_):
        return {"1": price}

    monkeypatch.setitem(mcp.nodes.NODE_CLASS_MAPPINGS, "PaidNode", type("PaidNode", (), {"API_NODE": True}))
    monkeypatch.setattr(mcp.execution, "validate_prompt", validate_prompt)
    monkeypatch.setattr(mcp, "prompt_prices", prompt_prices)
    monkeypatch.setattr(mcp.openrouter, "get_api_key", lambda: "sk-or-key")
    monkeypatch.setattr(mcp.openrouter, "get_setting", lambda name: limit)

    is_error, content = call("run_workflow", workflow=WORKFLOW, allow_unknown_cost=allow_unknown_cost)

    assert is_error == (error is not None)
    if error:
        assert error in content["text"]
        assert ghostui.queued == []
    else:
        assert ghostui.queued[0][1] == json.loads(content["text"])["prompt_id"]


def test_interface_format_is_explained(ghostui):
    is_error, content = call("check_workflow", workflow={"nodes": [], "links": []})
    assert is_error and "open_workflow" in content["text"]


def test_files_outside_of_the_directory_are_refused(tmp_path, monkeypatch):
    (tmp_path / "output").mkdir()
    (tmp_path / "secret.png").write_bytes(b"")
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path / "output"))
    for file in ({"filename": "../secret.png"}, {"filename": "secret.png", "subfolder": ".."},
                 {"filename": str(tmp_path / "secret.png")}, {"filename": "secret.png", "type": "user"}):
        is_error, content = call("view_output", **file)
        assert is_error and "There is no file" in content["text"]


def test_video_preview_and_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path))
    with av.open(str(tmp_path / "video.mp4"), "w", options={"movflags": "use_metadata_tags"}) as container:
        container.metadata["prompt"] = json.dumps(WORKFLOW)
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height = 64, 32
        for i in range(20):
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 32), (i * 12, 0, 0)))
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    grid = mcp._video_frames(str(tmp_path / "video.mp4"))
    assert grid.size == (128, 64)
    reds = [grid.getpixel((x, y))[0] for y in (16, 48) for x in (32, 96)]
    assert reds == sorted(reds) and reds[3] - reds[0] > 100
    assert call("view_output", filename="video.mp4")[1]["type"] == "image"
    assert json.loads(call("read_workflow", filename="video.mp4")[1]["text"]) == {"workflow": WORKFLOW}


def test_the_last_browser_tab_answers(ghostui):
    ghostui.sockets_metadata = {
        "old": {"feature_flags": {"a": 1}}, "tab": {"feature_flags": {"a": 1}}, "script": {"feature_flags": {}},
    }

    async def send(event, data, sid):
        assert (event, sid, data["action"]) == ("mcp_request", "tab", "read")
        mcp._interface_replies[data["request_id"]].set_result({"name": "cat", "workflow": WORKFLOW})

    ghostui.send = send
    assert json.loads(call("read_workflow")[1]["text"]) == {"name": "cat", "workflow": WORKFLOW}
    assert mcp._interface_replies == {}


def test_missing_browser_tab_is_explained(ghostui):
    is_error, content = call("read_workflow")
    assert is_error and "not open in a browser" in content["text"]


@pytest.mark.asyncio
async def test_http_transport(aiohttp_client):
    app = web.Application()
    app.router.add_post("/api/mcp", mcp._post)
    client = await aiohttp_client(app)
    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    assert await (await client.post("/api/mcp", json=ping)).json() == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert (await client.post("/api/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})).status == 202
    assert (await client.post("/api/mcp", json=ping, headers={"Origin": "http://127.0.0.1:8188"})).status == 403


@pytest.mark.asyncio
async def test_launcher_answers_before_ghostui_runs(aiohttp_server):
    without_mcp = await aiohttp_server(web.Application())
    messages = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "system_info", "arguments": {}}},
    ]
    launcher = await asyncio.create_subprocess_exec(
        sys.executable, os.path.join(ROOT, "mcp_launcher.py"), "--port", str(without_mcp.port),
        cwd=os.path.dirname(ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    launcher.stdin.write("".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in messages).encode())
    replies = [json.loads(await launcher.stdout.readline()) for _ in range(3)]
    launcher.stdin.close()
    assert await launcher.wait() == 0
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert len(replies[1]["result"]["tools"]) == len(tools.TOOLS)
    assert "without --enable-mcp" in replies[2]["result"]["content"][0]["text"]


def test_launcher_does_not_load_ghostui():
    code = "import sys, app.mcp.tools; sys.exit('torch' in sys.modules or 'nodes' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
