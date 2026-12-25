"""Connects an MCP client such as Claude Code, Codex or Hermes to GhostUI, and starts GhostUI when it is not running.

Usage: python mcp_launcher.py [--port 8188] [other options of main.py]
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from filelock import FileLock

from app.mcp import tools

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(ROOT, "user", "mcp_launcher.log")
START_TIMEOUT = 180
CALL_TIMEOUT = 300

parser = argparse.ArgumentParser(description="MCP server that starts GhostUI when needed. Other options go to main.py.")
parser.add_argument("--port", type=int, default=8188)
args, ghostui_options = parser.parse_known_args()

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # a proxy cannot reach this machine
output_lock = threading.Lock()


def is_running() -> bool:
    try:
        socket.create_connection(("127.0.0.1", args.port), timeout=1).close()
    except OSError:
        return False
    return True


def start_ghostui() -> None:
    # Several agents may start at the same time.
    with FileLock(os.path.join(tempfile.gettempdir(), f"ghostui_mcp_{args.port}.lock")):
        if is_running():
            return
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        command = [sys.executable, os.path.join(ROOT, "main.py"), "--enable-mcp", "--port", str(args.port), *ghostui_options]
        with open(LOG_PATH, "w", encoding="utf-8") as log:
            # In its own session, so that it keeps running after the agent.
            process = subprocess.Popen(
                command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        deadline = time.monotonic() + START_TIMEOUT
        while not is_running():
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"GhostUI did not start. The reason is in {LOG_PATH}")
            time.sleep(0.5)


def call_tool(message: dict) -> dict:
    if not is_running():
        start_ghostui()
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/api/mcp", json.dumps(message).encode(), {"Content-Type": "application/json"}
    )
    try:
        with opener.open(request, timeout=CALL_TIMEOUT) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        if e.code in (404, 405):
            raise RuntimeError(f"GhostUI is running on port {args.port} without --enable-mcp. Restart it with this option, or close it.") from e
        raise


def send(message: dict) -> None:
    with output_lock:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()


def answer_call(message: dict) -> None:
    try:
        reply = call_tool(message)
    except Exception as e:
        reply = tools.tool_result(message, str(e), is_error=True)
    send(reply)


def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("method") == "tools/call":
            threading.Thread(target=answer_call, args=(message,), daemon=True).start()
        else:
            reply = tools.answer(message)
            if reply:
                send(reply)


if __name__ == "__main__":
    main()
