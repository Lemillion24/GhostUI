"""What OpenRouter charged today, the daily budget that stops the requests to it, and the videos already paid.

A request first counts for its estimate, then for what OpenRouter charged. One that is interrupted keeps its estimate,
as OpenRouter may still bill it.
"""

import datetime
import hashlib
import json
import os
import threading
import time
from typing import Any

import folder_paths

from . import openrouter

DAILY_BUDGET_SETTING = "GhostUI.OpenRouter.DailyBudget"
_VIDEO_LIFETIME = 24 * 3600  # OpenRouter deletes a video 24 hours after finishing it

_lock = threading.Lock()  # nodes of concurrent workflows run in different threads


class OverBudget(ValueError):
    pass


def daily_budget() -> float:
    """US dollars, or 0 without a limit."""
    return float(openrouter.get_setting(DAILY_BUDGET_SETTING) or 0)


def _read(name: str) -> dict[str, Any]:
    path = os.path.join(folder_paths.get_system_user_directory("openrouter"), name)
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write(name: str, content: dict[str, Any]) -> None:
    path = os.path.join(folder_paths.get_system_user_directory("openrouter"), name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{path}.tmp", "w", encoding="utf-8") as f:
        json.dump(content, f)
    os.replace(f"{path}.tmp", path)


def _load() -> dict[str, float]:
    """The cost of each request of the day."""
    spending = _read("spending.json")
    return spending["costs"] if spending.get("date") == datetime.date.today().isoformat() else {}


def _save(costs: dict[str, float]) -> None:
    _write("spending.json", {"date": datetime.date.today().isoformat(), "costs": costs})


def _load_videos() -> dict[str, dict[str, Any]]:
    """The video job of each request that OpenRouter still keeps."""
    oldest = time.time() - _VIDEO_LIFETIME
    return {request: job for request, job in _read("videos.json").items() if job["sent"] > oldest}


def spent_today() -> float:
    with _lock:
        return sum(_load().values())


def reserve(request_id: str, estimate: float) -> None:
    """Count a request that is about to be sent, or refuse it when it does not fit in the budget."""
    budget = daily_budget()
    with _lock:
        costs = _load()
        spent = sum(costs.values())
        if budget and (spent >= budget or spent + estimate > budget):
            raise OverBudget(
                f"The daily OpenRouter budget is ${budget:.2f}. ${spent:.2f} is already used and this request may cost "
                f"${estimate:.2f}. Change the budget in Settings > OpenRouter."
            )
        costs[request_id] = estimate
        _save(costs)


def record(request_id: str, cost: float) -> None:
    """Replace the estimate of a request by its real cost."""
    with _lock:
        _save({**_load(), request_id: cost})


def rename(request_id: str, new_id: str) -> None:
    with _lock:
        costs = _load()
        costs[new_id] = costs.pop(request_id, 0.0)
        _save(costs)


def video_request(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps([openrouter.get_api_key(), body], sort_keys=True).encode()).hexdigest()


def find_video(request: str) -> str | None:
    """The polling URL of the job already sent for a request."""
    with _lock:
        job = _load_videos().get(request)
    return job and job["polling_url"]


def keep_video(request: str, polling_url: str) -> None:
    with _lock:
        _write("videos.json", {**_load_videos(), request: {"polling_url": polling_url, "sent": time.time(), "counted": False}})


def record_video(polling_url: str, cost: float) -> float:
    """Count a finished video, and return what it adds: nothing when an earlier run already counted it."""
    with _lock:
        videos = _load_videos()
        jobs = [job for job in videos.values() if job["polling_url"] == polling_url]
        if any(job["counted"] for job in jobs):
            return 0.0
        for job in jobs:
            job["counted"] = True
        _write("videos.json", videos)
        _save({**_load(), polling_url: cost})
    return cost
