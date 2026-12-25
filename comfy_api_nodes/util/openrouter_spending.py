"""What OpenRouter charged today, and the daily budget that stops the requests to it.

A request first counts for its estimate, then for what OpenRouter charged. One that is interrupted keeps its estimate,
as OpenRouter may still bill it.
"""

import datetime
import json
import os
import threading

import folder_paths

from . import openrouter

DAILY_BUDGET_SETTING = "GhostUI.OpenRouter.DailyBudget"

_lock = threading.Lock()  # nodes of concurrent workflows run in different threads


class OverBudget(ValueError):
    pass


def daily_budget() -> float:
    """US dollars, or 0 without a limit."""
    return float(openrouter.get_setting(DAILY_BUDGET_SETTING) or 0)


def _path() -> str:
    return os.path.join(folder_paths.get_system_user_directory("openrouter"), "spending.json")


def _load() -> dict[str, float]:
    """The cost of each request of the day."""
    if not os.path.isfile(_path()):
        return {}
    with open(_path(), encoding="utf-8") as f:
        spending = json.load(f)
    return spending["costs"] if spending["date"] == datetime.date.today().isoformat() else {}


def _save(costs: dict[str, float]) -> None:
    path = _path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{path}.tmp", "w", encoding="utf-8") as f:
        json.dump({"date": datetime.date.today().isoformat(), "costs": costs}, f)
    os.replace(f"{path}.tmp", path)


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
