"""Prices of the partner nodes on OpenRouter, shown in the interface by web/openrouter.js.

A node is run up to the point where it would send its request. The request holds the model and the settings that
decide the price, and it is never sent.
"""

import asyncio
import functools
import json
import logging
import re
from io import BytesIO
from typing import Any

import torch
from aiohttp import web

import execution
import nodes
from comfy_api.latest import IO, InputImpl, Types, _io
from comfy_execution.graph import get_input_info
from comfy_execution.graph_utils import is_link

from . import openrouter
from .client import ApiEndpoint, openrouter_catalog, sync_op_raw

_PIXELS = {"360p": 640 * 360, "480p": 864 * 496, "720p": 1280 * 720, "1080p": 1920 * 1080, "4k": 3840 * 2160}
_MEGAPIXELS = {"1k": 1, "1.5k": 2, "2k": 4, "2.5k": 8, "3.5k": 12, "4k": 16}
_QUALITIES = {"low", "medium", "high"}
_QUALIFIERS = {"768", *_QUALITIES, *_MEGAPIXELS}
_VIDEO_SECOND = ("duration_seconds", "video_output_seconds", "cents_per_video_output_second", "cents_per_second_output")
_VIDEO_REFERENCE_SECOND = ("cents_per_second_reference", "reference_duration_seconds")
_VIDEO_REFERENCE_IMAGE = ("cents_per_image_input", "reference_images", "reference_input_images")

_image_prices: dict[str, list[dict[str, Any]]] = {}


def _dollars(amount: float) -> str:
    text = f"{amount:.4f}".rstrip("0")
    return "$" + text + "0" * (2 - len(text.partition(".")[2]))


def _estimate(low: float, high: float) -> dict[str, Any]:
    text = _dollars(low) if low == high else f"{_dollars(low)}-{_dollars(high)[1:]}"
    return {"text": f"~{text}", "min": low, "max": high}


def _video_rate(skus: dict[str, str], prefixes: tuple[str, ...], qualifiers: set[str]) -> float | None:
    """US dollars per unit of the most specific price line that applies to the request."""
    matches = []
    for name, value in skus.items():
        prefix = next((p for p in prefixes if name == p or name.startswith(f"{p}_")), None)
        if prefix is None:
            continue
        found = set(re.findall(r"with(?:out)?_audio|with_video_input|[^_]+", name.removeprefix(prefix)))
        if found <= qualifiers:
            matches.append((len(found), float(value) / (100 if name.startswith("cents_") else 1)))
    return max(matches)[1] if matches else None


def video_price(body: dict[str, Any], skus: dict[str, str]) -> dict[str, Any] | None:
    references = body.get("input_references", [])
    resolution = body.get("resolution", "720p").lower()
    qualifiers = {resolution, body.get("quality", "high")}
    qualifiers.add("without_audio" if body.get("generate_audio") is False else "with_audio")
    if any(reference["type"] == "video_url" for reference in references):
        qualifiers.add("with_video_input")

    rate = _video_rate(skus, _VIDEO_REFERENCE_SECOND, qualifiers) if references else None
    rate = rate or _video_rate(skus, _VIDEO_SECOND, qualifiers)
    if rate is None:
        token_rate = _video_rate(skus, ("video_tokens",), qualifiers)
        if token_rate is None or resolution not in _PIXELS:
            return None
        rate = token_rate * _PIXELS[resolution] * 24 / 1024
    if not body.get("duration"):
        return {"text": f"~{_dollars(rate)}/s"}
    images = sum(reference["type"] == "image_url" for reference in references)
    price = rate * body["duration"] + images * (_video_rate(skus, _VIDEO_REFERENCE_IMAGE, set()) or 0)
    price += len(body.get("frame_images", [])) * (_video_rate(skus, ("cents_per_image_input",), set()) or 0)
    return _estimate(price, price)


def image_price(body: dict[str, Any], lines: list[dict[str, Any]]) -> dict[str, Any] | None:
    output = [line for line in lines if line["billable"] == "output_image"]
    token_line = next((line for line in output if line["unit"] == "token"), None)
    if token_line:
        last_cost = openrouter.last_image_costs.get(openrouter.image_settings(body))
        if last_cost:
            return _estimate(last_cost, last_cost)
        return {"text": f"{_dollars(token_line['cost_usd'] * 1e6)}/1M image tokens"}

    resolution = body.get("resolution", "1K").lower()
    known, unsure = [], []
    for line in output:
        price = line["cost_usd"] * (_MEGAPIXELS.get(resolution, 1) if line["unit"] == "megapixel" else 1)
        qualifiers = set((line.get("variant") or "").split("_")) - {""}
        if qualifiers <= _QUALIFIERS:
            known.append((qualifiers, price))
        else:
            unsure.append(price)  # depends on something the request does not tell, such as the exact size
    # Without a quality in the request, assume "high", or any of them for the models that do not have it.
    for qualities in ({body.get("quality", "high")}, _QUALITIES):
        matches = [(len(qualifiers), price) for qualifiers, price in known if qualifiers <= {resolution, *qualities}]
        if matches:
            break
    else:
        return None
    most_specific = max(matches)[0]
    prices = [price for specificity, price in matches if specificity == most_specific]
    references = len(body.get("input_references", [])) * sum(
        line["cost_usd"] for line in lines
        if line["billable"] in ("input_image", "input_reference") and line["unit"] != "token" and not line.get("variant")
    )
    count = body.get("n", 1)
    return _estimate(min(prices) * count + references, max(prices + unsure) * count + references)


def text_price(body: dict[str, Any], pricing: dict[str, Any]) -> dict[str, Any]:
    prompt, completion = (float(pricing[k]) for k in ("prompt", "completion"))
    text = json.dumps(body, ensure_ascii=False)
    max_tokens = body.get("max_tokens") or body.get("max_output_tokens")
    # Media and web searches are not billed like text.
    has_media = "modalities" in body or re.search(r'"type": "(image|video|audio|file|input_(?!text))', text)
    if not max_tokens or has_media or "web_search_options" in body:
        return {"text": f"{_dollars(prompt * 1e6)} in, {_dollars(completion * 1e6)} out /1M tokens"}
    highest = len(text.encode()) * prompt + max_tokens * completion  # a token is at least one byte
    return {"text": f"up to {_dollars(highest)}", "min": 0.0, "max": highest}


async def _request_price(cls: type[IO.ComfyNode], call: openrouter.OpenRouterCall) -> dict[str, Any] | None:
    if call.body is None:
        return None
    model = call.body["model"]
    if call.path == "/videos":
        catalog = await openrouter_catalog(cls, call.path, model)
        return video_price(call.body, catalog[model]["pricing_skus"])
    if call.path == "/images":
        if model not in _image_prices:
            url = f"{openrouter.OPENROUTER_API_BASE}/images/models/{model}/endpoints"
            response = await sync_op_raw(cls, ApiEndpoint(url), final_label_on_success=None, monitor_progress=False)
            _image_prices[model] = response["endpoints"][0]["pricing"]
        return image_price(call.body, _image_prices[model])
    catalog = await openrouter_catalog(cls, "", model)
    if model not in catalog:
        raise openrouter.NotOnOpenRouter(f"OpenRouter does not serve the model {model}.")
    return text_price(call.body, catalog[model]["pricing"])


async def max_cost(cls: type[IO.ComfyNode], call: openrouter.OpenRouterCall) -> float:
    """US dollars, or 0 when only a rate is known."""
    price = await _request_price(cls, call)
    return price.get("max", 0.0) if price else 0.0


@functools.cache
def _black_video() -> bytes:
    """Encoded once: nodes send an MP4 file as it is, but encode anything else."""
    frames = torch.zeros(1, 720, 1280, 3).expand(24 * 5, -1, -1, -1)
    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=frames, audio=None, frame_rate=24))
    file = BytesIO()
    video.save_to(file, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    return file.getvalue()


def _placeholder(io_type: Any, options: dict[str, Any] | None) -> Any:
    """Stands for the result of a connected node, which is only known once the workflow runs."""
    if io_type == "IMAGE":
        return torch.zeros(1, 1024, 1024, 3)
    if io_type == "MASK":
        return torch.ones(1, 1024, 1024)
    if io_type == "AUDIO":
        return {"waveform": torch.zeros(1, 2, 44100 * 5), "sample_rate": 44100}
    if io_type == "VIDEO":
        return InputImpl.VideoFromFile(BytesIO(_black_video()))
    default = (options or {}).get("default")
    return "text" if io_type == "STRING" and not default else default


async def _node_price(node_id: str, class_def: type[IO.ComfyNode], inputs: dict[str, Any]) -> dict[str, Any] | None:
    valid_inputs = _io.get_finalized_class_inputs(class_def.INPUT_TYPES(), inputs)[0]
    values = {}
    for name, value in inputs.items():
        if is_link(value):
            io_type, _, options = get_input_info(class_def, name, valid_inputs)
            value = _placeholder(io_type, options)
        values[name] = value
    input_data, _, v3_data = execution.get_input_data(values, class_def, node_id)
    try:
        results = await execution._async_map_node_over_list(
            "", node_id, class_def, input_data, class_def.FUNCTION, v3_data=v3_data
        )
        await asyncio.gather(*(result for result in results if isinstance(result, asyncio.Task)))
    except openrouter.DryRun as request:
        return await _request_price(request.cls, request.call)
    return None


async def prompt_prices(prompt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Price of each partner node of an API prompt. ``min`` and ``max`` are missing when only a rate is known."""
    openrouter.dry_run.set(True)
    prices = {}
    for node_id, node in prompt.items():
        class_def = nodes.NODE_CLASS_MAPPINGS.get(node.get("class_type"))  # None when a custom node is missing
        if not getattr(class_def, "API_NODE", False):
            continue
        # An empty text is normal while a workflow is being edited, but most nodes refuse it.
        filled = {name: "text" if value == "" else value for name, value in node["inputs"].items()}
        for inputs in (node["inputs"], filled):
            try:
                price = await _node_price(node_id, class_def, inputs)
            except openrouter.NotOnOpenRouter:
                price = {"text": "Not on OpenRouter"}
            except Exception as e:  # whatever the node refuses, it will explain when the workflow runs
                logging.debug("No price for node %s: %s", node_id, e)
                continue
            if price:
                prices[node_id] = price
            break
    return prices


async def prices_route(request: web.Request) -> web.Response:
    prompt = await request.json()
    if not openrouter.get_api_key():
        return web.json_response({})
    # Nodes encode their images before the request, which would block the server.
    return web.json_response(await asyncio.to_thread(asyncio.run, prompt_prices(prompt)))
