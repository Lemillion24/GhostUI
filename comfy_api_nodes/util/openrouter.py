"""Runs partner nodes on OpenRouter.

Partner nodes speak the request format of each provider. ``translate`` turns such a request into the matching
OpenRouter one, along with the function that turns OpenRouter's answer back into what the node expects.
"""

import base64
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from io import BytesIO
from typing import Any
from urllib.parse import urlparse

import folder_paths
from comfy_api.latest import InputImpl

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"
API_KEY_SETTING = "GhostUI.OpenRouter.ApiKey"

NOT_AVAILABLE = (
    "This node is not available through OpenRouter. "
    "Remove the OpenRouter API key to run it with a Comfy account instead."
)
KEY_NEEDED = (
    "This node needs an OpenRouter API key. Add it in Settings > OpenRouter or in the OPENROUTER_API_KEY "
    "environment variable, or sign in to a Comfy account."
)
FINISHED_VIDEO_STATUSES = ["completed", "failed", "cancelled", "expired"]

# Models the nodes still offer that OpenRouter only serves in a newer version.
_REPLACED_MODELS = {
    "google/gemini-2.5-pro": "google/gemini-2.5-pro-preview",
    "google/gemini-2.5-flash": "google/gemini-3.5-flash",
    "google/gemini-omni-flash-preview": "google/gemini-omni-1.1-flash",
    "x-ai/grok-imagine-image": "x-ai/grok-imagine-image-2.0",
    "x-ai/grok-imagine-image-pro": "x-ai/grok-imagine-image-2.0",
    "x-ai/grok-imagine-image-quality": "x-ai/grok-imagine-image-2.0",
    "bytedance-seed/seedream-4.0": "bytedance-seed/seedream-4.5",
}
_FLUX_MEGAPIXELS = {1: "1K", 2: "1.5K", 4: "2K", 8: "2.5K", 12: "3.5K", 16: "4K"}
_RESOLUTIONS = {
    **{"hd": "720p", "fhd": "1080p", "qhd": "2K", "uhd": "4K", "2k": "2K", "4k": "4K", "768sq": "768"},
    **{f"{megapixels}mp": tier for megapixels, tier in _FLUX_MEGAPIXELS.items()},
}
_FLUX_ASPECT_RATIOS = ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9", "9:21")
_OMNI_EXTEND_SECONDS = 8
_SEEDANCE_UNAVAILABLE = "OpenRouter serves Seedance 2.0 and later, without drafts. Use one of these models in a Seedance 2 node."


class NotOnOpenRouter(ValueError):
    """OpenRouter has no equivalent for the node, its model or one of its options."""


@dataclass
class OpenRouterCall:
    path: str  # relative to OPENROUTER_API_BASE, or the absolute polling URL of a video job
    body: dict[str, Any] | None  # None for a GET
    convert: Callable[[dict[str, Any]], dict[str, Any]]
    wait_for_video: bool = False


class DryRun(Exception):
    """Raised in place of sending ``call`` while ``dry_run`` is set, to know its price."""

    def __init__(self, cls: type, call: OpenRouterCall):
        super().__init__("The request was not sent.")
        self.cls = cls
        self.call = call


dry_run: ContextVar[bool] = ContextVar("openrouter_dry_run", default=False)

last_image_costs: dict[tuple, float] = {}
"""US dollars of the last image request per ``image_settings``: the price of token-billed models is not known before."""


def image_settings(body: dict[str, Any]) -> tuple:
    settings = ("model", "n", "size", "resolution", "aspect_ratio", "quality", "output_format", "frame_count")
    return *(body.get(k) for k in settings), len(body.get("input_references", []))


def get_setting(name: str) -> Any:
    settings_path = os.path.join(folder_paths.get_user_directory(), "default", "comfy.settings.json")
    if not os.path.isfile(settings_path):
        return None
    with open(settings_path, encoding="utf-8") as f:
        try:
            settings = json.load(f)
        except ValueError:  # the file is being rewritten, or corrupted: AppSettings ignores it too
            return None
    return settings.get(name)


def get_api_key() -> str | None:
    return os.environ.get(API_KEY_ENV, "").strip() or (get_setting(API_KEY_SETTING) or "").strip() or None


def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_api_key()}"}


def is_openrouter_url(url: str) -> bool:
    """Whether the API key may be sent to this URL. Video jobs live on regional hosts such as eu.openrouter.ai."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return url.startswith(f"{OPENROUTER_API_BASE}/") or (
        parsed.scheme == "https" and (host == "openrouter.ai" or host.endswith(".openrouter.ai"))
    )


def translate(method: str, path: str, data: dict[str, Any]) -> OpenRouterCall:
    """``data`` is the JSON body; the files of a multipart request are in it as data URLs, under their field name."""
    for route_method, pattern, handler in _ROUTES:
        match = re.fullmatch(pattern, path)
        if match and method == route_method:
            return handler(data, *match.groups())
    raise NotOnOpenRouter(NOT_AVAILABLE)


def fit_to_model(body: dict[str, Any], catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Drop the options the model would reject, and fail early when OpenRouter does not serve the model."""
    model = catalog.get(body["model"])
    if model is None:
        raise NotOnOpenRouter(f"OpenRouter does not serve the model {body['model']}. Select another model in the node.")
    supported = model.get("supported_parameters")
    if supported is None:  # video models have one flag per option
        dropped = [k for k in ("seed", "generate_audio") if k in body and model.get(k) is False]
        if body.get("duration") == -1 and -1 not in (model.get("supported_durations") or []):
            dropped.append("duration")  # -1 asks for an automatic length, which is also the default
    else:
        optional = ("seed", "n", "quality", "background", "output_format", "output_compression", "resolution")
        dropped = [k for k in optional if k in body and k not in supported]
    if dropped:
        logging.info("OpenRouter: %s does not support %s, ignoring.", body["model"], ", ".join(dropped))
    body = {k: v for k, v in body.items() if k not in dropped}
    if "n" in body and supported["n"].get("max"):
        body["n"] = min(body["n"], supported["n"]["max"])
    return body


def bytes_to_data_url(mime_type: str, data: bytes) -> str:
    return _data_url(mime_type, base64.b64encode(data).decode())


def _data_url(mime_type: str, data: str) -> str:
    return f"data:{mime_type};base64,{data}"


def _reference(kind: str, url: str) -> dict[str, Any]:
    return {"type": f"{kind}_url", f"{kind}_url": {"url": url}}


def _current_model(model: str) -> str:
    replacement = _REPLACED_MODELS.get(model)
    if replacement is None:
        return model
    logging.warning("OpenRouter does not serve %s, using %s instead.", model, replacement)
    return replacement


def _warn_ignored(model: str, data: dict[str, Any], *names: str) -> None:
    ignored = [name for name in names if data.get(name)]
    if ignored:
        logging.warning("OpenRouter does not support %s for %s, ignoring.", ", ".join(ignored), model)


def _set_options(body: dict[str, Any], provider: str, options: dict[str, Any]) -> None:
    options = {k: v for k, v in options.items() if v is not None}
    if options:
        body["provider"] = {"options": {provider: options}}


def _image_call(
    model: str,
    prompt: str | None,
    convert: Callable[[list[str]], dict[str, Any]],
    *,
    references: list[str] | None = None,
    provider: str = "",
    options: dict[str, Any] | None = None,
    **params,
) -> OpenRouterCall:
    body = {"model": _current_model(model), "prompt": prompt, **params}
    if body.get("resolution"):
        body["resolution"] = _RESOLUTIONS.get(body["resolution"].lower(), body["resolution"].upper())
    if references:
        body["input_references"] = [_reference("image", url) for url in references]
    body = {k: v for k, v in body.items() if v is not None}
    _set_options(body, provider, options or {})

    def _convert(response: dict[str, Any]) -> dict[str, Any]:
        return convert([
            image.get("url") or _data_url(image.get("media_type") or "image/png", image["b64_json"])
            for image in response["data"]
        ])

    return OpenRouterCall("/images", body, _convert)


def _url_list(urls: list[str]) -> dict[str, Any]:
    return {"created": int(time.time()), "data": [{"url": url} for url in urls]}


def _video_call(
    model: str,
    prompt: str | None,
    convert: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    frames: dict[str, str] | None = None,
    references: list[tuple[str, str]] | None = None,
    aspect_ratio: str | None = None,
    resolution: str | None = None,
    provider: str = "",
    options: dict[str, Any] | None = None,
    wait: bool = False,
    **params,
) -> OpenRouterCall:
    model = _current_model(model)
    for kind, url in references or []:
        if kind != "image" and url.startswith("data:") and not model.startswith("google/gemini-omni"):
            raise NotOnOpenRouter(
                f"OpenRouter only accepts {kind} inputs from public web links for {model}, "
                f"so a local {kind} cannot be sent. Use image inputs, or a Gemini Omni model for video inputs."
            )
    body = {"model": model, "prompt": prompt or None, **params}
    if aspect_ratio not in ("auto", "adaptive"):
        body["aspect_ratio"] = aspect_ratio
    if resolution:
        body["resolution"] = _RESOLUTIONS.get(resolution.lower(), resolution.lower())
    if frames:
        body["frame_images"] = [{**_reference("image", url), "frame_type": role} for role, url in frames.items()]
    if references:
        body["input_references"] = [_reference(kind, url) for kind, url in references]
    body = {k: v for k, v in body.items() if v is not None}
    _set_options(body, provider, options or {})
    return OpenRouterCall("/videos", body, convert, wait_for_video=wait)


def _task_id(job: dict[str, Any]) -> str:
    """The polling URL as an id: it names the job's regional host, and nodes put the id in a path."""
    return base64.urlsafe_b64encode(job["polling_url"].encode()).decode().rstrip("=")


def _poll_call(task_id: str, convert: Callable[[dict[str, Any]], dict[str, Any]]) -> OpenRouterCall:
    url = base64.urlsafe_b64decode(task_id + "=" * (-len(task_id) % 4)).decode()
    if not is_openrouter_url(url):
        raise ValueError("The task was not created by OpenRouter.")
    return OpenRouterCall(url, None, convert)


def _video_url(job: dict[str, Any]) -> str:
    urls = job.get("urls") or job.get("unsigned_urls")
    if not urls:
        raise ValueError("OpenRouter finished the video but returned no download link.")
    return urls[0]


def _video_error(job: dict[str, Any]) -> str:
    return job.get("error") or f"The video job ended with the status '{job['status']}'."


def _status(job: dict[str, Any], queued: str, running: str, succeeded: str, failed: str) -> str:
    return {"pending": queued, "in_progress": running, "completed": succeeded}.get(job["status"], failed)


def _split_content(content: list[dict[str, Any]]) -> tuple[str, dict[str, str], list[tuple[str, str]]]:
    """Text, first and last frames, and references of a ByteDance or MiniMax ``content`` list."""
    prompt, frames, references = "", {}, []
    for item in content:
        if item["type"] == "text":
            prompt = item["text"]
        elif item["type"] == "draft_task":
            raise NotOnOpenRouter(_SEEDANCE_UNAVAILABLE)
        elif item.get("role") in ("first_frame", "last_frame"):
            frames[item["role"]] = item["image_url"]["url"]
        elif item["type"] == "image_url" and not item.get("role"):
            frames["first_frame"] = item["image_url"]["url"]
        else:
            references.append((item["type"].removesuffix("_url"), item[item["type"]]["url"]))
    return prompt, frames, references


def _native(data: dict[str, Any], endpoint: str) -> OpenRouterCall:
    return OpenRouterCall(f"/{endpoint.replace('-', '/')}", data, lambda r: r)


def _native_video(data: dict[str, Any]) -> OpenRouterCall:
    return OpenRouterCall("/videos", data, lambda job: {"url": _video_url(job)}, wait_for_video=True)


def _anthropic(data: dict[str, Any], model: str) -> OpenRouterCall:
    slug = re.sub(r"-(\d+)-(\d+)(-\d{8})?$", r"-\1.\2", model)
    return OpenRouterCall("/messages", {**data, "model": f"anthropic/{slug}"}, lambda r: r)


def _responses(data: dict[str, Any], model: str) -> OpenRouterCall:
    body = {k: v for k, v in data.items() if k not in ("store", "stream")}
    return OpenRouterCall("/responses", {**body, "model": model}, lambda r: r)


def _openai(data: dict[str, Any], model: str) -> OpenRouterCall:
    if "input" in data:
        return _responses(data, f"openai/{model}")
    if data.get("mask"):
        raise NotOnOpenRouter("OpenRouter does not support masks for GPT Image. Disconnect the mask.")
    return _image_call(
        f"openai/{model}",
        data["prompt"],
        _url_list,
        references=data.get("image"),
        size=None if data.get("size") == "auto" else data.get("size"),
        markup=_reference("image", data["markup"]) if data.get("markup") else None,
        provider="openai",
        options={"moderation": data.get("moderation"), "complexity": data.get("complexity")},
        **{k: data.get(k) for k in (
            "n", "quality", "background", "output_format", "output_compression", "frame_count", "frame_duration_ms",
        )},
    )


def _openai_responses(data: dict[str, Any]) -> OpenRouterCall:
    return _responses(data, f"openai/{data['model']}")


def _openai_images(data: dict[str, Any]) -> OpenRouterCall:
    images = data.get("image") or data.get("image[]")
    return _openai({**data, "image": images}, data["model"])


def _seed_llm(data: dict[str, Any], model: str) -> OpenRouterCall:
    return _responses(data, "bytedance-seed/" + re.sub(r"^seed-(\d)-(\d)-(\w+)-\d+$", r"seed-\1.\2-\3", model))


def _hunyuan_llm(data: dict[str, Any]) -> OpenRouterCall:
    body = {k: v for k, v in data.items() if k != "thinking"}
    body["model"] = f"tencent/{data['model']}"
    body["reasoning"] = {"enabled": data["thinking"]["type"] == "enabled"}
    return OpenRouterCall("/chat/completions", body, lambda r: r)


def _gemini_chat_part(part: dict[str, Any]) -> dict[str, Any]:
    if "text" in part:
        return {"type": "text", "text": part["text"]}
    if "inlineData" in part:
        mime_type = part["inlineData"]["mimeType"]
        url = _data_url(mime_type, part["inlineData"]["data"])
    else:
        mime_type, url = part["fileData"]["mimeType"], part["fileData"]["fileUri"]
    kind, subtype = mime_type.split("/")
    if kind == "audio":
        return {
            "type": "input_audio",
            "input_audio": {"data": url.partition(",")[2], "format": "mp3" if subtype == "mpeg" else subtype},
        }
    if kind == "text":
        return {"type": "text", "text": base64.b64decode(url.partition(",")[2]).decode("utf-8")}
    if kind == "application":
        return {"type": "file", "file": {"filename": f"document.{subtype}", "file_data": url}}
    return _reference(kind, url)


def _gemini_candidates(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}]}


def _gemini_image_part(url: str) -> dict[str, Any]:
    if not url.startswith("data:"):
        return {"fileData": {"fileUri": url, "mimeType": "image/png"}}
    header, _, data = url.partition(",")
    return {"inlineData": {"mimeType": header[len("data:"):].split(";")[0], "data": data}}


def _gemini_from_chat(response: dict[str, Any]) -> dict[str, Any]:
    message = response["choices"][0]["message"]
    parts = [{"text": message["content"]}] if message.get("content") else []
    parts += [_gemini_image_part(image["image_url"]["url"]) for image in message.get("images") or []]
    return _gemini_candidates(parts)


def _gemini(data: dict[str, Any], model: str) -> OpenRouterCall:
    config = data.get("generationConfig") or {}
    image_config = config.get("imageConfig") or {}
    if image_config.get("task"):
        raise NotOnOpenRouter("Gemini image upscaling and layer separation are not available through OpenRouter.")
    size = image_config.get("imageSize") or ""
    modalities = config.get("responseModalities") or []
    system = "\n".join(p["text"] for p in (data.get("systemInstruction") or {}).get("parts", []) if p.get("text"))
    model = "google/" + model.replace("gemini-nano-banana-pro-3", "gemini-nano-banana-3")

    if modalities == ["IMAGE"] or "x" in size:
        parts = [_gemini_chat_part(part) for content in data["contents"] for part in content["parts"]]
        texts = [system] if system else []
        texts += [part["text"] for part in parts if part["type"] == "text"]
        return _image_call(
            model,
            "\n\n".join(texts),
            lambda urls: _gemini_candidates([_gemini_image_part(url) for url in urls]),
            references=[part["image_url"]["url"] for part in parts if part["type"] == "image_url"],
            aspect_ratio=image_config.get("aspectRatio"),
            size=size or None,
            background=(image_config.get("background") or "auto").lower(),
        )

    messages = [{"role": "system", "content": system}] if system else []
    for content in data["contents"]:
        role = "assistant" if content["role"] == "model" else "user"
        messages.append({"role": role, "content": [_gemini_chat_part(part) for part in content["parts"]]})
    body = {
        "model": _current_model(model),
        "messages": messages,
        "temperature": config.get("temperature"),
        "top_p": config.get("topP"),
        "top_k": config.get("topK"),
        "max_tokens": config.get("maxOutputTokens"),
        "seed": config.get("seed"),
        "stop": config.get("stopSequences"),
    }
    if config.get("thinkingConfig"):
        body["reasoning"] = {"effort": config["thinkingConfig"]["thinkingLevel"].lower()}
    if "IMAGE" in modalities:
        body["modalities"] = ["image", "text"]
        options = {"aspect_ratio": image_config.get("aspectRatio"), "image_size": size}
        body["image_config"] = {k: v for k, v in options.items() if v}
    return OpenRouterCall("/chat/completions", {k: v for k, v in body.items() if v is not None}, _gemini_from_chat)


def _gemini_omni(data: dict[str, Any]) -> OpenRouterCall:
    config = data.get("generation_config") or {}
    output = data.get("response_format") or {}
    task = (config.get("video_config") or {}).get("task")
    media = [
        (part["type"], part.get("uri") or _data_url(part["mime_type"], part["data"]))
        for part in data["input"]
        if part["type"] != "text"
    ]
    params = {}
    if task == "edit":
        source = next(part for part in data["input"] if part["type"] == "video")
        duration = InputImpl.VideoFromFile(BytesIO(base64.b64decode(source["data"]))).get_duration()
        params = {"task": task, "duration": max(3, round(duration))}
    elif task == "extend":
        params = {"task": task, "duration": _OMNI_EXTEND_SECONDS}
    frames = {}
    if task == "image_to_video":
        frames = dict(zip(("first_frame", "last_frame"), (url for _, url in media)))
        media = media[2:]

    def _convert(job: dict[str, Any]) -> dict[str, Any]:
        video = {"type": "video", "uri": _video_url(job), "mime_type": "video/mp4"}
        return {"id": job["id"], "status": "completed", "steps": [{"type": "model_output", "content": [video]}]}

    return _video_call(
        f"google/{data['model']}",
        "\n".join(part["text"] for part in data["input"] if part["type"] == "text"),
        _convert,
        frames=frames,
        references=media,
        aspect_ratio=output.get("aspect_ratio"),
        resolution=output.get("resolution"),
        wait=True,
        **params,
    )


def _veo(data: dict[str, Any], model: str) -> OpenRouterCall:
    instance, params = data["instances"][0], data["parameters"]
    frames = {
        role: _data_url(instance[key]["mimeType"], instance[key]["bytesBase64Encoded"])
        for key, role in (("image", "first_frame"), ("lastFrame", "last_frame"))
        if instance.get(key)
    }
    options = {k: params[k] for k in ("negativePrompt", "personGeneration", "enhancePrompt") if params.get(k)}
    return _video_call(
        "google/" + re.sub(r"-generate(-\w+)?$", "", model),
        instance["prompt"],
        lambda job: {"name": _task_id(job)},
        frames=frames,
        aspect_ratio=params.get("aspectRatio"),
        resolution=params.get("resolution"),
        duration=params.get("durationSeconds"),
        generate_audio=params.get("generateAudio"),
        seed=params.get("seed"),
        provider="google-vertex",
        options={"parameters": options or None},
    )


def _veo_poll(data: dict[str, Any]) -> OpenRouterCall:
    name = data["operationName"]

    def _convert(job: dict[str, Any]) -> dict[str, Any]:
        if job["status"] not in FINISHED_VIDEO_STATUSES:
            return {"name": name, "done": False}
        if job["status"] != "completed":
            return {"name": name, "done": True, "error": {"code": 0, "message": _video_error(job)}}
        return {"name": name, "done": True, "response": {"videos": [{"gcsUri": _video_url(job)}]}}

    return _poll_call(name, _convert)


def _seedream(data: dict[str, Any]) -> OpenRouterCall:
    if data.get("layer_decomposition"):
        raise NotOnOpenRouter("Seedream layer separation is not available through OpenRouter.")
    version, tier = re.fullmatch(r"seedream-(\d-\d)(-[a-z]+)?-\d+", data["model"]).groups()
    if version.startswith("4"):
        model = f"seedream-{version.replace('-', '.')}"
    else:
        model = f"seedream-{version}{tier or ('-lite' if version == '5-0' else '')}"
    several = data.get("sequential_image_generation") == "auto"
    return _image_call(
        f"bytedance-seed/{model}",
        data["prompt"],
        lambda urls: {**_url_list(urls), "model": data["model"]},
        references=data.get("image"),
        size=data["size"],
        n=data["sequential_image_generation_options"]["max_images"] if several else None,
        seed=data.get("seed"),
        output_format=data.get("output_format"),
        background=data.get("background"),
    )


def _seedance(data: dict[str, Any]) -> OpenRouterCall:
    match = re.fullmatch(r"dreamina-seedance-(\d)-(\d)(-[a-z]+)?(-\d+)?", data["model"])
    if not match or data.get("draft"):
        raise NotOnOpenRouter(_SEEDANCE_UNAVAILABLE)
    prompt, frames, references = _split_content(data["content"])
    return _video_call(
        f"bytedance/seedance-{match[1]}.{match[2]}{match[3] or ''}",
        prompt,
        lambda job: {"id": _task_id(job)},
        frames=frames,
        references=references,
        aspect_ratio=data.get("ratio"),
        resolution=data.get("resolution"),
        duration=data.get("duration"),
        generate_audio=data.get("generate_audio"),
        seed=data.get("seed"),
        provider="seed",
        options={k: data.get(k) for k in ("watermark", "output_format", "omni_reference_task_type")},
    )


def _seedance_poll(data: dict[str, Any], task_id: str) -> OpenRouterCall:
    def _convert(job: dict[str, Any]) -> dict[str, Any]:
        status = _status(job, "queued", "running", "succeeded", "failed")
        task = {"id": task_id, "model": job.get("model") or "", "status": status}
        if status == "succeeded":
            task["content"] = {"video_url": _video_url(job)}
        elif status == "failed":
            task["error"] = {"code": job["status"], "message": _video_error(job)}
        return task

    return _poll_call(task_id, _convert)


def _xai_images(data: dict[str, Any]) -> OpenRouterCall:
    return _image_call(
        f"x-ai/{data['model']}",
        data["prompt"],
        _url_list,
        references=[image["url"] for image in data.get("images") or []],
        aspect_ratio=data.get("aspect_ratio"),
        resolution=data.get("resolution"),
        quality=data.get("quality"),
        n=data.get("n"),
        seed=data.get("seed"),
    )


def _xai_videos(data: dict[str, Any]) -> OpenRouterCall:
    if data.get("reference_audios"):
        raise NotOnOpenRouter("Grok voice references are not available through OpenRouter.")
    return _video_call(
        f"x-ai/{data['model']}",
        data["prompt"],
        lambda job: {"request_id": _task_id(job)},
        frames={"first_frame": data["image"]["url"]} if data.get("image") else None,
        references=[("image", image["url"]) for image in data.get("reference_images") or []],
        aspect_ratio=data.get("aspect_ratio"),
        resolution=data.get("resolution"),
        duration=data["duration"],
    )


def _xai_poll(data: dict[str, Any], task_id: str) -> OpenRouterCall:
    def _convert(job: dict[str, Any]) -> dict[str, Any]:
        status = _status(job, "queued", "pending", "done", "failed")
        if status != "done":
            return {"status": status, "error": _video_error(job) if status == "failed" else None}
        return {"status": status, "video": {"url": _video_url(job), "duration": 0}}

    return _poll_call(task_id, _convert)


def _wan(data: dict[str, Any], model: str) -> OpenRouterCall:
    params = data["parameters"]
    if model.startswith("wan3.0-video"):
        slug = model.replace("wan3.0-video", "wan-3.0")
    elif model.startswith("happyhorse"):
        slug = "-".join(model.split("-")[:2])
    else:
        slug = model
    frames, references = {}, []
    for media in data["input"].get("media") or []:
        if media["type"] in ("first_frame", "last_frame"):
            frames[media["type"]] = media["url"]
        else:
            kind = {"driving_audio": "audio", "first_clip": "video"}.get(media["type"], media["type"])
            references.append((kind.removeprefix("reference_"), media["url"]))

    def _convert(job: dict[str, Any]) -> dict[str, Any]:
        output = {"task_id": job["id"], "task_status": "SUCCEEDED", "video_url": _video_url(job)}
        return {"output": output, "request_id": job["id"]}

    return _video_call(
        f"alibaba/{slug}",
        data["input"].get("prompt"),
        _convert,
        frames=frames,
        references=references,
        aspect_ratio=params.get("ratio"),
        resolution=params.get("resolution"),
        duration=params.get("duration"),
        generate_audio=params.get("audio"),
        seed=params.get("seed"),
        provider="alibaba",
        options={k: params.get(k) for k in ("reference_task_type", "dynamic_range")},
        wait=True,
    )


def _minimax_video(data: dict[str, Any]) -> OpenRouterCall:
    prompt, frames, references = _split_content(data["content"])
    return _video_call(
        "minimax/hailuo-3",
        prompt,
        lambda job: {"task_id": _task_id(job)},
        frames=frames,
        references=references,
        aspect_ratio=data.get("ratio"),
        resolution=data["resolution"],
        duration=data["duration"],
        seed=data.get("seed"),
        provider="minimax",
        options={"aigc_watermark": data.get("aigc_watermark")},
    )


def _minimax_poll(data: dict[str, Any], task_id: str) -> OpenRouterCall:
    def _convert(job: dict[str, Any]) -> dict[str, Any]:
        status = _status(job, "queued", "running", "succeeded", "failed")
        task = {"id": task_id, "status": status}
        if status == "succeeded":
            task["content"] = {"url": _video_url(job)}
        elif status == "failed":
            task["error"] = {"code": job["status"], "message": _video_error(job)}
        return {"task": task}

    return _poll_call(task_id, _convert)


def _hailuo_max(data: dict[str, Any]) -> OpenRouterCall:
    frames = {"first_frame": data.get("image_url"), "last_frame": data.get("end_image_url")}
    references = [
        (kind, url)
        for kind in ("image", "video", "audio")
        for url in data.get(f"reference_{kind}_urls") or []
    ]
    return _video_call(
        "minimax/hailuo-3-max",
        data["prompt"],
        lambda job: {"request_id": _task_id(job)},
        frames={role: url for role, url in frames.items() if url},
        references=references,
        aspect_ratio=data.get("aspect_ratio"),
        resolution=data["resolution"],
        duration=data["duration"],
        seed=data.get("seed"),
    )


def _hailuo_max_status(data: dict[str, Any], task_id: str) -> OpenRouterCall:
    return _poll_call(task_id, lambda job: {
        "status": _status(job, "IN_QUEUE", "IN_PROGRESS", "COMPLETED", "FAILED"), "error": job.get("error"),
    })


def _hailuo_max_result(data: dict[str, Any], task_id: str) -> OpenRouterCall:
    return _poll_call(task_id, lambda job: {"video": {"url": _video_url(job)}})


def _minimax_images(data: dict[str, Any]) -> OpenRouterCall:
    return _image_call(
        f"minimax/{data['model'].lower()}",
        data["prompt"],
        lambda urls: {"data": [{"url": url, "revised_prompt": ""} for url in urls]},
        references=[image["image_url"] for image in data.get("images") or []],
        size=data.get("size"),
        resolution=data.get("area"),
        aspect_ratio=data.get("aspect_ratio"),
        output_format=data.get("output_format"),
        provider="minimax",
        options={"disable_prompt_enhanced": data.get("disable_prompt_enhanced")},
    )


def _bfl_result(url: str) -> dict[str, Any]:
    return {"id": "openrouter", "status": "Ready", "result": {"sample": url}}


def _flux_2(data: dict[str, Any], tier: str) -> OpenRouterCall:
    images = [data[k] for k in ("input_image", *(f"input_image_{i}" for i in range(2, 10))) if data.get(k)]
    upsampling = data.get("prompt_upsampling")
    return _image_call(
        f"black-forest-labs/flux.2-{tier}",
        data["prompt"],
        lambda urls: _bfl_result(urls[0]),
        references=[_data_url("image/png", image) for image in images],
        size=f"{data['width']}x{data['height']}",
        seed=data.get("seed"),
        output_format=data.get("output_format"),
        provider="black-forest-labs",
        options={
            "safety_tolerance": data.get("safety_tolerance"),
            "disable_pup": None if upsampling is None else not upsampling,
        },
    )


def _flux_3_image(data: dict[str, Any], version: str) -> OpenRouterCall:
    aspect_ratio, resolution = data["aspect_ratio"], data.get("resolution")
    if data.get("width"):  # FLUX 3 has no exact size on OpenRouter
        ratio = math.log(data["width"] / data["height"])
        aspect_ratio = min(
            _FLUX_ASPECT_RATIOS, key=lambda r: abs(ratio - math.log(int(r.split(":")[0]) / int(r.split(":")[1])))
        )
        megapixels = data["width"] * data["height"] / 2**20
        resolution = _FLUX_MEGAPIXELS[min(_FLUX_MEGAPIXELS, key=lambda m: abs(m - megapixels))]
        logging.warning("OpenRouter has no exact size for FLUX 3, using %s at %s.", resolution, aspect_ratio)
    quality = {"fast": "low", "quality": "high"}.get(data.get("mode"))
    return _image_call(
        f"black-forest-labs/flux-{version.replace('.', '-')}-image",
        data["prompt"],
        lambda urls: _bfl_result(urls[0]),
        references=data.get("images"),
        aspect_ratio=aspect_ratio,
        resolution=resolution,
        quality=quality,
        output_format=data.get("output_format"),
        provider="black-forest-labs",
        options={k: data.get(k) for k in ("safety_tolerance", "grounding", "mask", "bounding_boxes")},
    )


def _flux_3_video(data: dict[str, Any], version: str) -> OpenRouterCall:
    references = [(reference["type"], reference["url"]) for reference in data.get("references") or []]
    if data.get("start_video"):
        references.append(("video", data["start_video"]))
    images = [data["start_frame"]] if data.get("start_frame") else data.get("keyframes") or []
    if len(images) > 2 or any(not isinstance(image, str) for image in images):
        raise NotOnOpenRouter("OpenRouter only supports first and last frames for FLUX 3, not timed or extra keyframes.")
    return _video_call(
        f"black-forest-labs/flux-{version.replace('.', '-')}-video",
        data["prompt"],
        lambda job: _bfl_result(_video_url(job)),
        frames=dict(zip(("first_frame", "last_frame"), images)),
        references=references,
        aspect_ratio=data.get("aspect_ratio"),
        resolution=data["resolution"],
        duration=None if data["duration"] == "auto" else data["duration"],
        generate_audio=data.get("generate_audio"),
        quality={"fast": "low", "quality": "high"}.get(data.get("mode")),
        provider="black-forest-labs",
        options={"safety_tolerance": data.get("safety_tolerance")},
        wait=True,
    )


def _meta_images(data: dict[str, Any]) -> OpenRouterCall:
    size, aspect_ratio = data.get("size"), None
    if data["model"] == "muse-image-1.0":  # this version takes its ratio as "16x9"
        size, aspect_ratio = None, size.replace("x", ":") if size else None
    return _image_call(
        "meta/muse-image" if data["model"] == "muse-image-1.0" else "meta/muse-image-2",
        data["prompt"],
        _url_list,
        references=[image["image_url"] for image in data.get("images") or []],
        size=size,
        aspect_ratio=aspect_ratio,
        n=data.get("n"),
        output_format=data.get("output_format"),
    )


def _meta_video(data: dict[str, Any]) -> OpenRouterCall:
    references = [
        (kind, item[f"{kind}_url"])
        for kind in ("image", "video", "audio")
        for item in data.get(f"reference_{kind}s") or []
    ]
    if data.get("previous_video"):
        references.append(("video", data["previous_video"]["video_url"]))
    return _video_call(
        "meta/muse-video-2",
        data["prompt"],
        lambda job: {"id": _task_id(job)},
        references=references,
        aspect_ratio=data.get("ratio"),
        duration=data["duration"],
    )


def _meta_poll(data: dict[str, Any], task_id: str) -> OpenRouterCall:
    def _convert(job: dict[str, Any]) -> dict[str, Any]:
        status = _status(job, "queued", "in_progress", "completed", "failed")
        if status == "failed":
            return {"id": task_id, "status": status, "error": {"code": job["status"], "message": _video_error(job)}}
        return {"id": task_id, "status": status, "url": _video_url(job) if status == "completed" else None}

    return _poll_call(task_id, _convert)


def _krea_job(urls: list[str]) -> dict[str, Any]:
    return {"job_id": "openrouter", "status": "completed", "created_at": "", "result": {"urls": urls}}


def _krea_2(data: dict[str, Any], model: str) -> OpenRouterCall:
    return _image_call(
        f"krea/{model}",
        data["prompt"],
        _krea_job,
        aspect_ratio=data["aspect_ratio"],
        resolution=data["resolution"],
        seed=data.get("seed"),
        provider="krea",
        options={k: data.get(k) for k in ("creativity", "moodboards", "image_style_references")},
    )


def _krea_3(data: dict[str, Any]) -> OpenRouterCall:
    if not data.get("image_urls"):
        raise ValueError("OpenRouter only serves Krea 3 for image editing. Connect at least one image.")
    return _image_call(
        "krea/k3-edit",
        data["prompt"],
        _krea_job,
        references=data["image_urls"],
        aspect_ratio=data.get("aspect_ratio"),
        resolution=data["resolution"],
        seed=data.get("seed"),
        provider="krea",
        options={"thinking_mode": data["thinking_mode"], "regional_edit": data.get("regional_edit")},
    )


def _qwen_image(data: dict[str, Any], model: str) -> OpenRouterCall:
    params = data["parameters"]
    content = data["input"]["messages"][0]["content"]
    _warn_ignored(model, params, "negative_prompt")
    return _image_call(
        "qwen/" + model.replace("-3.0", "-3"),
        "\n".join(item["text"] for item in content if item.get("text")),
        lambda urls: {
            "request_id": "openrouter",
            "output": {"choices": [{"message": {"role": "assistant", "content": [{"image": url}]}} for url in urls]},
        },
        references=[item["image"] for item in content if item.get("image")],
        size=params["size"].replace("*", "x") if params.get("size") else None,
        n=params["n"],
        seed=params["seed"],
    )


def _hunyuan_image(data: dict[str, Any]) -> OpenRouterCall:
    content = data["messages"][0]["content"]
    return _image_call(
        f"tencent/{data['model']}",
        "\n".join(item["text"] for item in content if item["type"] == "text"),
        lambda urls: {"choices": [{"delta": {"image": {"url": url}}} for url in urls]},
        references=[item["image_url"]["url"] for item in content if item["type"] == "image_url"],
        size=data.get("size"),
    )


def _recraft_result(urls: list[str]) -> dict[str, Any]:
    return {"created": int(time.time()), "credits": 0, "data": [{"image_id": "", "url": url} for url in urls]}


def _recraft(data: dict[str, Any]) -> OpenRouterCall:
    if data.get("style_id"):
        raise NotOnOpenRouter("Saved Recraft styles are not available through OpenRouter. Clear style_id.")
    major, minor, tier = re.fullmatch(r"recraftv(\d)(?:_(\d))?((?:_\w+)?)", data["model"]).groups()
    model = f"recraft-v{major}{f'.{minor}' if minor else ''}{tier.replace('_', '-')}"
    style = data.get("style")
    if style == "vector_illustration" and major == "4":
        model, style = f"{model}-vector", None
    _warn_ignored(model, data, "negative_prompt", "substyle")
    return _image_call(
        f"recraft/{model}",
        data["prompt"],
        _recraft_result,
        references=data.get("style_reference_urls"),
        size=data.get("size"),
        n=data["n"],
        provider="recraft",
        options={"style": style, "controls": data.get("controls")},
    )


def _recraft_remove_background(data: dict[str, Any]) -> OpenRouterCall:
    return _image_call("recraft/remove-background", None, _recraft_result, references=data["image"])


_BYTEPLUS_TASKS = "/proxy/byteplus(?:-seedance2)?/api/v3/contents/generations/tasks"

_ROUTES: list[tuple[str, str, Callable[..., OpenRouterCall]]] = [
    ("POST", r"/v2/models/openrouter/(chat-completions|images)", _native),
    ("POST", r"/v2/models/openrouter/videos", _native_video),
    ("POST", r"/v2/models/anthropic/(.+)", _anthropic),
    ("POST", r"/v2/models/openai/(.+)", _openai),
    ("POST", r"/proxy/openai/v1/responses", _openai_responses),
    ("POST", r"/proxy/openai/images/(?:generations|edits)", _openai_images),
    ("POST", r"/v2/models/byteplus/(seed-\d-\d-\w+-\d+)", _seed_llm),
    ("POST", r"/proxy/tencent/v1/chat/completions", _hunyuan_llm),
    ("POST", r"/proxy/vertexai/gemini/(.+)", _gemini),
    ("POST", r"/proxy/gemini-interactions", _gemini_omni),
    ("POST", r"/proxy/veo/([^/]+)/generate", _veo),
    ("POST", r"/proxy/veo/[^/]+/poll", _veo_poll),
    ("POST", r"/proxy/byteplus/api/v3/images/generations", _seedream),
    ("POST", _BYTEPLUS_TASKS, _seedance),
    ("GET", _BYTEPLUS_TASKS + r"/([^/]+)", _seedance_poll),
    ("POST", r"/proxy/xai/v1/images/(?:generations|edits)", _xai_images),
    ("POST", r"/proxy/xai/v1/videos/generations", _xai_videos),
    ("GET", r"/proxy/xai/v1/videos/([^/]+)", _xai_poll),
    ("POST", r"/v2/models/wan/(wan3\.0-video.*|happyhorse-.+|happywan.*)", _wan),
    ("POST", r"/proxy/minimax/v2/video_generation", _minimax_video),
    ("GET", r"/proxy/minimax/v2/query/video_generation/([^/]+)", _minimax_poll),
    ("POST", r"/proxy/fal/minimax/h3-max/(?:text|image|reference)-to-video", _hailuo_max),
    ("GET", r"/proxy/fal/minimax/h3-max/requests/([^/]+)/status", _hailuo_max_status),
    ("GET", r"/proxy/fal/minimax/h3-max/requests/([^/]+)", _hailuo_max_result),
    ("POST", r"/proxy/minimax/v1/images/(?:generations|edits)", _minimax_images),
    ("POST", r"/v2/models/bfl/flux-2-(pro|max)", _flux_2),
    ("POST", r"/v2/models/bfl/flux-(3|3\.1)-image", _flux_3_image),
    ("POST", r"/v2/models/bfl/flux-(3|3\.1)-video", _flux_3_video),
    ("POST", r"/proxy/meta/v1/images/(?:generations|edits)", _meta_images),
    ("POST", r"/proxy/meta/v1/videos", _meta_video),
    ("GET", r"/proxy/meta/v1/videos/([^/]+)", _meta_poll),
    ("POST", r"/v2/models/krea/(krea-2-.+)", _krea_2),
    ("POST", r"/v2/models/krea/krea-3", _krea_3),
    ("POST", r"/v2/models/qwen/(qwen-image-3\.0.*)", _qwen_image),
    ("POST", r"/proxy/tencent/v1/wand/hunyuan-image/v35-generation", _hunyuan_image),
    ("POST", r"/proxy/recraft/image_generation", _recraft),
    ("POST", r"/proxy/recraft/images/removeBackground", _recraft_remove_background),
]
