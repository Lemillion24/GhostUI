import asyncio
import base64
import datetime
import json
import time
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web
from PIL import Image

import folder_paths
from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes import nodes_openrouter
from comfy_api_nodes.nodes_openrouter import OpenRouterImageNode, OpenRouterVideoNode
from comfy_api_nodes.util import _helpers, client, openrouter, openrouter_prices, openrouter_spending, upload_helpers
from comfy_api_nodes.util.client import ApiEndpoint, poll_op_raw, router_op_raw, sync_op_raw
from comfy_api_nodes.util.common_exceptions import ProcessingInterrupted
from comfy_api_nodes.util.download_helpers import download_url_to_bytesio

SEEDANCE_TASKS = "/proxy/byteplus/api/v3/contents/generations/tasks"
MODELS = {
    "images": [
        {"id": "openai/gpt-image-2", "supported_parameters": {"n": {"min": 1, "max": 2}, "quality": {}}},
        {"id": "bytedance-seed/seedream-5-5", "supported_parameters": {}},
    ],
    "videos": [
        {"id": "bytedance/seedance-2.0", "seed": True, "generate_audio": True, "supported_durations": [4, 5],
         "pricing_skus": {"duration_seconds": "0.2"}},
        {"id": "alibaba/wan-3.0", "seed": False, "generate_audio": True, "supported_durations": [5]},
    ],
}


class FakeOpenRouter:
    def __init__(self):
        self.requests: list[tuple[str, dict]] = []
        self.auth: set[str | None] = set()
        self.video_statuses = ["pending", "completed"]
        self.image = b"image bytes"

    async def handle(self, request: web.Request) -> web.Response:
        path = request.path.removeprefix("/api/v1")
        if path in ("/images/models", "/videos/models"):
            return web.json_response({"data": MODELS[path.split("/")[1]]})
        self.auth.add(request.headers.get("Authorization"))
        if path.startswith("/videos/job") and path.endswith("/content"):
            return web.Response(body=b"video bytes")
        job_path = path if path.startswith("/videos/job") else f"/videos/job{len(self.requests) or ''}"
        job = {"id": "job", "polling_url": f"{openrouter.OPENROUTER_API_BASE}{job_path}", "status": "pending"}
        if path == job_path:
            job["status"] = self.video_statuses.pop(0)
            if job["status"] == "completed":
                job |= {"unsigned_urls": [f"{job['polling_url']}/content"], "usage": {"cost": 0.5}}
            elif job["status"] == "failed":
                job["error"] = "blocked by the provider"
            return web.json_response(job)
        self.requests.append((path, await request.json()))
        if path == "/videos":
            return web.json_response(job, status=202)
        if path == "/images":
            image = {"b64_json": base64.b64encode(self.image).decode(), "media_type": "image/webp"}
            return web.json_response({"data": [image], "usage": {"cost": 0.04}})
        return web.json_response({"error": {"message": "no such model"}}, status=400)


async def download_url(url: str) -> str:
    return url


@pytest.fixture
def node():
    hidden = SimpleNamespace(
        auth_token_comfy_org="comfy-token", api_key_comfy_org=None, comfy_usage_source=None, unique_id="1"
    )
    return type("FakeApiNode", (), {"hidden": hidden})


@pytest.fixture
def run(monkeypatch):
    fake = FakeOpenRouter()
    texts, costs = [], []
    monkeypatch.setenv(openrouter.API_KEY_ENV, "sk-or-key")
    monkeypatch.setattr(client, "_openrouter_catalogs", {})
    monkeypatch.setattr(openrouter, "last_image_costs", {})
    server = SimpleNamespace(
        send_progress_text=lambda text, _: texts.append(text),
        send_sync=lambda event, data, _: costs.append((event, data)),
        client_id="tab",
    )
    monkeypatch.setattr(client.PromptServer, "instance", server, raising=False)

    def _run(scenario):
        async def _with_server():
            app = web.Application()
            app.router.add_route("*", "/{path:.*}", fake.handle)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            monkeypatch.setattr(openrouter, "OPENROUTER_API_BASE", f"http://127.0.0.1:{port}/api/v1")
            try:
                return await scenario()
            finally:
                await runner.cleanup()

        return asyncio.run(_with_server())

    _run.fake, _run.texts, _run.costs = fake, texts, costs
    return _run


def test_image_request_is_translated_and_priced_in_dollars(run, node):
    data = {"prompt": "a cat", "image": ["data:image/png;base64,AA=="], "size": "auto", "n": 4, "quality": "high", "background": "auto"}

    async def scenario():
        response = await router_op_raw(node, "openai/gpt-image-2", data=data)
        image = BytesIO()
        await download_url_to_bytesio(response["data"][0]["url"], image)
        return image.getvalue()

    assert run(scenario) == b"image bytes"
    path, body = run.fake.requests[0]
    assert path == "/images"
    assert body == {
        "model": "openai/gpt-image-2",
        "prompt": "a cat",
        "n": 2,
        "quality": "high",
        "input_references": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}],
    }
    assert run.fake.auth == {"Bearer sk-or-key"}
    client._display_text(node, None)
    assert run.texts[-1] == "Price: $0.0400"
    assert run.costs == [("openrouter_cost", {"cost": 0.04})]


def test_video_task_is_submitted_polled_and_downloaded(run, node):
    frame = {"type": "image_url", "role": "last_frame", "image_url": {"url": "data:image/png;base64,AA=="}}
    data = {
        "model": "dreamina-seedance-2-0-260128",
        "content": [{"type": "text", "text": "a cat"}, frame],
        "ratio": "adaptive",
        "resolution": "4k",
        "duration": 5,
    }

    async def scenario():
        task = await sync_op_raw(node, ApiEndpoint(SEEDANCE_TASKS, "POST"), data=data)
        result = await poll_op_raw(
            node,
            ApiEndpoint(f"/proxy/byteplus-seedance2/api/v3/contents/generations/tasks/{task['id']}"),
            status_extractor=lambda r: r["status"],
            poll_interval=0.01,
        )
        video = BytesIO()
        await download_url_to_bytesio(result["content"]["video_url"], video)
        return video.getvalue()

    assert run(scenario) == b"video bytes"
    assert run.fake.requests[0][1] == {
        "model": "bytedance/seedance-2.0",
        "prompt": "a cat",
        "duration": 5,
        "resolution": "4K",
        "frame_images": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}, "frame_type": "last_frame"}
        ],
    }
    assert run.fake.auth == {"Bearer sk-or-key"}


def test_router_video_reports_the_provider_error(run, node):
    run.fake.video_statuses = ["failed"]
    data = {"input": {"prompt": "a cat"}, "parameters": {"resolution": "720P", "ratio": "16:9", "duration": -1, "seed": 0}}
    with pytest.raises(Exception, match="blocked by the provider"):
        run(lambda: router_op_raw(node, "wan/wan3.0-video", data=data))
    body = run.fake.requests[0][1]
    assert "seed" not in body and "duration" not in body  # not supported by this model


def test_local_video_reference_fails_before_any_request(run, node):
    video = {"type": "video_url", "role": "reference_video", "video_url": {"url": "data:video/mp4;base64,AA=="}}
    data = {"model": "dreamina-seedance-2-0-260128", "content": [{"type": "text", "text": "a cat"}, video]}
    with pytest.raises(ValueError, match="a local video cannot be sent"):
        run(lambda: sync_op_raw(node, ApiEndpoint(SEEDANCE_TASKS, "POST"), data=data))
    assert run.fake.requests == []


def test_unavailable_node_never_reaches_the_comfy_api(run, node):
    with pytest.raises(ValueError, match="not available through OpenRouter"):
        run(lambda: sync_op_raw(node, ApiEndpoint("/proxy/kling/v1/videos/text2video", "POST"), data={}))
    with pytest.raises(ValueError, match="not available through OpenRouter"):
        _helpers.get_comfy_api_headers(node)


def test_error_message_names_openrouter(run, node):
    with pytest.raises(Exception, match="OpenRouter API Error: no such model"):
        run(lambda: router_op_raw(node, "anthropic/claude-opus-5-6", data={"messages": []}))
    assert run.fake.requests[0][1]["model"] == "anthropic/claude-opus-5.6"


def test_uploads_stay_inline(run, node):
    url = run(lambda: upload_helpers.upload_file_to_comfyapi(node, BytesIO(b"\0"), "image.png", None))
    assert url == "data:image/png;base64,AA=="


def test_missing_key_is_explained(tmp_path, node):
    node.hidden.auth_token_comfy_org = None
    with pytest.raises(ValueError, match="needs an OpenRouter API key"):
        _helpers.get_comfy_api_headers(node)
    (tmp_path / "default").mkdir()
    (tmp_path / "default" / "comfy.settings.json").write_text('{"GhostUI.OpenRouter.ApiKey": " sk-or-saved "}')
    assert openrouter.get_api_key() == "sk-or-saved"


@pytest.mark.parametrize("url, trusted", [
    ("https://openrouter.ai/api/v1/videos/job", True),
    ("https://eu.openrouter.ai/api/v1/videos/job", True),
    ("http://eu.openrouter.ai/api/v1/videos/job", False),
    ("https://openrouter.ai.example.com/api/v1/videos/job", False),
    ("https://example.com/https://openrouter.ai/api/v1/", False),
])
def test_key_is_only_sent_to_openrouter(url, trusted):
    assert openrouter.is_openrouter_url(url) is trusted


def test_video_node_sends_only_the_settings_of_the_model(run, node, monkeypatch):
    monkeypatch.setattr(OpenRouterVideoNode, "hidden", node.hidden, raising=False)
    monkeypatch.setattr(nodes_openrouter, "download_url_to_video_output", download_url)
    frame = torch.zeros(1, 64, 64, 3)
    model = {"model": "bytedance/seedance-2.0", "prompt": "a cat", "aspect_ratio": "auto", "resolution": "720p", "duration": 5,
             "generate_audio": False, "first_frame": frame, "last_frame": None, "reference_images": {"image_1": None}}

    result = run(lambda: OpenRouterVideoNode.execute(model, 7))

    path, body = run.fake.requests[0]
    assert path == "/videos"
    [sent_frame] = body.pop("frame_images")
    assert sent_frame["frame_type"] == "first_frame"
    assert sent_frame["image_url"]["url"].startswith("data:image/png;base64,")
    assert body == {"model": "bytedance/seedance-2.0", "prompt": "a cat", "resolution": "720p", "duration": 5, "generate_audio": False, "seed": 7}
    assert result.args[0].endswith("/videos/job/content")


def test_image_node_accepts_a_typed_model_id(run, node, monkeypatch):
    monkeypatch.setattr(OpenRouterImageNode, "hidden", node.hidden, raising=False)
    monkeypatch.setattr(nodes_openrouter, "bytesio_to_image_tensor", lambda _: torch.zeros(1, 8, 8, 3))
    model = {"model": "other model", "model_id": " openai/gpt-image-2 ", "prompt": "a cat", "aspect_ratio": "16:9", "resolution": "auto", "images": {}}

    run(lambda: OpenRouterImageNode.execute(model))

    body = {"model": "openai/gpt-image-2", "prompt": "a cat", "aspect_ratio": "16:9", "stream": False}
    assert run.fake.requests == [("/images", body)]


@pytest.mark.parametrize("image_model, is_unmodified", [("bytedance-seed/seedream-5-5", True), ("openai/gpt-image-2", False)])
def test_seedance_gets_the_unmodified_file_of_seedream(run, node, monkeypatch, tmp_path, image_model, is_unmodified):
    monkeypatch.setattr(OpenRouterImageNode, "hidden", node.hidden, raising=False)
    monkeypatch.setattr(OpenRouterVideoNode, "hidden", node.hidden, raising=False)
    monkeypatch.setattr(nodes_openrouter, "download_url_to_video_output", download_url)
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path / "temp"))
    file = BytesIO()
    Image.effect_noise((64, 48), 80).convert("RGB").save(file, "JPEG", comment=b"signed by the provider")
    run.fake.image = file.getvalue()

    async def scenario():
        image = await OpenRouterImageNode.execute({"model": image_model, "prompt": "a woman"})
        video = {"model": "bytedance/seedance-2.0", "prompt": "she smiles", "duration": 5}
        await OpenRouterVideoNode.execute({**video, "first_frame": image.args[0]})

    run(scenario)
    header, sent = run.fake.requests[-1][1]["frame_images"][0]["image_url"]["url"].split(",")
    assert (base64.b64decode(sent) == file.getvalue()) is is_unmodified
    assert header == f"data:image/{'jpeg' if is_unmodified else 'png'};base64"


@pytest.mark.parametrize("node_class", [OpenRouterImageNode, OpenRouterVideoNode])
def test_openrouter_node_options_are_unique(node_class):
    model = node_class.define_schema().inputs[0]
    keys = [option.key for option in model.options]
    assert len(keys) == len(set(keys))
    assert keys[-1] == "other model"


@pytest.mark.parametrize("node_class", [OpenRouterImageNode, OpenRouterVideoNode])
def test_running_again_keeps_the_seed(node_class):
    [seed] = [i for i in node_class.define_schema().inputs if i.id == "seed"]
    assert seed.as_dict()["control_after_generate"] == "fixed"


def test_dry_run_sends_nothing(run, node):
    data = {"prompt": "a cat", "size": "auto", "quality": "high"}

    async def scenario():
        openrouter.dry_run.set(True)
        await router_op_raw(node, "openai/gpt-image-2", data=data)

    with pytest.raises(openrouter.DryRun) as request:
        run(scenario)
    assert request.value.call.body["model"] == "openai/gpt-image-2"
    assert run.fake.requests == []


@pytest.mark.parametrize("body, skus, expected", [
    ({"duration": 5, "resolution": "4K"}, {"duration_seconds": "0.1", "duration_seconds_4k": "0.3"}, "~$1.50"),
    ({"duration": 5, "resolution": "1080p"}, {"duration_seconds": "0.1", "duration_seconds_4k": "0.3"}, "~$0.50"),
    ({"duration": 4, "generate_audio": False}, {"duration_seconds_with_audio": "0.4", "duration_seconds_without_audio": "0.2"}, "~$0.80"),
    ({"duration": 5, "resolution": "720p"}, {"video_tokens": "0.000007", "video_tokens_4k": "0.000004"}, "~$0.756"),
    ({"duration": 10, "resolution": "720p", "frame_images": [{"type": "image_url"}]}, {"cents_per_video_output_second_720p": "14", "cents_per_image_input": "1"}, "~$1.41"),
    ({"resolution": "720p"}, {"duration_seconds_720p": "0.1"}, "~$0.10/s"),
    ({"duration": 5, "resolution": "480p", "input_references": [{"type": "image_url"}]}, {"duration_seconds_480p": "0.02", "reference_duration_seconds_480p": "0.025", "reference_input_images": "0.04"}, "~$0.165"),
])
def test_video_price(body, skus, expected):
    assert openrouter_prices.video_price(body, skus)["text"] == expected


@pytest.mark.parametrize("body, lines, expected", [
    ({"n": 2}, [(0.04, "image", None)], "~$0.08"),
    ({"resolution": "2K"}, [(0.13, "image", None), (0.15, "image", "2k")], "~$0.15"),
    ({"resolution": "2K", "quality": "low"}, [(0.01, "image", "low_2k"), (0.03, "image", "high_2k")], "~$0.01"),
    ({"resolution": "2K"}, [(0.04, "image", "low_1k"), (0.06, "image", "low_2k"), (0.08, "image", "medium_2k")], "~$0.06-0.08"),
    ({}, [(0.045, "image", None), (0.09, "image", "high_resolution")], "~$0.045-0.09"),
    ({"resolution": "2K"}, [(0.03, "megapixel", None)], "~$0.12"),
    ({}, [(0.00003, "token", None)], "$30.00/1M image tokens"),
])
def test_image_price(body, lines, expected):
    lines = [{"billable": "output_image", "cost_usd": cost, "unit": unit, "variant": variant} for cost, unit, variant in lines]
    assert openrouter_prices.image_price(body, lines)["text"] == expected


def test_token_billed_image_uses_the_last_cost(monkeypatch):
    body = {"model": "google/nano-banana", "resolution": "1K"}
    monkeypatch.setattr(openrouter, "last_image_costs", {openrouter.image_settings(body): 0.067})
    lines = [{"billable": "output_image", "cost_usd": 0.00003, "unit": "token"}]
    assert openrouter_prices.image_price({**body, "prompt": "a dog"}, lines)["text"] == "~$0.067"
    assert openrouter_prices.image_price({**body, "resolution": "4K"}, lines)["text"] == "$30.00/1M image tokens"


@pytest.fixture
def set_budget(tmp_path):
    (tmp_path / "default").mkdir()

    def _set(dollars):
        settings = json.dumps({openrouter_spending.DAILY_BUDGET_SETTING: dollars})
        (tmp_path / "default" / "comfy.settings.json").write_text(settings)

    return _set


def seedance_task(node):
    data = {"model": "dreamina-seedance-2-0-260128", "content": [{"type": "text", "text": "a cat"}], "duration": 5}
    return sync_op_raw(node, ApiEndpoint(SEEDANCE_TASKS, "POST"), data=data)


def test_a_request_over_the_daily_budget_is_not_sent(run, node, set_budget):
    set_budget(1.5)
    run(lambda: seedance_task(node))
    assert openrouter_spending.spent_today() == 1.0  # the estimate, as the video is not finished
    with pytest.raises(openrouter_spending.OverBudget, match=r"\$1.00 is already used and this request may cost \$1.00"):
        run(lambda: seedance_task(node))
    assert len(run.fake.requests) == 1


def test_a_finished_video_counts_for_its_real_cost(run, node, set_budget):
    set_budget(1.5)

    async def scenario():
        task = await seedance_task(node)
        for _ in range(2):
            await sync_op_raw(node, ApiEndpoint(f"{SEEDANCE_TASKS}/{task['id']}"))

    run(scenario)
    assert openrouter_spending.spent_today() == 0.5


@pytest.mark.parametrize("error, spent", [(ProcessingInterrupted("stopped"), 1.0), (Exception("refused"), 0.0)])
def test_only_an_interrupted_request_keeps_its_estimate(run, node, set_budget, monkeypatch, error, spent):
    set_budget(1.5)
    send = client.sync_op_raw

    async def fail(cls, endpoint, **options):
        if endpoint.method == "POST":
            raise error
        return await send(cls, endpoint, **options)

    async def scenario():
        monkeypatch.setattr(client, "sync_op_raw", fail)
        await seedance_task(node)

    with pytest.raises(type(error)):
        run(scenario)
    assert openrouter_spending.spent_today() == spent


def seeded_video(node, seed=7, model="bytedance/seedance-2.0"):
    data = {"model": model, "prompt": "a cat", "duration": 5, "seed": seed}
    return router_op_raw(node, "openrouter/videos", data={k: v for k, v in data.items() if v is not None})


def test_a_paid_video_is_not_requested_again(run, node, set_budget):
    set_budget(1.2)  # not enough for the estimate of a second video
    run.fake.video_statuses = ["completed"] * 3

    async def scenario():
        return [await seeded_video(node) for _ in range(2)]

    first, second = run(scenario)
    assert first == second
    assert len(run.fake.requests) == 1
    assert openrouter_spending.spent_today() == 0.5
    assert [cost["cost"] for _, cost in run.costs] == [0.5, 0.0]


@pytest.mark.parametrize("seeds", [(7, 8), (None, None)])
def test_another_video_is_requested_and_paid(run, node, seeds):
    run.fake.video_statuses = ["completed"] * 2

    async def scenario():
        for seed in seeds:
            await seeded_video(node, seed, "alibaba/wan-3.0")

    run(scenario)
    assert len(run.fake.requests) == 2
    assert run.fake.requests[0] == run.fake.requests[1]  # this model does not support seeds
    assert [cost["cost"] for _, cost in run.costs] == [0.5, 0.5]


def test_a_video_is_found_after_an_interruption(run, node, monkeypatch):
    run.fake.video_statuses = ["in_progress", "completed"]

    async def interrupted(*args, **options):
        raise ProcessingInterrupted("stopped")

    async def scenario():
        with monkeypatch.context() as patch, pytest.raises(ProcessingInterrupted):
            patch.setattr(client, "poll_op_raw", interrupted)
            await seeded_video(node)
        await seeded_video(node)

    run(scenario)
    assert len(run.fake.requests) == 1
    assert openrouter_spending.spent_today() == 0.5
    assert run.costs == [("openrouter_cost", {"cost": 0.5})]


def test_a_failed_video_is_requested_again(run, node):
    run.fake.video_statuses = ["failed", "failed", "completed"]

    async def scenario():
        with pytest.raises(Exception, match="blocked by the provider"):
            await seeded_video(node)
        await seeded_video(node)

    run(scenario)
    assert len(run.fake.requests) == 2


def test_a_video_that_openrouter_deleted_is_requested_again(run, node, monkeypatch):
    run.fake.video_statuses = ["completed"] * 2

    async def scenario():
        await seeded_video(node)
        tomorrow = time.time() + 24 * 3600
        monkeypatch.setattr(openrouter_spending, "time", SimpleNamespace(time=lambda: tomorrow))
        await seeded_video(node)

    run(scenario)
    assert len(run.fake.requests) == 2


def test_a_node_that_polls_itself_gets_the_paid_video(run, node):
    data = {"model": "dreamina-seedance-2-0-260128", "content": [{"type": "text", "text": "a cat"}], "duration": 5, "seed": 7}
    run.fake.video_statuses = ["in_progress"]

    async def scenario():
        return [await sync_op_raw(node, ApiEndpoint(SEEDANCE_TASKS, "POST"), data=data) for _ in range(2)]

    first, second = run(scenario)
    assert first == second
    assert len(run.fake.requests) == 1


def test_spending_is_kept_for_one_day(monkeypatch):
    openrouter_spending.reserve("a", 2.0)
    openrouter_spending.record("a", 1.25)
    assert openrouter_spending.spent_today() == 1.25
    tomorrow = datetime.date.today() + datetime.timedelta(days=1)
    monkeypatch.setattr(openrouter_spending.datetime, "date", SimpleNamespace(today=lambda: tomorrow))
    assert openrouter_spending.spent_today() == 0


@pytest.mark.parametrize("body, highest", [
    ({"messages": [{"role": "user", "content": "a cat"}], "max_tokens": 1000}, 0.01),
    ({"messages": [{"role": "user", "content": "a cat"}]}, None),
    ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}], "max_tokens": 1000}, None),
    ({"messages": [], "max_tokens": 1000, "modalities": ["image", "text"]}, None),
    ({"messages": [], "max_tokens": 1000, "web_search_options": {}}, None),
])
def test_text_price_is_known_when_the_answer_is_limited(body, highest):
    price = openrouter_prices.text_price(body, {"prompt": "0.000001", "completion": "0.00001"})
    assert price.get("max") == (pytest.approx(highest, abs=0.0002) if highest else None)
