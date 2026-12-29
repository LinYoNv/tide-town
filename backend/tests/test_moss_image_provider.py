"""Unit tests for Starbridge MOSS Image constants, pure helpers, LoRA fetcher, and provider.

All external HTTP calls use ``httpx.MockTransport`` and are explicitly labeled ``[STUB]``.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import struct
import zlib
from email.parser import BytesParser
from email.policy import default as email_default_policy
from typing import Any

import httpx
import pytest

from app.image_gen import (
    DEFAULT_MOSS_BASE_URL,
    IMAGE_GEN_BACKENDS,
    MOSS_EDIT_DEFAULT_CFG,
    MOSS_MAX_MIX,
    MOSS_MAX_NEGATIVE_CHARS,
    MOSS_NEGATIVE_PRESET_TEXTS,
    MOSS_POST_KEYS,
    MOSS_QUALITIES,
    MOSS_QUALITY_PRESET_TEXTS,
    MOSS_QUICK_BASE_URLS,
    MOSS_REF_MAX_SINGLE_BYTES,
    MOSS_SAMPLERS,
    MOSS_SCHEDULERS,
    MOSS_SDE_ANCESTRAL_SAMPLERS,
    MOSS_SECOND_ORDER_SAMPLERS,
    MOSS_SERVER_MANAGED_KEYS,
    MOSS_SIZE_PRESETS,
    MOSS_TIER_DEFAULTS,
    ImageGenError,
    ImageGenRequest,
    MossImageProvider,
    compose_moss_prompt_and_negative,
    compute_moss_work,
    evaluate_moss_sampling_budget,
    fetch_moss_loras,
    is_moss_4k_size,
    normalize_moss_loras,
    normalize_moss_post,
    normalize_moss_v1_base,
    validate_moss_size,
)
from app.image_gen.types import ReferenceImageSpec

FAKE_TEST_KEY = "fixture-moss-token-001"


# ---------------------------------------------------------------------------
# Deterministic minimal image builders & multipart parser
# ---------------------------------------------------------------------------


def _make_png(width: int = 64, height: int = 64, rgb: tuple[int, int, int] = (200, 109, 78)) -> bytes:
    """Create a valid minimal RGB PNG with exact dimensions."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(rgb) * width
    idat = zlib.compress(row * height, level=0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_gif(width: int = 48, height: int = 48) -> bytes:
    """Create a valid minimal GIF image via Pillow."""
    from PIL import Image

    buf = io.BytesIO()
    img = Image.new("RGBA", (width, height), (120, 180, 220, 255))
    img.save(buf, format="GIF")
    return buf.getvalue()


def _parse_multipart_request(
    request: httpx.Request,
) -> tuple[dict[str, str], list[tuple[str, str, str, bytes]]]:
    """Parse a real multipart/form-data HTTP request into ``(fields, file_parts)``."""
    content_type = request.headers.get("content-type", "")
    assert content_type.lower().startswith("multipart/form-data"), f"unexpected content-type: {content_type}"
    raw_mime = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + request.content
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_mime)
    assert msg.is_multipart()

    fields: dict[str, str] = {}
    file_parts: list[tuple[str, str, str, bytes]] = []
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition") or ""
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            file_parts.append((name, filename, part.get_content_type(), payload))
        else:
            fields[name] = payload.decode("utf-8")
    return fields, file_parts


def _ok_moss_json_response(png: bytes, **extra: Any) -> httpx.Response:
    body: dict[str, Any] = {
        "created": 1797990000,
        "model": "moss-image",
        "seed": 42,
        "size": "768x1024",
        "quality": "medium",
        "data": [{"b64_json": base64.b64encode(png).decode("ascii")}],
    }
    body.update(extra)
    return httpx.Response(200, json=body)


# ---------------------------------------------------------------------------
# 1. Constants & pure validation helpers
# ---------------------------------------------------------------------------


def test_moss_constants_authoritative_sets() -> None:
    assert IMAGE_GEN_BACKENDS == ("sta1n", "nai_native", "gpt_image", "moss_image")
    assert DEFAULT_MOSS_BASE_URL == "https://api.starbridge.zone"
    assert len(MOSS_QUICK_BASE_URLS) == 3
    assert {entry["url"] for entry in MOSS_QUICK_BASE_URLS} == {
        "https://aiapi.starbridge.zone",
        "https://ai-api.starbridge.zone",
        "https://api.starbridge.zone",
    }
    assert MOSS_QUALITIES == ("medium", "high", "max")
    assert len(MOSS_SIZE_PRESETS) == 11
    assert MOSS_MAX_MIX == 32
    assert MOSS_MAX_NEGATIVE_CHARS == 800

    # Exact 29 samplers with zero duplicates and full coverage of second-order & SDE subsets.
    assert len(MOSS_SAMPLERS) == 29
    assert len(set(MOSS_SAMPLERS)) == 29
    assert set(MOSS_SECOND_ORDER_SAMPLERS).issubset(set(MOSS_SAMPLERS))
    assert len(MOSS_SECOND_ORDER_SAMPLERS) == 8
    assert set(MOSS_SDE_ANCESTRAL_SAMPLERS).issubset(set(MOSS_SAMPLERS))
    assert len(MOSS_SDE_ANCESTRAL_SAMPLERS) == 14

    # Exact 11 schedulers and 12 server-managed forbidden keys.
    assert len(MOSS_SCHEDULERS) == 11
    assert len(set(MOSS_SCHEDULERS)) == 11
    assert MOSS_POST_KEYS == ("bloom", "lut", "natural_look", "grain", "lens")
    assert MOSS_SERVER_MANAGED_KEYS == frozenset(
        {
            "use_fa3",
            "auto_resize_reference",
            "guidance",
            "layer",
            "slg_scale",
            "raw",
            "second_steps",
            "hires",
            "vae",
            "text_encoder",
            "spectrum",
            "style",
        }
    )
    assert len(MOSS_SERVER_MANAGED_KEYS) == 12
    assert MOSS_TIER_DEFAULTS["medium"]["budget"] == 12
    assert MOSS_TIER_DEFAULTS["high"]["budget"] == 50
    assert MOSS_TIER_DEFAULTS["max"]["budget"] == 477
    assert MOSS_EDIT_DEFAULT_CFG == {"medium": 1.0, "high": 3.5, "max": 4.0}


def test_normalize_moss_v1_base_all_variants() -> None:
    assert normalize_moss_v1_base("") == "https://api.starbridge.zone/v1"
    assert normalize_moss_v1_base("https://api.starbridge.zone") == "https://api.starbridge.zone/v1"
    assert normalize_moss_v1_base("https://api.starbridge.zone/") == "https://api.starbridge.zone/v1"
    assert normalize_moss_v1_base("https://aiapi.starbridge.zone/v1") == "https://aiapi.starbridge.zone/v1"
    assert normalize_moss_v1_base("https://aiapi.starbridge.zone/v1/") == "https://aiapi.starbridge.zone/v1"
    assert (
        normalize_moss_v1_base("https://api.starbridge.zone/v1/images/generations")
        == "https://api.starbridge.zone/v1"
    )
    assert (
        normalize_moss_v1_base("https://api.starbridge.zone/v1/images/edits/")
        == "https://api.starbridge.zone/v1"
    )
    assert (
        normalize_moss_v1_base("https://api.starbridge.zone/v1/loras")
        == "https://api.starbridge.zone/v1"
    )
    assert (
        normalize_moss_v1_base("https://relay.example.com/prefix/v1/v1")
        == "https://relay.example.com/prefix/v1"
    )

    for bad_url in ("ftp://api.starbridge.zone", "not-a-url", "https://api.starbridge.zone/has space"):
        with pytest.raises(ImageGenError) as exc_info:
            normalize_moss_v1_base(bad_url)
        assert exc_info.value.status_code == 400


def test_validate_moss_size_and_4k_detection() -> None:
    assert validate_moss_size("auto") == ("768x1024", 768, 1024)
    assert validate_moss_size("AUTO") == ("768x1024", 768, 1024)
    for preset in MOSS_SIZE_PRESETS:
        norm, w, h = validate_moss_size(preset)
        assert norm == preset
        assert w % 16 == 0 and h % 16 == 0
    assert validate_moss_size("1344x768") == ("1344x768", 1344, 768)
    assert validate_moss_size("256x1024") == ("256x1024", 256, 1024)

    for bad in ("", "770x1024", "240x1024", "4112x512", "256x256", "4096x4096", "abc"):
        with pytest.raises(ValueError):
            validate_moss_size(bad)

    assert is_moss_4k_size("2048x2048") is False
    assert is_moss_4k_size("2048x2064") is True
    assert is_moss_4k_size("3840x2160") is True
    assert is_moss_4k_size("2160x3840") is True
    assert is_moss_4k_size("auto") is False
    assert is_moss_4k_size("invalid") is False


def test_compute_work_and_budget_evaluation() -> None:
    assert compute_moss_work(8, 1.0, "euler") == 8
    assert compute_moss_work(8, 1.5, "euler") == 16
    assert compute_moss_work(8, 1.0, "heun") == 15
    assert compute_moss_work(25, 2.5, "res_multistep") == 50
    assert compute_moss_work(50, 3.0, "euler") == 100
    assert compute_moss_work(12, 3.5, "dpmpp_sde") == (2 * 12 - 1) * 2

    med_ok = evaluate_moss_sampling_budget(quality="medium")
    assert med_ok["work"] == 8 and med_ok["budget"] == 12 and med_ok["over_budget"] is False

    med_over = evaluate_moss_sampling_budget(quality="medium", cfg=2.5)
    assert med_over["work"] == 16
    assert med_over["over_budget"] is True
    assert med_over["suggested_tier"] == "high"

    high_edit_ok = evaluate_moss_sampling_budget(quality="high", is_edit=True)
    assert high_edit_ok["cfg"] == 3.5
    assert high_edit_ok["work"] == 50
    assert high_edit_ok["over_budget"] is False

    high_edit_over = evaluate_moss_sampling_budget(quality="high", steps=26, is_edit=True)
    assert high_edit_over["work"] == 52
    assert high_edit_over["over_budget"] is True
    assert high_edit_over["suggested_tier"] == "max"

    impossible = evaluate_moss_sampling_budget(quality="max", steps=250, cfg=3.0, sampler="heun")
    assert impossible["over_budget"] is True
    assert impossible["suggested_tier"] is None

    with pytest.raises(ValueError):
        evaluate_moss_sampling_budget(quality="low")


def test_normalize_moss_loras_and_post() -> None:
    normalized = normalize_moss_loras(
        [
            {"slot": 1, "name": "2.5D Style", "scope": "public", "kind": "standard"},
            {
                "slot": 85,
                "strength": 0.8,
                "name": "Anime Edit",
                "kind": "edit",
                "scope": "hidden",
                "edit_format": "ai-toolkit",
                "max_references": 1,
            },
        ]
    )
    assert len(normalized) == 2
    assert normalized[0]["strength"] == 0.6
    assert normalized[1]["edit_format"] == "ai-toolkit"
    assert normalized[1]["max_references"] == 1

    # Duplicate slot
    with pytest.raises(ValueError, match="重复"):
        normalize_moss_loras([{"slot": 1, "strength": 0.5}, {"slot": 1, "strength": 0.8}])

    # Zero / out-of-range strength
    with pytest.raises(ValueError):
        normalize_moss_loras([{"slot": 2, "strength": 0}])
    with pytest.raises(ValueError):
        normalize_moss_loras([{"slot": 2, "strength": 2.5}])

    # Edit LoRA must have strength > 0 and at most 1 under strict mode
    with pytest.raises(ValueError, match="大于 0"):
        normalize_moss_loras([{"slot": 85, "strength": -0.5, "kind": "edit"}])
    with pytest.raises(ValueError, match="最多选择 1 个"):
        normalize_moss_loras(
            [
                {"slot": 85, "strength": 0.6, "kind": "edit"},
                {"slot": 86, "strength": 0.6, "kind": "edit"},
            ]
        )

    # Post normalization drops <= 0 and rejects unknown/server-managed keys
    assert normalize_moss_post({"bloom": 0.25, "lut": 0, "grain": 0.0, "lens": 0.5}) == {
        "bloom": 0.25,
        "lens": 0.5,
    }
    with pytest.raises(ValueError):
        normalize_moss_post({"use_fa3": 0.5})
    with pytest.raises(ValueError):
        normalize_moss_post({"bloom": 1.2})


def test_compose_moss_prompt_and_negative_presets_and_800_truncation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Idempotent quality & negative preset composition
    prompt1, neg1 = compose_moss_prompt_and_negative(
        "海边落日，海风轻拂，",
        negative_prompt="blurry, watermark",
        quality_preset="default",
        negative_preset="clean",
    )
    assert prompt1 == f"海边落日，海风轻拂，{MOSS_QUALITY_PRESET_TEXTS['default']}"
    assert neg1.startswith("blurry, watermark, ")
    assert neg1.lower().count("blurry") == 1
    assert neg1.lower().count("watermark") == 1
    assert "letterbox" in neg1

    # Calling a second time is strictly idempotent
    prompt2, neg2 = compose_moss_prompt_and_negative(
        prompt1,
        negative_prompt=neg1,
        quality_preset="default",
        negative_preset="clean",
    )
    assert prompt2 == prompt1
    assert neg2 == neg1

    # Empty prompt stays empty even if quality_preset is enabled
    empty_p, default_n = compose_moss_prompt_and_negative(
        "   ",
        quality_preset="default",
        negative_preset="default",
    )
    assert empty_p == ""
    assert default_n == MOSS_NEGATIVE_PRESET_TEXTS["default"]

    # Truncates negative_prompt on comma boundary to <= 800 chars with logging
    long_tags = ", ".join(f"bad_tag_{i:03d}" for i in range(120))
    assert len(long_tags) > MOSS_MAX_NEGATIVE_CHARS
    with caplog.at_level(logging.INFO):
        _, truncated = compose_moss_prompt_and_negative(
            "cat",
            negative_prompt=long_tags,
            negative_preset="default",
        )
    assert len(truncated) <= MOSS_MAX_NEGATIVE_CHARS
    assert not truncated.endswith(",")
    assert all(tok.strip().startswith("bad_tag_") for tok in truncated.split(","))
    assert "Truncated MOSS negative_prompt" in caplog.text

    # Exact 800-char comma boundary retains the full 800-char prefix cleanly
    exact_prefix = "a" * 795 + ", xyz"
    assert len(exact_prefix) == 800
    _, exact_trunc = compose_moss_prompt_and_negative(
        "cat",
        negative_prompt=f"{exact_prefix}, overflow_tag",
    )
    assert exact_trunc == exact_prefix
    assert len(exact_trunc) == 800


# ---------------------------------------------------------------------------
# 2. Free LoRA catalog fetcher ([STUB] httpx.MockTransport)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_moss_loras_group_header_and_catalog_parsing() -> None:
    """[STUB] Verify GET /v1/loras?model=moss-image group header behavior & counts."""
    seen_headers: list[dict[str, str]] = []
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_headers.append(dict(request.headers))
        assert request.method == "GET"
        assert request.headers.get("authorization") == f"Bearer {FAKE_TEST_KEY}"
        return httpx.Response(
            200,
            json={
                "model": "moss-image",
                "catalog_version": "cat_v2026_abc",
                "max_mix": 32,
                "data": [
                    {
                        "slot": 1,
                        "name": "风格渲染 · 2.5D",
                        "available": True,
                        "default_strength": 0.6,
                        "scope": "public",
                        "kind": "standard",
                    },
                    {
                        "slot": 42,
                        "name": "画师 · 隐藏测试",
                        "available": True,
                        "default_strength": 0.75,
                        "scope": "hidden",
                        "kind": "standard",
                    },
                    {
                        "slot": 85,
                        "name": "二次元人物一致性",
                        "available": True,
                        "default_strength": 0.8,
                        "scope": "hidden",
                        "kind": "edit",
                        "edit_format": "ai-toolkit",
                        "min_references": 1,
                        "max_references": 1,
                        "incompatible": ["4k", "mask"],
                    },
                    # Malformed entry should be logged & skipped rather than crashing
                    {"slot": -1, "name": "invalid"},
                ],
            },
        )

    transport = httpx.MockTransport(handler)

    # Empty group omits X-New-API-Group
    res_default = await fetch_moss_loras(
        base_url="https://api.starbridge.zone/v1/images/generations",
        api_key=FAKE_TEST_KEY,
        group="",
        transport=transport,
    )
    assert seen_urls[0] == "https://api.starbridge.zone/v1/loras?model=moss-image"
    assert "x-new-api-group" not in seen_headers[0]
    assert res_default["ok"] is True
    assert res_default["catalog_version"] == "cat_v2026_abc"
    assert res_default["max_mix"] == 32
    assert res_default["total"] == 3
    assert res_default["public_count"] == 1
    assert res_default["hidden_count"] == 2
    assert res_default["edit_count"] == 1
    assert res_default["items"][2]["edit_format"] == "ai-toolkit"
    assert res_default["items"][2]["max_references"] == 1
    assert res_default["items"][2]["incompatible"] == ["4k", "mask"]

    # Explicit group attaches X-New-API-Group
    res_group = await fetch_moss_loras(
        base_url="https://aiapi.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        group="MOSS",
        transport=transport,
    )
    assert seen_headers[1].get("x-new-api-group") == "MOSS"
    assert res_group["group"] == "MOSS"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "payload", "expected_code", "expected_http"),
    [
        (401, {"error": {"message": f"bad key {FAKE_TEST_KEY}"}}, "ERR_MOSS_AUTH_FAILED", 502),
        (403, {"error": {"message": "forbidden group"}}, "ERR_MOSS_AUTH_FAILED", 502),
        (
            503,
            {"error": {"code": "lora_catalog_unavailable", "message": "catalog offline"}},
            "ERR_MOSS_LORA_CATALOG_UNAVAILABLE",
            503,
        ),
    ],
)
async def test_fetch_moss_loras_error_mapping_and_secret_redaction(
    status_code: int,
    payload: dict[str, Any],
    expected_code: str,
    expected_http: int,
) -> None:
    """[STUB] Verify 401/403 map to 502 (never app 401), 503 maps cleanly, and key never leaks."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload)

    with pytest.raises(ImageGenError) as exc_info:
        await fetch_moss_loras(
            base_url="https://api.starbridge.zone",
            api_key=FAKE_TEST_KEY,
            group="MOSS",
            transport=httpx.MockTransport(handler),
        )
    assert exc_info.value.code == expected_code
    assert exc_info.value.status_code == expected_http
    assert exc_info.value.detail["upstream_status"] == status_code
    assert FAKE_TEST_KEY not in exc_info.value.message
    assert FAKE_TEST_KEY not in json.dumps(exc_info.value.detail, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 3. Text-to-image JSON path ([STUB])
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_moss_t2i_json_payload_filters_edit_lora_and_strips_forbidden_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Verify T2I JSON contract, edit LoRA filtering, and stripping of 12 server-managed keys."""
    png = _make_png(64, 64)
    captured_body: dict[str, Any] = {}
    captured_headers: dict[str, str] = {}
    captured_path = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body, captured_headers, captured_path
        captured_path = request.url.path
        captured_headers = dict(request.headers)
        captured_body = json.loads(request.content.decode("utf-8"))
        return _ok_moss_json_response(
            png,
            size="1024x1024",
            quality="high",
            seed=98765,
            applied_loras=[{"slot": 1, "strength": 0.65}],
        )

    provider = MossImageProvider(
        base_url="https://aiapi.starbridge.zone/v1",
        api_key=FAKE_TEST_KEY,
        group="MOSS",
        size="1024x1024",
        quality="high",
        quality_preset="default",
        negative_preset="clean",
        edit_strength=1.4,  # Must be omitted on T2I
        loras=[
            {"slot": 1, "strength": 0.65, "name": "Style A", "kind": "standard", "scope": "public"},
            {"slot": 85, "strength": 0.8, "name": "Edit Anime", "kind": "edit", "scope": "hidden"},
        ],
        lora_catalog_version="ver_999",
        transport=httpx.MockTransport(handler),
    )

    poisoned_moss_params: dict[str, Any] = {
        "steps": 24,
        "cfg": 2.5,
        "shift": 6.0,
        "sampler": "res_multistep",
        "scheduler": "beta57",
        "detail_amount": 0.12,
        "post": {"bloom": 0.2, "lut": 0.0, "grain": 0.1},
    }
    # Inject all 12 server-managed keys plus disallowed top-level keys to verify stripping.
    for forbidden in MOSS_SERVER_MANAGED_KEYS:
        poisoned_moss_params[forbidden] = "should_never_be_sent"
    poisoned_moss_params["stream"] = True
    poisoned_moss_params["background"] = "transparent"
    poisoned_moss_params["quality_preset"] = "default"
    poisoned_moss_params["negative_preset"] = "clean"

    req = ImageGenRequest(
        prompt="清晨阳光洒在窗台上的橘猫",
        negative_prompt="blurry",
        artist_tags="best quality, should_not_prepend_nai_tags",
        seed=1234,
        moss_params=poisoned_moss_params,
        extra={"use_fa3": True, "guidance": 3.0},
    )

    with caplog.at_level(logging.INFO):
        result = await provider.generate(req)

    assert captured_path == "/v1/images/generations"
    assert captured_headers["authorization"] == f"Bearer {FAKE_TEST_KEY}"
    assert captured_headers["x-new-api-group"] == "MOSS"
    assert captured_headers["x-moss-catalog-version"] == "ver_999"

    # Fixed contract fields
    assert captured_body["model"] == "moss-image"
    assert captured_body["size"] == "1024x1024"
    assert captured_body["quality"] == "high"
    assert captured_body["n"] == 1
    assert captured_body["response_format"] == "b64_json"
    assert captured_body["output_format"] == "png"
    assert captured_body["seed"] == 1234
    assert "should_not_prepend_nai_tags" not in captured_body["prompt"]
    assert MOSS_QUALITY_PRESET_TEXTS["default"] in captured_body["prompt"]
    assert "letterbox" in captured_body["negative_prompt"]

    # Wire LoRAs must only contain standard LoRA and strictly {slot, strength}
    assert captured_body["loras"] == [{"slot": 1, "strength": 0.65}]

    # Moss sub-object contains valid fields only; zero forbidden/server-managed keys anywhere
    moss_sent = captured_body["moss"]
    assert moss_sent == {
        "steps": 24,
        "cfg": 2.5,
        "shift": 6.0,
        "sampler": "res_multistep",
        "scheduler": "beta57",
        "detail_amount": 0.12,
        "post": {"bloom": 0.2, "grain": 0.1},
    }
    assert "edit_strength" not in moss_sent
    all_keys = set(captured_body.keys()) | set(moss_sent.keys())
    assert all_keys.isdisjoint(MOSS_SERVER_MANAGED_KEYS)
    assert all_keys.isdisjoint({"stream", "background", "partial_images", "output_compression", "quality_preset", "negative_preset"})

    assert result.backend == "moss_image"
    assert result.seed == 98765
    assert len(result.images) == 1
    assert result.images[0].width == 64 and result.images[0].height == 64
    assert result.meta["edit_lora_filtered"] is True
    assert result.meta["char_reference_used"] is False
    assert result.meta["applied_loras"] == [{"slot": 1, "strength": 0.65}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_body",
    [
        {"model": "moss-image", "data": [{"url": "http://127.0.0.1:9999/secret.png"}]},
        {"model": "moss-image", "data": [{"download_url": "https://cdn-signed.example.net/out.png?sig=ok"}]},
        {"model": "moss-image", "download_url": "http://api.starbridge.zone/downgraded.png", "data": []},
    ],
)
async def test_moss_rejects_url_only_response_without_ssrf_fetch(
    response_body: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Reject url/download_url responses lacking b64_json with ERR_MOSS_IMAGE_NO_IMAGES and zero extra fetches."""
    seen_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, str(request.url)))
        return httpx.Response(200, json=response_body)

    provider = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        transport=httpx.MockTransport(handler),
    )
    with caplog.at_level(logging.WARNING), pytest.raises(ImageGenError) as exc_info:
        await provider.generate(ImageGenRequest(prompt="test strict b64_json only"))

    assert exc_info.value.code == "ERR_MOSS_IMAGE_NO_IMAGES"
    assert exc_info.value.status_code == 502
    # Must NEVER issue any secondary GET request to arbitrary/downgraded URLs
    assert len(seen_requests) == 1
    assert seen_requests[0][0] == "POST"
    assert "SSRF" in caplog.text


# ---------------------------------------------------------------------------
# 4. Reference-image edit multipart path ([STUB])
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_moss_edit_single_ref_uses_image_field_and_auto_high() -> None:
    """[STUB] 1 reference image uses field 'image' (never 'image[]') and upgrades medium->high."""
    ref_png = _make_png(64, 96)
    out_png = _make_png(64, 96)
    seen_fields: dict[str, str] = {}
    seen_files: list[tuple[str, str, str, bytes]] = []
    seen_path = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_fields, seen_files, seen_path
        seen_path = request.url.path
        seen_fields, seen_files = _parse_multipart_request(request)
        return _ok_moss_json_response(out_png, quality="high")

    provider = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="medium",
        auto_high_on_edit=True,
        edit_strength=1.2,
        loras=[{"slot": 12, "strength": 0.7, "kind": "standard", "name": "Style"}],
        transport=httpx.MockTransport(handler),
    )
    req = ImageGenRequest(
        prompt="将背景换成夜晚海边灯塔",
        reference_specs=[ReferenceImageSpec(image_bytes=ref_png, role="character", source_tag="character_default")],
    )
    result = await provider.generate(req)

    assert seen_path == "/v1/images/edits"
    assert seen_fields["quality"] == "high"
    assert seen_fields["n"] == "1"
    assert seen_fields["response_format"] == "b64_json"
    assert seen_fields["output_format"] == "png"
    assert json.loads(seen_fields["loras"]) == [{"slot": 12, "strength": 0.7}]
    assert json.loads(seen_fields["moss"]) == {"edit_strength": 1.2}

    # Strictly single field named "image"
    assert len(seen_files) == 1
    assert seen_files[0][0] == "image"
    assert seen_files[0][2] == "image/png"
    assert seen_files[0][3] == ref_png

    assert result.meta["char_reference_requested"] is True
    assert result.meta["char_reference_used"] is True
    assert result.meta["char_reference_count"] == 1
    assert result.meta["char_reference_mode"] == "moss_edit"
    assert result.meta["moss_auto_upgraded_quality"] is True
    assert result.meta["char_ref_sources"] == ["character_default"]


@pytest.mark.asyncio
async def test_moss_edit_multi_ref_uses_image_brackets_and_converts_gif() -> None:
    """[STUB] 2-4 refs use repeated 'image[]' (never 'image'), convert GIF, and cap at 4."""
    png1 = _make_png(64, 64, (10, 20, 30))
    gif2 = _make_gif(48, 48)
    png3 = _make_png(64, 64, (40, 50, 60))
    png4 = _make_png(64, 64, (70, 80, 90))
    png5 = _make_png(64, 64, (100, 110, 120))
    out_png = _make_png(64, 64)

    seen_files: list[tuple[str, str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_files
        _, seen_files = _parse_multipart_request(request)
        return _ok_moss_json_response(out_png, quality="high")

    provider = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="high",
        enable_user_char_reference=True,
        transport=httpx.MockTransport(handler),
    )
    req = ImageGenRequest(
        prompt="多人合照",
        reference_images=[(png1, "image/png"), (gif2, "image/gif"), (png3, "image/png"), (png4, "image/png"), (png5, "image/png")],
        user_reference_included=True,
    )
    result = await provider.generate(req)

    assert len(seen_files) == 4
    assert all(part[0] == "image[]" for part in seen_files)
    # Second image (GIF) must be converted to static PNG bytes
    assert seen_files[1][2] == "image/png"
    assert seen_files[1][3].startswith(b"\x89PNG\r\n\x1a\n")
    assert result.meta["char_reference_count"] == 4
    assert result.meta["char_reference_degraded"] is True
    assert "max_references_exceeded" in (result.meta["char_reference_degrade_reason"] or "")


@pytest.mark.asyncio
async def test_moss_edit_4k_and_disable_flag_filter_edit_loras() -> None:
    """[STUB] 4K output or moss_disable_edit_loras=True filters edit LoRAs while keeping standard LoRAs."""
    ref_png = _make_png(64, 64)
    out_png = _make_png(64, 64)
    captured_loras: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        fields, _ = _parse_multipart_request(request)
        captured_loras.append(json.loads(fields["loras"]))
        return _ok_moss_json_response(out_png, size=fields["size"])

    provider = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="high",
        loras=[
            {"slot": 5, "strength": 0.6, "kind": "standard", "name": "Style 5"},
            {"slot": 85, "strength": 0.8, "kind": "edit", "name": "Edit 85", "edit_format": "ai-toolkit", "max_references": 1},
        ],
        transport=httpx.MockTransport(handler),
    )

    # 1) 4K size filters edit LoRA
    res_4k = await provider.generate(
        ImageGenRequest(
            prompt="4K landscape with character",
            size="3840x2160",
            reference_images=[(ref_png, "image/png")],
        )
    )
    assert captured_loras[0] == [{"slot": 5, "strength": 0.6}]
    assert res_4k.meta["edit_lora_filtered"] is True
    assert "4k_not_supported" in res_4k.meta["edit_lora_filter_reasons"]

    # 2) Explicit moss_disable_edit_loras filters edit LoRA even on 1K
    res_disabled = await provider.generate(
        ImageGenRequest(
            prompt="map without edit lora",
            size="1024x1024",
            reference_images=[(ref_png, "image/png")],
            moss_disable_edit_loras=True,
        )
    )
    assert captured_loras[1] == [{"slot": 5, "strength": 0.6}]
    assert res_disabled.meta["edit_lora_filtered"] is True
    assert "disabled_by_request" in res_disabled.meta["edit_lora_filter_reasons"]


@pytest.mark.asyncio
async def test_moss_edit_ai_toolkit_trims_to_single_ref_skips_extra_edit_and_defers_medium(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] ai-toolkit edit LoRA trims 2 refs -> 1 ('image' field), skips 2nd edit LoRA, keeps medium for server upgrade."""
    ref1 = _make_png(64, 64, (10, 10, 10))
    ref2 = _make_png(64, 64, (200, 200, 200))
    out_png = _make_png(64, 64)
    seen_fields: dict[str, str] = {}
    seen_files: list[tuple[str, str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_fields, seen_files
        seen_fields, seen_files = _parse_multipart_request(request)
        return _ok_moss_json_response(out_png)

    provider = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="medium",
        auto_high_on_edit=True,
        enable_user_char_reference=True,
        loras=[
            {"slot": 85, "strength": 0.75, "kind": "edit", "name": "Anime Edit", "edit_format": "ai-toolkit", "max_references": 1},
            {"slot": 86, "strength": 0.7, "kind": "edit", "name": "Extra Edit", "edit_format": "native"},
        ],
        transport=httpx.MockTransport(handler),
    )

    req = ImageGenRequest(
        prompt="二人站在海边",
        reference_specs=[
            ReferenceImageSpec(image_bytes=ref1, role="character", source_tag="character_default"),
            ReferenceImageSpec(image_bytes=ref2, role="character", source_tag="user_persona"),
        ],
        user_reference_included=True,
    )
    with caplog.at_level(logging.INFO):
        res = await provider.generate(req)

    # Extra edit LoRA skipped; only #85 sent
    assert json.loads(seen_fields["loras"]) == [{"slot": 85, "strength": 0.75}]
    # ai-toolkit medium deferred to server upgrade (not locally overridden to high)
    assert seen_fields["quality"] == "medium"
    assert res.meta["moss_auto_upgraded_quality"] is False
    # Reference trimmed to 1 -> uses single "image" multipart field and flips user_reference_included False
    assert len(seen_files) == 1
    assert seen_files[0][0] == "image"
    assert seen_files[0][3] == ref1
    assert res.meta["char_reference_count"] == 1
    assert res.meta["char_reference_degraded"] is True
    assert "edit_lora_single_ref_limit" in (res.meta["char_reference_degrade_reason"] or "")
    assert res.meta["user_reference_included"] is False
    assert "extra MOSS edit LoRA #86" in caplog.text


@pytest.mark.asyncio
async def test_moss_edit_skips_oversized_and_invalid_refs_and_respects_disabled_flag() -> None:
    """[STUB] Oversized / corrupt refs degrade cleanly to T2I; enable_char_reference=False skips edits."""
    out_png = _make_png(64, 64)
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        return _ok_moss_json_response(out_png)

    # 1) All refs invalid/oversized -> falls back to /v1/images/generations
    provider_enabled = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        transport=httpx.MockTransport(handler),
    )
    oversized_png = _make_png(64, 64) + (b"\x00" * (MOSS_REF_MAX_SINGLE_BYTES + 1))
    res1 = await provider_enabled.generate(
        ImageGenRequest(
            prompt="fallback test",
            reference_images=[(b"not-an-image", "image/png"), (oversized_png, "image/png")],
        )
    )
    assert seen_paths[0] == "/v1/images/generations"
    assert res1.meta["char_reference_used"] is False
    assert res1.meta["char_reference_degraded"] is True

    # 2) enable_char_reference=False -> ignores valid ref and goes to /v1/images/generations
    provider_disabled = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        enable_char_reference=False,
        transport=httpx.MockTransport(handler),
    )
    res2 = await provider_disabled.generate(
        ImageGenRequest(
            prompt="disabled ref test",
            reference_images=[(_make_png(64, 64), "image/png")],
        )
    )
    assert seen_paths[1] == "/v1/images/generations"
    assert res2.meta["char_reference_mode"] == "disabled"
    assert res2.meta["char_reference_used"] is False


# ---------------------------------------------------------------------------
# 5. Pre-flight budget guard & upstream error mapping ([STUB])
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_moss_over_budget_blocks_request_before_network_call() -> None:
    """[STUB] Over-budget sampling raises HTTP 400 ERR_MOSS_BUDGET_EXCEEDED without calling upstream."""
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return _ok_moss_json_response(_make_png(64, 64))

    # T2I medium + cfg=2.5 -> W=16 > 12 -> suggests high
    provider = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="medium",
        cfg=2.5,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenError) as exc_info:
        await provider.generate(ImageGenRequest(prompt="test budget block"))

    assert call_count == 0
    assert exc_info.value.code == "ERR_MOSS_BUDGET_EXCEEDED"
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["work"] == 16
    assert exc_info.value.detail["budget"] == 12
    assert exc_info.value.detail["suggested_tier"] == "high"
    assert "high" in exc_info.value.message

    # Edit high + steps=26 (edit default cfg=3.5 -> W=52 > 50) -> suggests max
    provider_edit = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="high",
        steps=26,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenError) as exc_edit:
        await provider_edit.generate(
            ImageGenRequest(prompt="edit over budget", reference_images=[(_make_png(64, 64), "image/png")])
        )
    assert call_count == 0
    assert exc_edit.value.code == "ERR_MOSS_BUDGET_EXCEEDED"
    assert exc_edit.value.detail["suggested_tier"] == "max"


@pytest.mark.asyncio
async def test_moss_read_timeout_never_retries_and_returns_504() -> None:
    """[STUB] ReadTimeout must never retry (anti-duplicate-billing) and returns 504."""
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("upstream slow")

    provider = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenError) as exc_info:
        await provider.generate(ImageGenRequest(prompt="slow prompt"))

    assert attempts == 1
    assert exc_info.value.code == "ERR_MOSS_IMAGE_READ_TIMEOUT"
    assert exc_info.value.status_code == 504
    assert exc_info.value.safe_to_failover is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "body", "expected_code", "expected_http"),
    [
        (
            409,
            {"error": {"code": "lora_catalog_changed", "message": "catalog updated"}},
            "ERR_MOSS_LORA_CATALOG_CHANGED",
            409,
        ),
        (
            400,
            {"error": {"code": "lora_unavailable", "message": f"slot unavailable for {FAKE_TEST_KEY}"}},
            "ERR_MOSS_LORA_UNAVAILABLE",
            400,
        ),
        (
            400,
            {"error": {"code": "lora_mode_conflict", "message": "edit lora needs reference"}},
            "ERR_MOSS_LORA_MODE_CONFLICT",
            400,
        ),
        (
            503,
            {"error": {"code": "lora_catalog_unavailable", "message": "catalog backend down"}},
            "ERR_MOSS_LORA_CATALOG_UNAVAILABLE",
            503,
        ),
        (
            401,
            {"error": {"message": f"invalid token {FAKE_TEST_KEY}"}},
            "ERR_MOSS_AUTH_FAILED",
            502,
        ),
        (
            403,
            {"error": {"message": "group MOSS denied"}},
            "ERR_MOSS_AUTH_FAILED",
            502,
        ),
        (
            403,
            {"error": {"code": "lora_unavailable", "message": "lora_unavailable due to group auth"}},
            "ERR_MOSS_AUTH_FAILED",
            502,
        ),
    ],
)
async def test_moss_upstream_error_codes_mapped_cleanly(
    status_code: int,
    body: dict[str, Any],
    expected_code: str,
    expected_http: int,
) -> None:
    """[STUB] Verify 409/lora_unavailable/lora_mode_conflict/503/401/403 mapping & secret redaction."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=body)

    provider = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenError) as exc_info:
        await provider.generate(ImageGenRequest(prompt="error mapping test"))

    assert exc_info.value.code == expected_code
    assert exc_info.value.status_code == expected_http
    assert exc_info.value.detail["upstream_status"] == status_code
    assert FAKE_TEST_KEY not in exc_info.value.message
    assert FAKE_TEST_KEY not in json.dumps(exc_info.value.detail, ensure_ascii=False)


@pytest.mark.asyncio
async def test_moss_provider_blocks_user_persona_reference_when_disabled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[STUB] Provider boundary enforces enable_user_char_reference=False across reference_specs & legacy reference_images."""
    char_png = _make_png(64, 64, (10, 20, 30))
    user_png = _make_png(64, 64, (200, 210, 220))
    out_png = _make_png(64, 64)
    seen_calls: list[tuple[str, list[tuple[str, str, str, bytes]]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/images/edits":
            _, file_parts = _parse_multipart_request(request)
            seen_calls.append((request.url.path, file_parts))
        else:
            seen_calls.append((request.url.path, []))
        return _ok_moss_json_response(out_png)

    provider_disabled = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="high",
        enable_char_reference=True,
        enable_user_char_reference=False,
        transport=httpx.MockTransport(handler),
    )

    # 1) reference_specs containing character + user_persona -> strips user_persona, sends single "image"
    with caplog.at_level(logging.WARNING):
        res1 = await provider_disabled.generate(
            ImageGenRequest(
                prompt="两人散步",
                reference_specs=[
                    ReferenceImageSpec(image_bytes=char_png, role="character", source_tag="character_default"),
                    ReferenceImageSpec(image_bytes=user_png, role="character", source_tag="user_persona"),
                ],
                user_reference_included=True,
            )
        )
    assert seen_calls[0][0] == "/v1/images/edits"
    assert len(seen_calls[0][1]) == 1
    assert seen_calls[0][1][0][0] == "image"
    assert seen_calls[0][1][0][3] == char_png
    assert res1.meta["user_reference_included"] is False
    assert res1.meta["char_reference_count"] == 1
    assert "user_persona" not in res1.meta["char_ref_sources"]
    assert "enable_user_char_reference=False" in caplog.text

    # 2) reference_specs with ONLY user_persona -> strips and degrades cleanly to T2I
    res2 = await provider_disabled.generate(
        ImageGenRequest(
            prompt="主角独照",
            reference_specs=[
                ReferenceImageSpec(image_bytes=user_png, role="character", source_tag="user_persona"),
            ],
            user_reference_included=True,
        )
    )
    assert seen_calls[1][0] == "/v1/images/generations"
    assert res2.meta["char_reference_used"] is False
    assert res2.meta["user_reference_included"] is False
    assert res2.meta["char_reference_degraded"] is True

    # 3) Legacy reference_images (>1) with user_reference_included=True -> drops trailing user image
    res3 = await provider_disabled.generate(
        ImageGenRequest(
            prompt="legacy 双图拦截",
            reference_images=[(char_png, "image/png"), (user_png, "image/png")],
            user_reference_included=True,
        )
    )
    assert seen_calls[2][0] == "/v1/images/edits"
    assert len(seen_calls[2][1]) == 1
    assert seen_calls[2][1][0][0] == "image"
    assert seen_calls[2][1][0][3] == char_png
    assert res3.meta["user_reference_included"] is False
    assert res3.meta["char_reference_count"] == 1

    # 3b) Legacy single reference_images=[(user_png, ...)] with user_reference_included=True -> fail-closed to T2I
    res3b = await provider_disabled.generate(
        ImageGenRequest(
            prompt="legacy 单图主角拦截",
            reference_specs=None,
            reference_images=[(user_png, "image/png")],
            user_reference_included=True,
        )
    )
    assert seen_calls[3][0] == "/v1/images/generations"
    assert seen_calls[3][1] == []
    assert res3b.meta["char_reference_used"] is False
    assert res3b.meta["char_reference_count"] == 0
    assert res3b.meta["user_reference_included"] is False
    assert res3b.meta["char_reference_degraded"] is True
    assert res3b.meta["char_reference_degrade_reason"] == "user_reference_disabled"

    # 4) Positive control: when enable_user_char_reference=True, both refs are sent as image[]
    provider_enabled = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="high",
        enable_char_reference=True,
        enable_user_char_reference=True,
        transport=httpx.MockTransport(handler),
    )
    res4 = await provider_enabled.generate(
        ImageGenRequest(
            prompt="开启双人参考后正常双图",
            reference_specs=[
                ReferenceImageSpec(image_bytes=char_png, role="character", source_tag="character_default"),
                ReferenceImageSpec(image_bytes=user_png, role="character", source_tag="user_persona"),
            ],
            user_reference_included=True,
        )
    )
    assert seen_calls[4][0] == "/v1/images/edits"
    assert len(seen_calls[4][1]) == 2
    assert [p[0] for p in seen_calls[4][1]] == ["image[]", "image[]"]
    assert res4.meta["user_reference_included"] is True
    assert res4.meta["char_ref_sources"] == ["character_default", "user_persona"]


@pytest.mark.asyncio
async def test_moss_seed_zero_and_auto_high_sampler_boundary() -> None:
    """[STUB] Verify seed=0 is preserved (not dropped as falsy) and auto_high_on_edit respects sampler conflicts."""
    png = _make_png(64, 64)
    seen_json: dict[str, Any] = {}
    seen_edit_fields: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/images/generations":
            seen_json.clear()
            seen_json.update(json.loads(request.content.decode("utf-8")))
            return _ok_moss_json_response(png, seed=0)
        fields, _ = _parse_multipart_request(request)
        seen_edit_fields.clear()
        seen_edit_fields.update(fields)
        return _ok_moss_json_response(png, quality=fields["quality"], seed=0)

    # 1) seed=0 must be transmitted explicitly in JSON
    provider_t2i = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        transport=httpx.MockTransport(handler),
    )
    res_zero = await provider_t2i.generate(ImageGenRequest(prompt="seed zero test", seed=0))
    assert seen_json["seed"] == 0
    assert res_zero.seed == 0

    # 2) First-order custom sampler without custom steps/cfg still upgrades medium->high cleanly
    provider_first_order = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="medium",
        sampler="dpmpp_2m",
        auto_high_on_edit=True,
        transport=httpx.MockTransport(handler),
    )
    res_edit_ok = await provider_first_order.generate(
        ImageGenRequest(prompt="edit first-order", reference_images=[(png, "image/png")])
    )
    assert seen_edit_fields["quality"] == "high"
    assert res_edit_ok.meta["moss_auto_upgraded_quality"] is True

    # 3) Second-order sampler conflicts with both medium (W=15>12) and high (W=98>50) -> blocked pre-flight
    provider_second_order = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        quality="medium",
        sampler="heun",
        auto_high_on_edit=True,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenError) as exc_conflict:
        await provider_second_order.generate(
            ImageGenRequest(prompt="edit second-order conflict", reference_images=[(png, "image/png")])
        )
    assert exc_conflict.value.code == "ERR_MOSS_BUDGET_EXCEEDED"
    assert exc_conflict.value.detail["suggested_tier"] == "max"


@pytest.mark.asyncio
async def test_moss_group_and_catalog_version_header_percent_encoding() -> None:
    """[STUB] Verify Chinese & spaced X-New-API-Group and non-ASCII X-Moss-Catalog-Version are safely percent-encoded."""
    png = _make_png(64, 64)
    recorded_group_headers: list[tuple[str, list[str]]] = []
    recorded_catalog_headers: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_group_headers.append(
            (request.url.path, request.headers.get_list("x-new-api-group"))
        )
        recorded_catalog_headers.append(
            (request.url.path, request.headers.get("x-moss-catalog-version"))
        )
        if request.url.path == "/v1/loras":
            return httpx.Response(
                200,
                json={"model": "moss-image", "catalog_version": "cat_cn", "max_mix": 32, "data": []},
            )
        return _ok_moss_json_response(png)

    transport = httpx.MockTransport(handler)
    expected_cn = "%E8%87%AA%E9%83%A8%E7%BD%B2"
    expected_spaced = "MOSS%20VIP%20%E8%87%AA%E9%83%A8%E7%BD%B2"

    # 1) GET /v1/loras with Chinese group "自部署"
    loras_cn = await fetch_moss_loras(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        group="自部署",
        transport=transport,
    )
    assert loras_cn["group"] == "自部署"

    # 2) GET /v1/loras with spaced + Chinese group
    loras_spaced = await fetch_moss_loras(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        group="MOSS VIP 自部署",
        transport=transport,
    )
    assert loras_spaced["group"] == "MOSS VIP 自部署"

    # 3) POST /v1/images/generations with Chinese group + non-ASCII catalog_version
    provider_cn = MossImageProvider(
        base_url="https://api.starbridge.zone",
        api_key=FAKE_TEST_KEY,
        group="自部署",
        loras=[{"slot": 1, "strength": 0.6, "kind": "standard", "name": "Style"}],
        lora_catalog_version="目录 v1",
        transport=transport,
    )
    t2i_res = await provider_cn.generate(ImageGenRequest(prompt="中文分组文生图测试"))
    assert t2i_res.meta["moss_group"] == "自部署"

    # 4) POST /v1/images/edits with spaced + Chinese group & control-char catalog_version (ignored)
    edit_res = await provider_cn.generate(
        ImageGenRequest(
            prompt="中文分组编辑测试",
            moss_group="MOSS VIP 自部署",
            moss_catalog_version="bad\r\nver",
            reference_images=[(png, "image/png")],
        )
    )
    assert edit_res.meta["moss_group"] == "MOSS VIP 自部署"

    # Exactly one X-New-API-Group header per request with strict UTF-8 percent-encoding
    assert recorded_group_headers == [
        ("/v1/loras", [expected_cn]),
        ("/v1/loras", [expected_spaced]),
        ("/v1/images/generations", [expected_cn]),
        ("/v1/images/edits", [expected_spaced]),
    ]
    assert recorded_catalog_headers[2] == ("/v1/images/generations", "%E7%9B%AE%E5%BD%95%20v1")
    assert recorded_catalog_headers[3] == ("/v1/images/edits", None)

    # 5) Group containing CR/LF control characters is rejected with HTTP 400
    with pytest.raises(ImageGenError) as exc_bad_group:
        await fetch_moss_loras(
            base_url="https://api.starbridge.zone",
            api_key=FAKE_TEST_KEY,
            group="MOSS\r\nInjected: 1",
            transport=transport,
        )
    assert exc_bad_group.value.code == "ERR_IMAGE_INVALID_CONFIG"
    assert exc_bad_group.value.status_code == 400


