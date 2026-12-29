"""Unit tests for multimodal vision preprocessing (`app.chat.vision_preprocess`)."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import struct
import threading
import time
import zlib

import pytest
from PIL import GifImagePlugin, Image, ImageDraw

from app.chat import vision_preprocess as vp
from app.chat.vision_preprocess import (
    DEFAULT_VISION_CACHE_MAX_ITEMS,
    DEFAULT_VISION_CACHE_MAX_TOTAL_BYTES,
    DEFAULT_VISION_MAX_ANIM_FRAMES,
    DEFAULT_VISION_MAX_BYTES,
    DEFAULT_VISION_MAX_CONCURRENCY,
    DEFAULT_VISION_MAX_SIDE,
    PreprocessedVisionImage,
    clear_vision_preprocess_cache,
    preprocess_image_for_llm,
    preprocess_image_for_llm_async,
)


@pytest.fixture(autouse=True)
def _reset_vision_cache() -> None:
    clear_vision_preprocess_cache()
    yield
    clear_vision_preprocess_cache()


def _make_static_bytes(
    size: tuple[int, int],
    *,
    fmt: str = "PNG",
    mode: str = "RGB",
    color: tuple[int, ...] = (60, 120, 200),
    noisy: bool = False,
) -> bytes:
    if noisy:
        channels = len(mode)
        rng_bytes = os.urandom(size[0] * size[1] * channels)
        img = Image.frombytes(mode, size, rng_bytes)
    else:
        img = Image.new(mode, size, color)
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            [size[0] // 4, size[1] // 4, (size[0] * 3) // 4, (size[1] * 3) // 4],
            fill=(240, 80, 40, 255) if mode == "RGBA" else (240, 80, 40),
        )
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=92)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def _make_animated_bytes(
    *,
    frame_count: int,
    size: tuple[int, int] = (240, 180),
    fmt: str = "GIF",
    first_color: tuple[int, int, int] = (220, 30, 30),
    last_color: tuple[int, int, int] = (30, 60, 220),
    optimize: bool = False,
) -> bytes:
    frames: list[Image.Image] = []
    for i in range(frame_count):
        if i == 0:
            bg = first_color
        elif i == frame_count - 1:
            bg = last_color
        else:
            bg = ((40 + i * 17) % 220, (80 + i * 29) % 220, (50 + i * 13) % 220)
        im = Image.new("RGB", size, bg)
        draw = ImageDraw.Draw(im)
        box_x = int((size[0] - 30) * (i / max(1, frame_count - 1)))
        draw.rectangle([box_x, 12, box_x + 24, 36], fill=(255, 255, 255))
        frames.append(im)

    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {
        "format": fmt,
        "save_all": True,
        "append_images": frames[1:],
        "duration": 50,
        "loop": 0,
    }
    if fmt.upper() == "GIF":
        save_kwargs["optimize"] = optimize
    frames[0].save(buf, **save_kwargs)
    return buf.getvalue()


def _make_png_bomb_header(width: int, height: int) -> bytes:
    """Build a tiny valid PNG header declaring extreme dimensions without allocating pixels."""
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IEND", b"")


def _make_gif_bomb_header(width: int, height: int) -> bytes:
    """Build a tiny valid GIF89a header declaring extreme logical screen dimensions."""
    header = b"GIF89a"
    lsd = struct.pack("<HHBBB", width, height, 0x80, 0, 0)  # 2-color global palette
    gct = b"\x00\x00\x00\xff\xff\xff"
    trailer = b";"
    return header + lsd + gct + trailer


def _make_synthetic_multiframe_gif(
    *,
    frame_count: int,
    logical_size: tuple[int, int] = (8, 8),
    frame_size: tuple[int, int] = (1, 1),
    second_frame_box: tuple[int, int, int, int] | None = None,
) -> bytes:
    """Build a lightweight valid multi-frame GIF directly from minimal LZW blocks."""
    header = b"GIF89a"
    lsd = struct.pack("<HHBBB", logical_size[0], logical_size[1], 0x80, 0, 0)
    gct = b"\x00\x00\x00\xff\xff\xff"
    # Minimal valid 1x1 LZW stream (min code size 2, clear=4, idx=0, eoi=5)
    min_lzw = b"\x02\x02\x44\x01\x00"
    parts = [header, lsd, gct]
    for idx in range(frame_count):
        if idx == 1 and second_frame_box is not None:
            left, top, w, h = second_frame_box
        else:
            left, top, w, h = 0, 0, frame_size[0], frame_size[1]
        parts.append(b"," + struct.pack("<HHHHB", left, top, w, h, 0) + min_lzw)
    parts.append(b";")
    return b"".join(parts)


def _make_animated_webp_bomb_header(width: int, height: int) -> bytes:
    """Build a minimal 30-byte RIFF WEBP VP8X header with the Animation flag set."""
    flags = 0x02  # VP8X Animation bit
    w_m1 = (width - 1).to_bytes(3, "little")
    h_m1 = (height - 1).to_bytes(3, "little")
    vp8x_payload = bytes([flags, 0, 0, 0]) + w_m1 + h_m1
    body = b"WEBP" + b"VP8X" + struct.pack("<I", len(vp8x_payload)) + vp8x_payload
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _color_close(px: tuple[int, int, int], target: tuple[int, int, int], tol: int = 35) -> bool:
    return all(abs(int(a) - int(b)) <= tol for a, b in zip(px, target))


def test_public_contract_constants() -> None:
    assert DEFAULT_VISION_MAX_SIDE == 1280
    assert DEFAULT_VISION_MAX_BYTES == 512 * 1024
    assert DEFAULT_VISION_MAX_ANIM_FRAMES == 9
    assert DEFAULT_VISION_CACHE_MAX_ITEMS == 64
    assert DEFAULT_VISION_CACHE_MAX_TOTAL_BYTES == 24 * 1024 * 1024
    assert DEFAULT_VISION_MAX_CONCURRENCY == 4


@pytest.mark.parametrize(
    ("total", "max_k"),
    [
        (1, 9),
        (2, 9),
        (3, 9),
        (4, 9),
        (5, 9),
        (9, 9),
        (10, 9),
        (30, 9),
        (120, 9),
        (240, 9),
        (30, 4),
        (30, 1),
    ],
)
def test_uniform_frame_indices_invariants(total: int, max_k: int) -> None:
    indices = vp._select_uniform_frame_indices(total, max_k)
    expected_len = min(total, max_k)
    assert len(indices) == expected_len
    assert indices[0] == 0
    if expected_len >= 2:
        assert indices[-1] == total - 1
    assert all(indices[i] < indices[i + 1] for i in range(len(indices) - 1))


@pytest.mark.parametrize("frame_count", [30, 120])
def test_multiframe_gif_3x3_storyboard(frame_count: int) -> None:
    raw = _make_animated_bytes(
        frame_count=frame_count,
        size=(480, 320),
        fmt="GIF",
        first_color=(220, 30, 30),
        last_color=(30, 60, 220),
        optimize=True,
    )
    result = preprocess_image_for_llm(raw, "image/gif")

    assert isinstance(result, PreprocessedVisionImage)
    assert result.degraded_text is None
    assert result.is_animated is True
    assert result.total_frames == frame_count
    assert result.sampled_frames == 9
    assert result.grid_cols == 3
    assert result.grid_rows == 3
    assert result.mime == "image/jpeg"
    assert result.original_mime == "image/gif"
    assert result.original_bytes == len(raw)
    assert 0 < result.processed_bytes == len(result.data) <= DEFAULT_VISION_MAX_BYTES
    assert max(result.width, result.height) <= 1200
    assert 450 <= result.estimated_tokens <= 650

    with Image.open(io.BytesIO(result.data)) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.size == (result.width, result.height)
        rgb = out_img.convert("RGB")
        # Top-left cell (frame 0) is red; bottom-right cell (last frame) is blue.
        cell0_sample = rgb.getpixel((result.width // 6, result.height // 6))
        cell8_sample = rgb.getpixel(((result.width * 5) // 6, (result.height * 5) // 6))
        assert _color_close(cell0_sample, (220, 30, 30))
        assert _color_close(cell8_sample, (30, 60, 220))


def test_three_frame_gif_uses_2x2_grid_with_white_blank_cell() -> None:
    raw = _make_animated_bytes(
        frame_count=3,
        size=(160, 120),
        fmt="GIF",
        first_color=(210, 40, 40),
        last_color=(40, 180, 60),
    )
    result = preprocess_image_for_llm(raw, "image/gif")

    assert result.degraded_text is None
    assert result.is_animated is True
    assert result.total_frames == 3
    assert result.sampled_frames == 3
    assert result.grid_cols == 2
    assert result.grid_rows == 2
    assert result.mime == "image/jpeg"
    # Small 160x120 frames must not be upscaled inside the 2x2 grid: 2*160+2 x 2*120+2
    assert result.width == 322
    assert result.height == 242
    assert 450 <= result.estimated_tokens <= 650

    with Image.open(io.BytesIO(result.data)) as out_img:
        rgb = out_img.convert("RGB")
        # 4th (bottom-right) empty slot must remain crisp white (#FFFFFF).
        blank_px = rgb.getpixel((result.width - 20, result.height - 20))
        assert _color_close(blank_px, (255, 255, 255), tol=12)
        # Hairline divider at x = 160 should be close to neutral #E5E7EB.
        divider_px = rgb.getpixel((160, result.height - 20))
        assert _color_close(divider_px, (229, 231, 235), tol=20)


def test_gif_delta_disposal_compositing_has_no_ghosting() -> None:
    frames: list[Image.Image] = []
    for i in range(6):
        im = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        draw.rectangle([10 + i * 16, 40, 24 + i * 16, 80], fill=(220, 20, 20, 255))
        frames.append(im)
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        disposal=2,
        duration=60,
        loop=0,
    )
    result = preprocess_image_for_llm(buf.getvalue(), "image/gif")
    assert result.degraded_text is None
    assert result.grid_cols == 3 and result.grid_rows == 3
    assert result.sampled_frames == 6

    with Image.open(io.BytesIO(result.data)) as out_img:
        rgb = out_img.convert("RGB")
        # In cell 5 (row=1, col=2), the old frame-0 x-position (x_local=15) must be white (disposed),
        # while frame-5 x-position (x_local=95) must be red.
        cell_w = (result.width - 4) // 3
        cell_h = (result.height - 4) // 3
        cell5_x0 = 2 * (cell_w + 2)
        cell5_y0 = 1 * (cell_h + 2)
        old_spot = rgb.getpixel((cell5_x0 + 15, cell5_y0 + 60))
        new_spot = rgb.getpixel((cell5_x0 + 95, cell5_y0 + 60))
        assert _color_close(old_spot, (255, 255, 255), tol=25)
        assert _color_close(new_spot, (220, 20, 20), tol=35)


def test_oversized_frame_count_gif_logs_warning_and_succeeds(caplog: pytest.LogCaptureFixture) -> None:
    raw = _make_animated_bytes(
        frame_count=260,
        size=(120, 90),
        fmt="GIF",
        first_color=(200, 30, 30),
        last_color=(30, 80, 210),
    )
    with caplog.at_level(logging.WARNING, logger=vp.__name__):
        result = preprocess_image_for_llm(raw, "image/gif", max_anim_frames=20)

    assert result.degraded_text is None
    assert result.is_animated is True
    assert result.total_frames == 260
    assert result.sampled_frames == 9  # clamped to <= 9 (3x3)
    assert result.grid_cols == 3 and result.grid_rows == 3
    assert result.mime == "image/jpeg"
    assert result.processed_bytes <= DEFAULT_VISION_MAX_BYTES
    assert any("260" in rec.message and "240" in rec.message for rec in caplog.records)


def test_extreme_frame_count_gif_hits_hard_cap(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _make_animated_bytes(
        frame_count=650,
        size=(32, 32),
        fmt="GIF",
        first_color=(200, 30, 30),
        last_color=(30, 80, 210),
    )

    def _forbid_unbounded_n_frames(_self: object) -> int:
        raise AssertionError("Unbounded GifImageFile.n_frames must never be accessed")

    monkeypatch.setattr(
        GifImagePlugin.GifImageFile,
        "n_frames",
        property(_forbid_unbounded_n_frames),
    )

    with caplog.at_level(logging.WARNING, logger=vp.__name__):
        result = preprocess_image_for_llm(raw, "image/gif")

    assert result.degraded_text is None
    assert result.is_animated is True
    assert result.total_frames == vp._MAX_ANIM_HARD_FRAME_CAP
    assert result.sampled_frames == 9
    assert result.grid_cols == 3 and result.grid_rows == 3
    assert any("600" in rec.message for rec in caplog.records)


def test_animated_webp_extracts_storyboard() -> None:
    raw = _make_animated_bytes(
        frame_count=12,
        size=(320, 240),
        fmt="WEBP",
        first_color=(20, 180, 40),
        last_color=(210, 40, 180),
    )
    result = preprocess_image_for_llm(raw, "image/webp")

    assert result.degraded_text is None
    assert result.is_animated is True
    assert result.total_frames == 12
    assert result.sampled_frames == 9
    assert result.grid_cols == 3
    assert result.grid_rows == 3
    assert result.mime == "image/jpeg"
    assert result.original_mime == "image/webp"
    assert 0 < result.processed_bytes <= DEFAULT_VISION_MAX_BYTES
    assert max(result.width, result.height) <= 1200
    assert 450 <= result.estimated_tokens <= 650

    with Image.open(io.BytesIO(result.data)) as out_img:
        assert out_img.format == "JPEG"
        rgb = out_img.convert("RGB")
        assert _color_close(rgb.getpixel((result.width // 6, result.height // 6)), (20, 180, 40))
        assert _color_close(
            rgb.getpixel(((result.width * 5) // 6, (result.height * 5) // 6)),
            (210, 40, 180),
        )


def test_single_frame_gif_converted_to_static_jpeg() -> None:
    img = Image.new("RGB", (300, 200), (45, 130, 210))
    buf = io.BytesIO()
    img.save(buf, format="GIF")
    raw = buf.getvalue()

    result = preprocess_image_for_llm(raw, "image/gif")
    assert result.degraded_text is None
    assert result.is_animated is False
    assert result.total_frames == 1
    assert result.sampled_frames == 1
    assert result.grid_cols == 1
    assert result.grid_rows == 1
    assert result.mime == "image/jpeg"
    assert result.mime != "image/gif"
    assert result.width == 300
    assert result.height == 200
    assert 128 <= result.estimated_tokens <= 512


def test_large_4k_static_image_resized_and_compressed() -> None:
    raw = _make_static_bytes((3840, 2160), fmt="PNG", mode="RGB", noisy=True)
    assert len(raw) > DEFAULT_VISION_MAX_BYTES

    result = preprocess_image_for_llm(raw, "image/png")
    assert result.degraded_text is None
    assert result.is_animated is False
    assert result.total_frames == 1
    assert result.sampled_frames == 1
    assert result.grid_cols == 1
    assert result.grid_rows == 1
    assert result.mime == "image/jpeg"
    assert result.width == 1280
    assert result.height == 720
    assert 0 < result.processed_bytes == len(result.data) <= DEFAULT_VISION_MAX_BYTES
    assert 258 <= result.estimated_tokens <= 400


def test_adaptive_compression_enforces_tight_max_bytes() -> None:
    raw = _make_static_bytes((2048, 2048), fmt="JPEG", mode="RGB", noisy=True)
    tight_limit = 28 * 1024
    result = preprocess_image_for_llm(raw, "image/jpeg", max_bytes=tight_limit)

    assert result.degraded_text is None
    assert result.mime == "image/jpeg"
    assert 0 < result.processed_bytes == len(result.data) <= tight_limit
    # Required downscaling below 1280 to meet tight byte budget
    assert max(result.width, result.height) <= 960


def test_small_static_image_not_upscaled() -> None:
    raw = _make_static_bytes((240, 180), fmt="PNG", mode="RGB")
    result = preprocess_image_for_llm(raw, "image/png", max_side=1280)

    assert result.degraded_text is None
    assert result.width == 240
    assert result.height == 180
    assert result.mime == "image/jpeg"
    assert 128 <= result.estimated_tokens <= 512


def test_exif_orientation_transposed_for_static_jpeg() -> None:
    # Stored as landscape 600x300 with EXIF Orientation=6 (90 deg CW -> upright 300x600).
    img = Image.new("RGB", (600, 300), (20, 40, 180))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 599, 60], fill=(240, 20, 20))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, exif=exif.tobytes())

    result = preprocess_image_for_llm(buf.getvalue(), "image/jpeg")
    assert result.degraded_text is None
    assert result.width == 300
    assert result.height == 600

    with Image.open(io.BytesIO(result.data)) as out_img:
        assert out_img.size == (300, 600)
        # Original top red stripe becomes the right edge after 90 deg CW transpose.
        right_edge_px = out_img.convert("RGB").getpixel((275, 300))
        left_edge_px = out_img.convert("RGB").getpixel((25, 300))
        assert _color_close(right_edge_px, (240, 20, 20))
        assert _color_close(left_edge_px, (20, 40, 180))


def test_transparent_png_preserved_when_small_and_flattened_when_oversized() -> None:
    # Case 1: Compact transparent PNG -> preserved as image/png with alpha intact.
    small_rgba = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    draw = ImageDraw.Draw(small_rgba)
    draw.ellipse([60, 60, 240, 240], fill=(220, 50, 50, 255))
    buf_small = io.BytesIO()
    small_rgba.save(buf_small, format="PNG")
    raw_small = buf_small.getvalue()

    res_small = preprocess_image_for_llm(raw_small, "image/png")
    assert res_small.degraded_text is None
    assert res_small.mime == "image/png"
    assert res_small.processed_bytes <= DEFAULT_VISION_MAX_BYTES
    with Image.open(io.BytesIO(res_small.data)) as out_png:
        assert out_png.format == "PNG"
        assert out_png.mode == "RGBA"
        assert out_png.getpixel((5, 5))[3] == 0

    # Case 2: High-entropy transparent PNG exceeding max_bytes -> white-bg JPEG <= max_bytes.
    raw_noisy_rgba = _make_static_bytes((900, 900), fmt="PNG", mode="RGBA", noisy=True)
    tight_cap = 32 * 1024
    res_compressed = preprocess_image_for_llm(raw_noisy_rgba, "image/png", max_bytes=tight_cap)
    assert res_compressed.degraded_text is None
    assert res_compressed.mime == "image/jpeg"
    assert 0 < res_compressed.processed_bytes <= tight_cap


def test_lru_cache_hit_key_isolation_and_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    orig_static = vp._preprocess_static_image

    def _counting_static(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_static(*args, **kwargs)

    monkeypatch.setattr(vp, "_preprocess_static_image", _counting_static)

    raw_a = _make_static_bytes((220, 220), fmt="PNG", color=(200, 40, 40))
    res1 = preprocess_image_for_llm(raw_a, "image/png", cache_key="att-a")
    res2 = preprocess_image_for_llm(raw_a, "image/png", cache_key="att-a")
    assert res1 is res2
    assert calls == 1

    # Different max_side uses distinct cache entry
    res_other_side = preprocess_image_for_llm(raw_a, "image/png", cache_key="att-a", max_side=128)
    assert res_other_side.width == 128
    assert calls == 2

    # Clearing cache forces recomputation
    clear_vision_preprocess_cache()
    res3 = preprocess_image_for_llm(raw_a, "image/png", cache_key="att-a")
    assert res3 is not res1
    assert calls == 3

    # Test strict byte-budget & LRU ordering eviction
    noisy_imgs = [
        _make_static_bytes((400, 400), fmt="PNG", noisy=True) for _ in range(4)
    ]
    sample_out = preprocess_image_for_llm(noisy_imgs[0], "image/png")
    single_size = sample_out.processed_bytes
    assert single_size > 10_000

    # Budget fits at most 2 items by bytes
    budget = int(single_size * 2.4)
    small_cache = vp._VisionPreprocessCache(max_items=10, max_total_bytes=budget)
    monkeypatch.setattr(vp, "_VISION_CACHE", small_cache)
    calls = 0

    out0 = preprocess_image_for_llm(noisy_imgs[0], "image/png", cache_key="k0")
    out1 = preprocess_image_for_llm(noisy_imgs[1], "image/png", cache_key="k1")
    assert calls == 2
    # Touch k0 so k1 becomes least-recently-used
    assert preprocess_image_for_llm(noisy_imgs[0], "image/png", cache_key="k0") is out0
    assert calls == 2

    # Insert k2 -> must evict k1 (LRU), keeping k0 and k2 within byte budget
    out2 = preprocess_image_for_llm(noisy_imgs[2], "image/png", cache_key="k2")
    assert calls == 3
    count, total_bytes = small_cache.stats()
    assert total_bytes <= budget
    assert count <= 2
    assert preprocess_image_for_llm(noisy_imgs[0], "image/png", cache_key="k0") is out0
    assert preprocess_image_for_llm(noisy_imgs[2], "image/png", cache_key="k2") is out2
    assert calls == 3
    # k1 was evicted -> recomputes
    out1_recomputed = preprocess_image_for_llm(noisy_imgs[1], "image/png", cache_key="k1")
    assert out1_recomputed is not out1
    assert calls == 4

    # Test strict item-count eviction (plenty of byte budget, max_items=2)
    item_limited_cache = vp._VisionPreprocessCache(
        max_items=2,
        max_total_bytes=DEFAULT_VISION_CACHE_MAX_TOTAL_BYTES,
    )
    monkeypatch.setattr(vp, "_VISION_CACHE", item_limited_cache)
    calls = 0
    item0 = preprocess_image_for_llm(noisy_imgs[0], "image/png", cache_key="i0")
    item1 = preprocess_image_for_llm(noisy_imgs[1], "image/png", cache_key="i1")
    # Touch i0 -> i1 is now LRU
    assert preprocess_image_for_llm(noisy_imgs[0], "image/png", cache_key="i0") is item0
    item2 = preprocess_image_for_llm(noisy_imgs[2], "image/png", cache_key="i2")
    assert item_limited_cache.stats()[0] == 2
    assert preprocess_image_for_llm(noisy_imgs[0], "image/png", cache_key="i0") is item0
    assert preprocess_image_for_llm(noisy_imgs[2], "image/png", cache_key="i2") is item2
    assert calls == 3
    assert preprocess_image_for_llm(noisy_imgs[1], "image/png", cache_key="i1") is not item1
    assert calls == 4


def test_failsafe_degradation_for_corrupt_empty_and_bomb_inputs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Build a fuzzed GIF whose frame-1 descriptor is truncated mid-header (triggers struct.error in Pillow).
    single_gif_buf = io.BytesIO()
    Image.new("RGB", (16, 16), (255, 0, 0)).save(single_gif_buf, format="GIF")
    fuzzed_gif_struct_err = single_gif_buf.getvalue()[:-1] + b",\x00\x00\x00"

    cases = [
        (b"", "image/png", "[图片无法解析]"),
        (b"", "image/gif", "[动图无法解析]"),
        (b"\x89PNG\r\n\x1a\nCORRUPTED_DATA", "image/png", "[图片无法解析]"),
        (b"GIF89a\x00\x00BROKEN_PAYLOAD", "application/octet-stream", "[动图无法解析]"),
        (fuzzed_gif_struct_err, "image/gif", "[动图无法解析]"),
        (b"not even an image", "image/gif", "[动图无法解析]"),
        (_make_png_bomb_header(7000, 7000), "image/png", "[图片无法解析]"),
        (_make_png_bomb_header(15000, 15000), "image/png", "[图片无法解析]"),
        (_make_gif_bomb_header(7000, 7000), "image/gif", "[动图无法解析]"),
    ]
    with caplog.at_level(logging.WARNING, logger=vp.__name__):
        for idx, (payload, mime, expected_text) in enumerate(cases):
            caplog.clear()
            res = preprocess_image_for_llm(payload, mime, cache_key=f"bad-{idx}")
            assert res.data == b""
            assert res.processed_bytes == 0
            assert res.estimated_tokens == 0
            assert res.width == 0
            assert res.height == 0
            assert res.degraded_text == expected_text
            assert len(caplog.records) >= 1
            with pytest.raises(AttributeError):
                res.mime = "mutated"  # type: ignore[misc]


@pytest.mark.asyncio
async def test_async_concurrent_preprocessing_and_thread_safety() -> None:
    static_raw = _make_static_bytes((640, 480), fmt="PNG", noisy=True)
    gif_raw = _make_animated_bytes(frame_count=15, size=(200, 160), fmt="GIF")
    corrupt_raw = b"broken-bytes"

    ticks = 0

    async def _heartbeat() -> None:
        nonlocal ticks
        for _ in range(5):
            ticks += 1
            await asyncio.sleep(0.002)

    tasks = [
        preprocess_image_for_llm_async(static_raw, "image/png", cache_key=f"s-{i % 4}")
        for i in range(8)
    ] + [
        preprocess_image_for_llm_async(gif_raw, "image/gif", cache_key=f"g-{i % 3}")
        for i in range(6)
    ] + [
        preprocess_image_for_llm_async(corrupt_raw, "image/jpeg"),
        preprocess_image_for_llm_async(b"GIF89aBAD", "image/gif"),
    ]

    heartbeat_task = asyncio.create_task(_heartbeat())
    results = await asyncio.gather(*tasks)
    await heartbeat_task

    assert ticks == 5
    for res in results[:8]:
        assert res.degraded_text is None
        assert res.mime == "image/jpeg"
        assert res.width == 640 and res.height == 480
    for res in results[8:14]:
        assert res.degraded_text is None
        assert res.is_animated is True
        assert res.grid_cols == 3 and res.grid_rows == 3
        assert res.sampled_frames == 9
    assert results[14].degraded_text == "[图片无法解析]"
    assert results[15].degraded_text == "[动图无法解析]"

    cached_items, cached_bytes = vp._VISION_CACHE.stats()
    assert cached_items == 7  # 4 unique static keys + 3 unique gif keys (degraded not cached)
    assert 0 < cached_bytes <= DEFAULT_VISION_CACHE_MAX_TOTAL_BYTES


# ---------------------------------------------------------------------------
# Regression tests for Codex R1 P1-05, P2-06, P2-07
# ---------------------------------------------------------------------------


def test_p1_05_gif_bounded_frame_scanner_stops_at_hard_cap() -> None:
    huge_gif = _make_synthetic_multiframe_gif(frame_count=2000, logical_size=(8, 8))
    discovery = vp._scan_gif_frame_info(huge_gif, hard_cap=vp._MAX_ANIM_HARD_FRAME_CAP)
    assert discovery.exceeded_hard_cap is True
    assert discovery.frame_count == vp._MAX_ANIM_HARD_FRAME_CAP
    assert discovery.max_frame_size == (8, 8)


def test_p1_05_animated_single_frame_pixel_ceiling_rejects_oversized_inputs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1) Multi-frame GIF with 2500x2500 canvas (6.25M > 4M anim cap, <= 40M static cap)
    oversized_gif = _make_synthetic_multiframe_gif(
        frame_count=3,
        logical_size=(2500, 2500),
    )
    # 2) Multi-frame GIF hiding an oversized local frame box behind a small 100x100 logical screen
    expanding_gif = _make_synthetic_multiframe_gif(
        frame_count=3,
        logical_size=(100, 100),
        second_frame_box=(0, 0, 2500, 2500),
    )
    # 3) Animated VP8X WebP header declaring 2500x2500 before WebPAnimDecoder allocates canvas
    oversized_webp = _make_animated_webp_bomb_header(2500, 2500)
    # 4) 2-frame APNG with 2100x2100 canvas (4.41M > 4M anim cap)
    apng_frames = [
        Image.new("RGB", (2100, 2100), (20, 40, 80)),
        Image.new("RGB", (2100, 2100), (80, 40, 20)),
    ]
    apng_buf = io.BytesIO()
    apng_frames[0].save(
        apng_buf,
        format="PNG",
        save_all=True,
        append_images=apng_frames[1:],
        duration=50,
    )
    oversized_apng = apng_buf.getvalue()

    cases = [
        (oversized_gif, "image/gif"),
        (expanding_gif, "image/gif"),
        (oversized_webp, "image/webp"),
        (oversized_apng, "image/png"),
    ]
    with caplog.at_level(logging.WARNING, logger=vp.__name__):
        for idx, (payload, mime) in enumerate(cases):
            caplog.clear()
            res = preprocess_image_for_llm(payload, mime, cache_key=f"anim-bomb-{idx}")
            assert res.degraded_text == "[动图无法解析]"
            assert res.data == b""
            assert res.processed_bytes == 0
            assert len(caplog.records) >= 1

    assert vp._VISION_CACHE.stats() == (0, 0)


def test_p1_05_high_res_multiframe_gif_capped_by_aggregate_pixel_budget(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1600x1200 = 1.92M px per frame (<= 4M anim frame cap); 60 frames = 115.2M > 80M budget.
    # Budget allows at most 80_000_000 // 1_920_000 = 41 frames (indices 0..40).
    raw = _make_animated_bytes(
        frame_count=60,
        size=(1600, 1200),
        fmt="GIF",
        first_color=(220, 30, 30),
        last_color=(30, 60, 220),
    )

    seeked_indices: list[int] = []
    rgba_conversions = 0
    orig_gif_seek = GifImagePlugin.GifImageFile.seek
    orig_convert = Image.Image.convert

    def _spy_seek(self: GifImagePlugin.GifImageFile, frame: int) -> None:
        seeked_indices.append(frame)
        return orig_gif_seek(self, frame)

    def _spy_convert(self: Image.Image, mode: str | None = None, *args, **kwargs):
        nonlocal rgba_conversions
        if mode == "RGBA":
            rgba_conversions += 1
        return orig_convert(self, mode, *args, **kwargs)

    def _forbid_n_frames(_self: object) -> int:
        raise AssertionError("Unbounded GifImageFile.n_frames must never be accessed")

    monkeypatch.setattr(GifImagePlugin.GifImageFile, "seek", _spy_seek)
    monkeypatch.setattr(Image.Image, "convert", _spy_convert)
    monkeypatch.setattr(
        GifImagePlugin.GifImageFile,
        "n_frames",
        property(_forbid_n_frames),
    )

    with caplog.at_level(logging.WARNING, logger=vp.__name__):
        result = preprocess_image_for_llm(raw, "image/gif")

    expected_max_frames = vp._MAX_ANIM_AGGREGATE_PIXELS // (1600 * 1200)
    assert expected_max_frames == 41
    assert result.degraded_text is None
    assert result.is_animated is True
    assert result.total_frames == 60
    assert result.sampled_frames == 9
    assert result.grid_cols == 3 and result.grid_rows == 3
    assert 0 < result.processed_bytes <= DEFAULT_VISION_MAX_BYTES
    assert max(result.width, result.height) <= 1200
    # Must never seek past the aggregate pixel budget window (0..40)
    assert seeked_indices
    assert max(seeked_indices) <= expected_max_frames - 1
    assert len(seeked_indices) == 9
    # Must never convert all unsampled intermediate frames to RGBA
    assert rgba_conversions <= result.sampled_frames
    assert any("aggregate" in rec.message.lower() for rec in caplog.records)

    # When even a single frame exceeds aggregate budget, fail-safe degrade without caching
    clear_vision_preprocess_cache()
    monkeypatch.setattr(vp, "_MAX_ANIM_AGGREGATE_PIXELS", 500_000)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=vp.__name__):
        degraded = preprocess_image_for_llm(raw, "image/gif", cache_key="tight-agg-budget")
    assert degraded.degraded_text == "[动图无法解析]"
    assert degraded.data == b""
    assert degraded.processed_bytes == 0
    assert vp._VISION_CACHE.stats() == (0, 0)
    assert len(caplog.records) >= 1


@pytest.mark.asyncio
async def test_p1_05_async_concurrency_is_throttled(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _make_static_bytes((160, 120), fmt="PNG")
    orig_sync = vp.preprocess_image_for_llm

    for limit in (DEFAULT_VISION_MAX_CONCURRENCY, 2):
        monkeypatch.setattr(vp, "DEFAULT_VISION_MAX_CONCURRENCY", limit)
        clear_vision_preprocess_cache()

        lock = threading.Lock()
        active = 0
        peak = 0

        def _instrumented_sync(*args, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                if active > peak:
                    peak = active
            try:
                time.sleep(0.03)
                return orig_sync(*args, **kwargs)
            finally:
                with lock:
                    active -= 1

        monkeypatch.setattr(vp, "preprocess_image_for_llm", _instrumented_sync)

        results = await asyncio.gather(
            *[
                preprocess_image_for_llm_async(raw, "image/png", cache_key=f"conc-{limit}-{i}")
                for i in range(limit * 3)
            ]
        )
        assert len(results) == limit * 3
        assert all(r.degraded_text is None and r.processed_bytes > 0 for r in results)
        assert 2 <= peak <= limit


def test_p2_06_rgb_png_with_trns_preserves_alpha_and_flattens_to_white() -> None:
    # 1) Small RGB PNG using black (0, 0, 0) as tRNS transparent key
    small_rgb = Image.new("RGB", (240, 240), (0, 0, 0))
    ImageDraw.Draw(small_rgb).rectangle([70, 70, 170, 170], fill=(220, 40, 40))
    buf_small = io.BytesIO()
    small_rgb.save(buf_small, format="PNG", transparency=(0, 0, 0))
    raw_small = buf_small.getvalue()

    with Image.open(io.BytesIO(raw_small)) as check_raw:
        assert check_raw.mode == "RGB"
        assert check_raw.info.get("transparency") == (0, 0, 0)

    res_small = preprocess_image_for_llm(raw_small, "image/png")
    assert res_small.degraded_text is None
    assert res_small.mime == "image/png"
    assert 0 < res_small.processed_bytes <= DEFAULT_VISION_MAX_BYTES
    with Image.open(io.BytesIO(res_small.data)) as out_png:
        assert out_png.format == "PNG"
        assert out_png.mode == "RGBA"
        assert out_png.getpixel((10, 10))[3] == 0
        assert _color_close(out_png.getpixel((120, 120))[:3], (220, 40, 40), tol=5)
        assert out_png.getpixel((120, 120))[3] == 255

    # 2) Oversized/tight-budget RGB PNG with black (0, 0, 0) tRNS border -> white-bg JPEG (NOT black!)
    noisy_center = Image.frombytes("RGB", (500, 500), os.urandom(500 * 500 * 3))
    # Avoid accidental pure-black pixels inside the noisy center
    noisy_center = noisy_center.point(lambda v: max(16, v))
    large_rgb = Image.new("RGB", (700, 700), (0, 0, 0))
    large_rgb.paste(noisy_center, (100, 100))
    buf_large = io.BytesIO()
    large_rgb.save(buf_large, format="PNG", transparency=(0, 0, 0))
    raw_large = buf_large.getvalue()

    tight_cap = 24 * 1024
    res_jpeg = preprocess_image_for_llm(raw_large, "image/png", max_bytes=tight_cap)
    assert res_jpeg.degraded_text is None
    assert res_jpeg.mime == "image/jpeg"
    assert 0 < res_jpeg.processed_bytes <= tight_cap
    with Image.open(io.BytesIO(res_jpeg.data)) as out_jpg:
        assert out_jpg.format == "JPEG"
        corner_px = out_jpg.convert("RGB").getpixel((12, 12))
        assert _color_close(corner_px, (255, 255, 255), tol=20)


def test_p2_06_grayscale_l_png_with_trns_preserves_alpha_and_flattens_to_white() -> None:
    # 1) Small L (grayscale) PNG with falsy transparency=0 (black key)
    small_l = Image.new("L", (240, 240), 0)
    ImageDraw.Draw(small_l).rectangle([70, 70, 170, 170], fill=200)
    buf_small = io.BytesIO()
    small_l.save(buf_small, format="PNG", transparency=0)
    raw_small = buf_small.getvalue()

    with Image.open(io.BytesIO(raw_small)) as check_raw:
        assert check_raw.mode == "L"
        assert check_raw.info.get("transparency") == 0

    res_small = preprocess_image_for_llm(raw_small, "image/png")
    assert res_small.degraded_text is None
    assert res_small.mime == "image/png"
    assert 0 < res_small.processed_bytes <= DEFAULT_VISION_MAX_BYTES
    with Image.open(io.BytesIO(res_small.data)) as out_png:
        assert out_png.format == "PNG"
        assert out_png.mode == "RGBA"
        assert out_png.getpixel((10, 10))[3] == 0
        assert out_png.getpixel((120, 120)) == (200, 200, 200, 255)

    # 2) Tight-budget L PNG with transparency=0 border -> white-bg JPEG (NOT black!)
    noisy_l = Image.frombytes("L", (500, 500), os.urandom(500 * 500)).point(lambda v: max(16, v))
    large_l = Image.new("L", (700, 700), 0)
    large_l.paste(noisy_l, (100, 100))
    buf_large = io.BytesIO()
    large_l.save(buf_large, format="PNG", transparency=0)
    raw_large = buf_large.getvalue()

    tight_cap = 20 * 1024
    res_jpeg = preprocess_image_for_llm(raw_large, "image/png", max_bytes=tight_cap)
    assert res_jpeg.degraded_text is None
    assert res_jpeg.mime == "image/jpeg"
    assert 0 < res_jpeg.processed_bytes <= tight_cap
    with Image.open(io.BytesIO(res_jpeg.data)) as out_jpg:
        assert out_jpg.format == "JPEG"
        corner_px = out_jpg.convert("RGB").getpixel((12, 12))
        assert _color_close(corner_px, (255, 255, 255), tol=20)

    # 3) Unused tRNS on opaque RGB PNG -> no unnecessary PNG preservation, compact JPEG
    opaque_trns = Image.new("RGB", (200, 200), (80, 140, 200))
    buf_opaque = io.BytesIO()
    opaque_trns.save(buf_opaque, format="PNG", transparency=(0, 0, 0))
    res_opaque = preprocess_image_for_llm(buf_opaque.getvalue(), "image/png")
    assert res_opaque.degraded_text is None
    assert res_opaque.mime == "image/jpeg"


def test_p2_07_unmeetable_max_bytes_degrades_safely_without_caching(
    caplog: pytest.LogCaptureFixture,
) -> None:
    static_raw = _make_static_bytes((320, 240), fmt="PNG", noisy=True)
    tiny_static_raw = _make_static_bytes((32, 32), fmt="PNG", color=(80, 120, 160))
    anim_raw = _make_animated_bytes(frame_count=4, size=(120, 90), fmt="GIF")

    cases = [
        (static_raw, "image/png", "[图片无法解析]", "p2-07-static"),
        (tiny_static_raw, "image/png", "[图片无法解析]", "p2-07-tiny"),
        (anim_raw, "image/gif", "[动图无法解析]", "p2-07-anim"),
    ]
    with caplog.at_level(logging.WARNING, logger=vp.__name__):
        for payload, mime, expected_tag, key in cases:
            caplog.clear()
            res = preprocess_image_for_llm(payload, mime, cache_key=key, max_bytes=256)
            assert res.degraded_text == expected_tag
            assert res.data == b""
            assert res.processed_bytes == 0
            assert res.width == 0
            assert res.height == 0
            assert res.estimated_tokens == 0
            assert len(caplog.records) >= 1

    # Strict contract: failed/over-budget outputs must NEVER be written to cache.
    assert vp._VISION_CACHE.stats() == (0, 0)

    # Re-running with a reasonable max_bytes succeeds and caches normally.
    ok = preprocess_image_for_llm(static_raw, "image/png", cache_key="p2-07-static")
    assert ok.degraded_text is None
    assert 0 < ok.processed_bytes <= DEFAULT_VISION_MAX_BYTES
    assert vp._VISION_CACHE.stats()[0] == 1
