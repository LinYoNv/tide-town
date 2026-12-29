"""Multimodal image & animated GIF/WebP preprocessing for LLM vision inputs.

Transforms user-supplied images in memory before sending to vision-capable LLMs while
NEVER touching original files on disk (so web UI and QQ continue rendering raw originals):

- Animated images (GIF / animated WebP / APNG, ``n_frames > 1``):
  Uniformly samples ``K = min(total_frames, max_anim_frames)`` frames (always preserving
  frame ``0`` and the last frame in strictly increasing order), lays them out on a crisp
  ``2x2`` (``2 <= K <= 4``) or ``3x3`` (``5 <= K <= 9``) aspect-preserving storyboard grid
  with ``#FFFFFF`` background and ``#E5E7EB`` hairline dividers, caps canvas long side to
  ``<= min(max_side, 1200)``, and adaptively encodes JPEG to stay ``<= max_bytes``.
- Static images (PNG / JPEG / WebP / single-frame GIF):
  Applies ``ImageOps.exif_transpose()``, downscales oversized images proportionally with
  ``LANCZOS`` without upscaling small images, preserves transparent PNG when already
  ``<= max_bytes``, and otherwise flattens onto white RGB with adaptive JPEG compression.
  Single-frame GIFs are always converted to static JPEG (never sent as ``image/gif``).
- Safety & resilience:
  Guards against decompression bombs (static ``<= 40_000_000`` pixels, animated frame
  ``<= 4_000_000`` pixels, cumulative animated decode work ``<= 80_000_000`` pixels) and
  excessive frame counts via bounded header discovery (never unbounded ``n_frames`` scans),
  throttles concurrent async preprocessing with a per-event-loop bounded semaphore, enforces
  strict ``processed_bytes <= max_bytes`` before returning or caching, caches valid outputs
  in a thread-safe item- and byte-bounded LRU cache, and degrades corrupt/extreme inputs
  fail-safely to a concise Chinese placeholder with warning logs.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import math
import struct
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Public contract defaults
DEFAULT_VISION_MAX_SIDE: int = 1280
DEFAULT_VISION_MAX_BYTES: int = 512 * 1024  # 512 KiB
DEFAULT_VISION_MAX_ANIM_FRAMES: int = 9     # <= 3x3 storyboard grid
DEFAULT_VISION_CACHE_MAX_ITEMS: int = 64
DEFAULT_VISION_CACHE_MAX_TOTAL_BYTES: int = 24 * 1024 * 1024
DEFAULT_VISION_MAX_CONCURRENCY: int = 4

# Internal safety & encoding limits
_MAX_VISION_PIXELS: int = 40_000_000
_MAX_ANIM_FRAME_PIXELS: int = 4_000_000          # 2000x2000 max per animated frame
_MAX_ANIM_AGGREGATE_PIXELS: int = 80_000_000     # hard cumulative decode pixel budget
_MAX_STORYBOARD_CANVAS_SIDE: int = 1200
_MAX_STORYBOARD_FRAMES: int = 9
_MAX_ANIM_FULL_COMPOSITE_FRAMES: int = 240
_MAX_ANIM_HARD_FRAME_CAP: int = 600
_JPEG_QUALITY_LADDER: tuple[int, ...] = (82, 72, 60, 48, 38)
_FALLBACK_SIDE_LADDER: tuple[int, ...] = (960, 768, 576)
_FALLBACK_QUALITY_LADDER: tuple[int, ...] = (72, 60, 48, 38)
_EMERGENCY_QUALITY_LADDER: tuple[int, ...] = (48, 38, 28, 20)
_WHITE_BG_RGB: tuple[int, int, int] = (255, 255, 255)
_GRID_DIVIDER_RGB: tuple[int, int, int] = (229, 231, 235)  # #E5E7EB
_GIF_HEADERS: tuple[bytes, bytes] = (b"GIF87a", b"GIF89a")
_PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"
_ALPHA_MODES: frozenset[str] = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})

__all__ = [
    "DEFAULT_VISION_MAX_SIDE",
    "DEFAULT_VISION_MAX_BYTES",
    "DEFAULT_VISION_MAX_ANIM_FRAMES",
    "DEFAULT_VISION_CACHE_MAX_ITEMS",
    "DEFAULT_VISION_CACHE_MAX_TOTAL_BYTES",
    "DEFAULT_VISION_MAX_CONCURRENCY",
    "PreprocessedVisionImage",
    "preprocess_image_for_llm",
    "preprocess_image_for_llm_async",
    "clear_vision_preprocess_cache",
]


class _VisionEncodeLimitError(ValueError):
    """Raised when adaptive encoding reaches its quality/size floor without meeting max_bytes."""


@dataclass(frozen=True, slots=True)
class _BoundedFrameDiscovery:
    frame_count: int
    exceeded_hard_cap: bool
    max_frame_size: tuple[int, int]


@dataclass(frozen=True, slots=True)
class PreprocessedVisionImage:
    data: bytes
    mime: str
    original_bytes: int
    processed_bytes: int
    original_mime: str
    width: int
    height: int
    is_animated: bool
    total_frames: int
    sampled_frames: int
    grid_cols: int
    grid_rows: int
    estimated_tokens: int
    degraded_text: str | None = None


_CacheKey = tuple[str, str, int, int, int]


class _VisionPreprocessCache:
    """Thread-safe LRU cache bounded by both item count and total payload bytes."""

    def __init__(
        self,
        *,
        max_items: int = DEFAULT_VISION_CACHE_MAX_ITEMS,
        max_total_bytes: int = DEFAULT_VISION_CACHE_MAX_TOTAL_BYTES,
    ) -> None:
        self.max_items: int = max(0, int(max_items))
        self.max_total_bytes: int = max(0, int(max_total_bytes))
        self._lock = threading.Lock()
        self._entries: OrderedDict[_CacheKey, PreprocessedVisionImage] = OrderedDict()
        self._total_bytes: int = 0

    def get(self, key: _CacheKey) -> PreprocessedVisionImage | None:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            self._entries.move_to_end(key)
            return item

    def put(self, key: _CacheKey, value: PreprocessedVisionImage) -> None:
        entry_bytes = len(value.data)
        if self.max_items <= 0 or self.max_total_bytes <= 0:
            return
        if entry_bytes > self.max_total_bytes:
            logger.debug(
                "Skipped caching preprocessed image (bytes=%d > cache_max_total_bytes=%d)",
                entry_bytes,
                self.max_total_bytes,
            )
            return

        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._total_bytes -= len(existing.data)
                self._entries[key] = value
                self._entries.move_to_end(key)
                self._total_bytes += entry_bytes
            else:
                self._entries[key] = value
                self._total_bytes += entry_bytes

            while (
                len(self._entries) > self.max_items
                or self._total_bytes > self.max_total_bytes
            ) and self._entries:
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes -= len(evicted.data)

            if self._total_bytes < 0:
                self._total_bytes = 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0

    def stats(self) -> tuple[int, int]:
        """Return ``(item_count, total_bytes)`` snapshot for diagnostics/tests."""
        with self._lock:
            return len(self._entries), self._total_bytes


_VISION_CACHE = _VisionPreprocessCache(
    max_items=DEFAULT_VISION_CACHE_MAX_ITEMS,
    max_total_bytes=DEFAULT_VISION_CACHE_MAX_TOTAL_BYTES,
)
_ASYNC_SEMAPHORE_LOCK = threading.Lock()
_LOOP_SEMAPHORES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()
_FALLBACK_LOOP_SEMAPHORES: dict[
    int, tuple[asyncio.AbstractEventLoop, int, asyncio.Semaphore]
] = {}
_WORKER_SEMAPHORE_LOCK = threading.Lock()
_WORKER_SEMAPHORE_LIMIT: int = DEFAULT_VISION_MAX_CONCURRENCY
_WORKER_SEMAPHORE: threading.BoundedSemaphore = threading.BoundedSemaphore(
    DEFAULT_VISION_MAX_CONCURRENCY
)


def _get_async_vision_semaphore() -> asyncio.Semaphore:
    """Return an ``asyncio.Semaphore`` bound safely to the current running event loop."""
    loop = asyncio.get_running_loop()
    limit = max(1, int(DEFAULT_VISION_MAX_CONCURRENCY))
    with _ASYNC_SEMAPHORE_LOCK:
        try:
            entry = _LOOP_SEMAPHORES.get(loop)
            if entry is not None and entry[0] == limit:
                return entry[1]
            sem = asyncio.Semaphore(limit)
            _LOOP_SEMAPHORES[loop] = (limit, sem)
            return sem
        except TypeError:
            stale_ids = [
                lid
                for lid, (lp, _, _) in _FALLBACK_LOOP_SEMAPHORES.items()
                if lp.is_closed()
            ]
            for lid in stale_ids:
                _FALLBACK_LOOP_SEMAPHORES.pop(lid, None)
            loop_id = id(loop)
            fb = _FALLBACK_LOOP_SEMAPHORES.get(loop_id)
            if fb is not None and fb[0] is loop and fb[1] == limit:
                return fb[2]
            sem = asyncio.Semaphore(limit)
            _FALLBACK_LOOP_SEMAPHORES[loop_id] = (loop, limit, sem)
            return sem


def _get_worker_vision_semaphore() -> threading.BoundedSemaphore:
    """Return a process-wide thread-safe semaphore enforcing ``DEFAULT_VISION_MAX_CONCURRENCY``."""
    global _WORKER_SEMAPHORE_LIMIT, _WORKER_SEMAPHORE
    limit = max(1, int(DEFAULT_VISION_MAX_CONCURRENCY))
    with _WORKER_SEMAPHORE_LOCK:
        if _WORKER_SEMAPHORE_LIMIT != limit:
            _WORKER_SEMAPHORE = threading.BoundedSemaphore(limit)
            _WORKER_SEMAPHORE_LIMIT = limit
        return _WORKER_SEMAPHORE


def clear_vision_preprocess_cache() -> None:
    """Clear all entries from the in-memory vision preprocessing LRU cache."""
    _VISION_CACHE.clear()


def _normalize_mime(raw_mime: str | None) -> str:
    cleaned = str(raw_mime or "").strip().lower().split(";", 1)[0].strip()
    return cleaned or "application/octet-stream"


def _looks_like_gif(raw_bytes: bytes, norm_mime: str) -> bool:
    if norm_mime == "image/gif" or norm_mime.endswith("/gif"):
        return True
    return len(raw_bytes) >= 6 and raw_bytes[:6] in _GIF_HEADERS


def _make_degraded_result(
    *,
    original_bytes: int,
    original_mime: str,
    is_animated_hint: bool,
) -> PreprocessedVisionImage:
    return PreprocessedVisionImage(
        data=b"",
        mime="",
        original_bytes=max(0, int(original_bytes)),
        processed_bytes=0,
        original_mime=original_mime,
        width=0,
        height=0,
        is_animated=is_animated_hint,
        total_frames=0,
        sampled_frames=0,
        grid_cols=0,
        grid_rows=0,
        estimated_tokens=0,
        degraded_text="[动图无法解析]" if is_animated_hint else "[图片无法解析]",
    )


def _estimate_vision_tokens(
    *,
    width: int,
    height: int,
    is_animated: bool,
    sampled_frames: int,
) -> int:
    """Estimate vision token cost from output pixel tiles (0 for empty/degraded outputs)."""
    if width <= 0 or height <= 0:
        return 0
    tiles_64 = math.ceil(width / 64) * math.ceil(height / 64)
    if is_animated and sampled_frames > 1:
        raw_anim = 450 + round(tiles_64 * 0.45) + sampled_frames * 6
        return max(450, min(650, int(raw_anim)))
    raw_static = 128 + round(tiles_64 * 0.68)
    return max(128, min(512, int(raw_static)))


def _select_uniform_frame_indices(span_frames: int, max_frames: int) -> list[int]:
    """Select ``K = min(span_frames, max_frames)`` strictly increasing indices including 0 and last."""
    n = max(1, int(span_frames))
    k = min(n, max(1, int(max_frames)))
    if k == 1:
        return [0]
    denom = k - 1
    last_idx = n - 1
    return [((i * last_idx) + (denom // 2)) // denom for i in range(k)]


def _resolve_grid_dimensions(sampled_count: int) -> tuple[int, int]:
    """Return ``(grid_cols, grid_rows)``: 1x1 for 1, 2x2 for 2..4, 3x3 for 5..9."""
    if sampled_count <= 1:
        return 1, 1
    if sampled_count <= 4:
        return 2, 2
    return 3, 3


def _resolve_pixel_ceiling(image_module: Any) -> int:
    pil_limit = getattr(image_module, "MAX_IMAGE_PIXELS", None)
    if isinstance(pil_limit, int) and pil_limit > 0:
        return min(_MAX_VISION_PIXELS, pil_limit)
    return _MAX_VISION_PIXELS


def _resolve_anim_frame_pixel_ceiling(static_pixel_limit: int) -> int:
    return min(static_pixel_limit, max(1, int(_MAX_ANIM_FRAME_PIXELS)))


def _check_pixel_ceiling(
    size: tuple[int, int],
    pixel_limit: int,
    *,
    label: str = "Image",
) -> None:
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid {label.lower()} dimensions: {width}x{height}")
    pixels = width * height
    if pixels > pixel_limit:
        raise ValueError(
            f"{label} pixel count {pixels} ({width}x{height}) exceeds safety limit {pixel_limit}"
        )


def _skip_gif_sub_blocks(data: bytes, pos: int) -> int:
    """Advance ``pos`` past a GIF sub-block sequence terminated by a zero-length byte."""
    n = len(data)
    while pos < n:
        sub_len = data[pos]
        pos += 1
        if sub_len == 0:
            break
        if pos + sub_len > n:
            return n
        pos += sub_len
    return pos


def _scan_gif_frame_info(
    raw_bytes: bytes,
    *,
    hard_cap: int = _MAX_ANIM_HARD_FRAME_CAP,
) -> _BoundedFrameDiscovery:
    """Scan GIF block headers in O(min(frames, hard_cap)) time and O(1) memory without pixel decoding.

    Stops immediately upon discovering ``hard_cap + 1`` image descriptors so hostile streams
    with tens of thousands of frames cannot trigger an unbounded Pillow ``n_frames`` scan.
    """
    n = len(raw_bytes)
    if n < 13 or raw_bytes[:6] not in _GIF_HEADERS:
        raise ValueError("Invalid or truncated GIF header")

    lsd_w, lsd_h, packed, _, _ = struct.unpack_from("<HHBBB", raw_bytes, 6)
    pos = 13
    if packed & 0x80:
        gct_bytes = 3 * (1 << ((packed & 0x07) + 1))
        if pos + gct_bytes > n:
            raise ValueError("Truncated GIF global color table")
        pos += gct_bytes

    max_w = lsd_w
    max_h = lsd_h
    frame_count = 0
    exceeded_cap = False
    cap = max(1, int(hard_cap))

    while pos < n:
        marker = raw_bytes[pos]
        pos += 1
        if marker == 0x3B:  # Trailer ';'
            break
        if marker == 0x00:  # Stray zero padding between blocks
            continue
        if marker == 0x21:  # Extension block '!'
            if pos >= n:
                break
            pos += 1  # Extension label
            pos = _skip_gif_sub_blocks(raw_bytes, pos)
            continue
        if marker == 0x2C:  # Image Descriptor ','
            if pos + 9 > n:
                raise ValueError("Truncated GIF image descriptor")
            left, top, width, height, img_packed = struct.unpack_from("<HHHHB", raw_bytes, pos)
            pos += 9
            max_w = max(max_w, left + width)
            max_h = max(max_h, top + height)
            if img_packed & 0x80:
                lct_bytes = 3 * (1 << ((img_packed & 0x07) + 1))
                if pos + lct_bytes > n:
                    if frame_count == 0:
                        raise ValueError("Truncated GIF local color table")
                    break
                pos += lct_bytes
            if pos >= n:
                break
            pos += 1  # LZW minimum code size
            pos = _skip_gif_sub_blocks(raw_bytes, pos)
            frame_count += 1
            if frame_count > cap:
                exceeded_cap = True
                break
            continue
        # Unknown non-zero block introducer: stop scanning safely.
        break

    if frame_count == 0:
        raise ValueError("GIF contains zero decodable image frames")

    return _BoundedFrameDiscovery(
        frame_count=cap if exceeded_cap else frame_count,
        exceeded_hard_cap=exceeded_cap,
        max_frame_size=(max_w, max_h),
    )


def _probe_webp_header(raw_bytes: bytes) -> tuple[tuple[int, int], bool] | None:
    """Parse WebP canvas size and VP8X animation flag from the first 30 bytes before ``Image.open``."""
    if len(raw_bytes) < 25 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WEBP":
        return None
    chunk = raw_bytes[12:16]
    if chunk == b"VP8X" and len(raw_bytes) >= 30:
        flags = raw_bytes[20]
        is_anim = bool(flags & 0x02)
        width = int.from_bytes(raw_bytes[24:27], "little") + 1
        height = int.from_bytes(raw_bytes[27:30], "little") + 1
        return (width, height), is_anim
    if chunk == b"VP8 " and len(raw_bytes) >= 30 and raw_bytes[23:26] == b"\x9d\x01\x2a":
        width = struct.unpack_from("<H", raw_bytes, 26)[0] & 0x3FFF
        height = struct.unpack_from("<H", raw_bytes, 28)[0] & 0x3FFF
        return (width, height), False
    if chunk == b"VP8L" and raw_bytes[20] == 0x2F:
        bits = struct.unpack_from("<I", raw_bytes, 21)[0]
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return (width, height), False
    return None


def _probe_png_header(raw_bytes: bytes) -> tuple[int, int] | None:
    """Parse PNG ``IHDR`` dimensions from the first 24 bytes before ``Image.open``."""
    if (
        len(raw_bytes) >= 24
        and raw_bytes[:8] == _PNG_SIGNATURE
        and raw_bytes[12:16] == b"IHDR"
    ):
        width, height = struct.unpack_from(">II", raw_bytes, 16)
        return width, height
    return None


def _discover_frame_count_bounded(
    img: Any,
    *,
    img_format: str,
    gif_discovery: _BoundedFrameDiscovery | None,
    hard_cap: int = _MAX_ANIM_HARD_FRAME_CAP,
) -> _BoundedFrameDiscovery:
    """Determine frame count without ever invoking an unbounded Pillow ``n_frames`` property scan."""
    cap = max(1, int(hard_cap))
    if gif_discovery is not None:
        return gif_discovery

    inst_dict = getattr(img, "__dict__", None)
    if isinstance(inst_dict, dict):
        # WebP and APNG populate `is_animated` and `n_frames` directly in `__dict__` during _open().
        raw_n = inst_dict.get("n_frames")
        is_anim = bool(inst_dict.get("is_animated", False))
        if is_anim and isinstance(raw_n, int) and raw_n > 1:
            exceeded = raw_n > cap
            return _BoundedFrameDiscovery(
                frame_count=cap if exceeded else raw_n,
                exceeded_hard_cap=exceeded,
                max_frame_size=img.size,
            )
        if not is_anim and img_format in ("WEBP", "PNG", "JPEG", "BMP", "PPM"):
            return _BoundedFrameDiscovery(
                frame_count=1,
                exceeded_hard_cap=False,
                max_frame_size=img.size,
            )

        # Fallback bounded seek probe only for unexpected plugins explicitly marked animated.
        if is_anim:
            discovered = 1
            exceeded = False
            max_w, max_h = img.size
            try:
                for probe_idx in range(1, cap + 1):
                    img.seek(probe_idx)
                    max_w = max(max_w, img.width)
                    max_h = max(max_h, img.height)
                    discovered = probe_idx + 1
                exceeded = True
                discovered = cap
            except EOFError:
                pass
            finally:
                try:
                    img.seek(0)
                except Exception:  # noqa: BLE001
                    pass
            return _BoundedFrameDiscovery(
                frame_count=discovered,
                exceeded_hard_cap=exceeded,
                max_frame_size=(max_w, max_h),
            )

    return _BoundedFrameDiscovery(
        frame_count=1,
        exceeded_hard_cap=False,
        max_frame_size=img.size,
    )


def _has_transparency_info(img: Any) -> bool:
    """Return True if metadata declares a non-None transparency key/table (e.g., PNG ``tRNS``)."""
    info = getattr(img, "info", None)
    return isinstance(info, dict) and info.get("transparency") is not None


def _extract_rgba_if_transparent(img: Any) -> Any | None:
    """Return an ``RGBA`` image if ``img`` has any non-opaque pixel (alpha/``tRNS``), else ``None``."""
    mode = getattr(img, "mode", "")
    if mode in _ALPHA_MODES:
        alpha_band = img.getchannel("A" if "A" in mode else "a")
        extrema = alpha_band.getextrema()
        if isinstance(extrema, tuple) and int(extrema[0]) < 255:
            return img if mode == "RGBA" else img.convert("RGBA")
        return None
    if _has_transparency_info(img):
        rgba = img.convert("RGBA")
        extrema = rgba.getchannel("A").getextrema()
        if isinstance(extrema, tuple) and int(extrema[0]) < 255:
            return rgba
        return None
    return None


def _has_real_transparency(img: Any) -> bool:
    """Return True if the image carries at least one non-opaque pixel."""
    return _extract_rgba_if_transparent(img) is not None


def _flatten_to_rgb_white(img: Any, image_module: Any) -> Any:
    """Convert any Pillow image mode to opaque RGB composited over ``#FFFFFF``."""
    mode = img.mode
    has_trns = _has_transparency_info(img)
    if mode == "RGB" and not has_trns:
        return img
    has_alpha = mode in _ALPHA_MODES or has_trns
    if has_alpha:
        rgba = img if mode == "RGBA" else img.convert("RGBA")
        bg = image_module.new("RGB", rgba.size, _WHITE_BG_RGB)
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    if mode.startswith("I;16"):
        # Scale 16-bit grayscale cleanly into 8-bit luminance before RGB conversion.
        return img.point(lambda px: px * (1.0 / 256.0)).convert("L").convert("RGB")
    return img.convert("RGB")


def _resize_to_fit(img: Any, max_w: int, max_h: int, image_module: Any) -> Any:
    """Proportionally downscale ``img`` with LANCZOS to fit ``(max_w, max_h)``; never upscale."""
    w, h = img.size
    if w <= max_w and h <= max_h:
        return img
    scale = min(max_w / w, max_h / h)
    new_w = min(max_w, max(1, int(round(w * scale))))
    new_h = min(max_h, max(1, int(round(h * scale))))
    return img.resize((new_w, new_h), image_module.Resampling.LANCZOS)


def _encode_jpeg(img: Any, quality: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _encode_adaptive_jpeg(
    img: Any,
    *,
    max_bytes: int,
    image_module: Any,
) -> tuple[bytes, int, int]:
    """Encode RGB image as JPEG using quality + side downscale ladders until ``<= max_bytes``."""
    current = img
    best_bytes = b""
    best_w, best_h = current.size

    # Step 1: Quality ladder at current dimensions
    for quality in _JPEG_QUALITY_LADDER:
        encoded = _encode_jpeg(current, quality)
        if not best_bytes or len(encoded) < len(best_bytes):
            best_bytes, best_w, best_h = encoded, current.width, current.height
        if len(encoded) <= max_bytes:
            return encoded, current.width, current.height

    # Step 2: Fallback canvas side ladder (960 -> 768 -> 576) with adaptive quality
    # Always resample directly from source `img` to avoid multi-generation blur.
    for target_side in _FALLBACK_SIDE_LADDER:
        if max(current.size) <= target_side:
            continue
        current = _resize_to_fit(img, target_side, target_side, image_module)
        for quality in _FALLBACK_QUALITY_LADDER:
            encoded = _encode_jpeg(current, quality)
            if len(encoded) < len(best_bytes):
                best_bytes, best_w, best_h = encoded, current.width, current.height
            if len(encoded) <= max_bytes:
                return encoded, current.width, current.height

    # Step 3: Emergency quality & shrink loop for extremely tight max_bytes or high-entropy noise
    if len(best_bytes) > max_bytes and max(current.size) <= 64:
        for quality in _EMERGENCY_QUALITY_LADDER:
            encoded = _encode_jpeg(current, quality)
            if not best_bytes or len(encoded) < len(best_bytes):
                best_bytes, best_w, best_h = encoded, current.width, current.height
            if len(encoded) <= max_bytes:
                logger.warning(
                    "Vision image required emergency quality %d at %dx%d (bytes=%d <= %d)",
                    quality,
                    current.width,
                    current.height,
                    len(encoded),
                    max_bytes,
                )
                return encoded, current.width, current.height

    while len(best_bytes) > max_bytes and max(current.size) > 64:
        next_side = max(64, int(max(current.size) * 0.75))
        if next_side >= max(current.size):
            next_side = max(64, max(current.size) - 32)
        current = _resize_to_fit(img, next_side, next_side, image_module)
        for quality in _EMERGENCY_QUALITY_LADDER:
            encoded = _encode_jpeg(current, quality)
            if len(encoded) < len(best_bytes):
                best_bytes, best_w, best_h = encoded, current.width, current.height
            if len(encoded) <= max_bytes:
                logger.warning(
                    "Vision image required emergency downscale to %dx%d (q=%d, bytes=%d <= %d)",
                    current.width,
                    current.height,
                    quality,
                    len(encoded),
                    max_bytes,
                )
                return encoded, current.width, current.height

    if not best_bytes or len(best_bytes) > max_bytes:
        raise _VisionEncodeLimitError(
            f"Vision JPEG compression reached floor ({best_w}x{best_h}, "
            f"bytes={len(best_bytes)} > max_bytes={max_bytes})"
        )
    return best_bytes, best_w, best_h


def _compute_storyboard_cell_precap(canvas_max_side: int, target_count: int) -> int:
    """Compute per-frame resize bound matching the final storyboard cell capacity."""
    grid_cols, _ = _resolve_grid_dimensions(target_count)
    if grid_cols <= 1:
        return canvas_max_side
    divider = 2 if canvas_max_side >= 120 else (1 if canvas_max_side >= 32 else 0)
    return max(1, (canvas_max_side - (grid_cols - 1) * divider) // grid_cols)


def _extract_animated_frames(
    img: Any,
    *,
    total_frames: int,
    exceeded_hard_cap: bool,
    max_frame_size: tuple[int, int],
    max_anim_frames: int,
    canvas_max_side: int,
    anim_frame_pixel_limit: int,
    aggregate_pixel_limit: int,
    image_module: Any,
) -> list[Any]:
    """Safely step through an animated image within per-frame and aggregate pixel budgets.

    Avoids converting unsampled intermediate frames to full-size RGBA; Pillow advances its
    internal composited frame buffer across intermediate frames during ``seek()``, while only
    the ``K <= 9`` sampled keyframes are flattened to RGB and immediately downscaled to cell size.
    """
    _check_pixel_ceiling(img.size, anim_frame_pixel_limit, label="Animated frame")
    _check_pixel_ceiling(max_frame_size, anim_frame_pixel_limit, label="Animated frame")

    frame_span = total_frames
    if exceeded_hard_cap or frame_span > _MAX_ANIM_HARD_FRAME_CAP:
        logger.warning(
            "Animated image exceeds hard frame cap (%d); bounding frame discovery and "
            "sampled window to first %d frames",
            _MAX_ANIM_HARD_FRAME_CAP,
            _MAX_ANIM_HARD_FRAME_CAP,
        )
        frame_span = _MAX_ANIM_HARD_FRAME_CAP

    base_frame_pixels = max(
        img.width * img.height,
        max_frame_size[0] * max_frame_size[1],
    )
    agg_limit = max(1, int(aggregate_pixel_limit))
    max_frames_by_budget = agg_limit // base_frame_pixels
    if max_frames_by_budget < 1:
        raise ValueError(
            f"Animated frame pixel count {base_frame_pixels} exceeds aggregate decode budget {agg_limit}"
        )
    if frame_span > max_frames_by_budget:
        logger.warning(
            "Animated image decode workload (%d frames x %d px = %d pixels) exceeds aggregate "
            "budget %d; capping decode window to first %d frame(s)",
            frame_span,
            base_frame_pixels,
            frame_span * base_frame_pixels,
            agg_limit,
            max_frames_by_budget,
        )
        frame_span = max_frames_by_budget

    target_indices = _select_uniform_frame_indices(frame_span, max_anim_frames)
    frame_precap_side = _compute_storyboard_cell_precap(canvas_max_side, len(target_indices))

    if frame_span > _MAX_ANIM_FULL_COMPOSITE_FRAMES:
        logger.warning(
            "Animated image has %d frames (> high-frame threshold %d); "
            "seeking directly across %d sampled target indices within aggregate pixel budget",
            total_frames,
            _MAX_ANIM_FULL_COMPOSITE_FRAMES,
            len(target_indices),
        )

    extracted: list[Any] = []
    cumulative_pixels = 0
    prev_decoded_idx = -1

    for idx in target_indices:
        step_frames = idx - prev_decoded_idx
        current_frame_pixels = max(base_frame_pixels, img.width * img.height)
        projected_pixels = cumulative_pixels + step_frames * current_frame_pixels
        if extracted and projected_pixels > agg_limit:
            logger.warning(
                "Animated image reached aggregate decode pixel budget (%d > %d) before frame %d; "
                "salvaging %d decoded frame(s)",
                projected_pixels,
                agg_limit,
                idx,
                len(extracted),
            )
            break

        try:
            img.seek(idx)
            _check_pixel_ceiling(img.size, anim_frame_pixel_limit, label="Animated frame")
            landed_frame_pixels = max(base_frame_pixels, img.width * img.height)
            cumulative_pixels += step_frames * landed_frame_pixels
            prev_decoded_idx = idx
            if extracted and cumulative_pixels > agg_limit:
                logger.warning(
                    "Animated image exceeded aggregate decode pixel budget (%d > %d) at frame %d; "
                    "salvaging %d decoded frame(s)",
                    cumulative_pixels,
                    agg_limit,
                    idx,
                    len(extracted),
                )
                break
            rgb_frame = _flatten_to_rgb_white(img, image_module)
        except (EOFError, OSError) as exc:
            if extracted:
                logger.warning(
                    "Animated image truncated/failed at frame %d/%d (%s); salvaging %d decoded frame(s)",
                    idx,
                    total_frames,
                    exc,
                    len(extracted),
                )
                break
            raise

        rgb_frame = _resize_to_fit(rgb_frame, frame_precap_side, frame_precap_side, image_module)
        if rgb_frame is img:
            # Detach from the mutable ImageFile frame cursor before seeking to the next frame.
            rgb_frame = rgb_frame.copy()
        extracted.append(rgb_frame)

    return extracted


def _compose_storyboard(
    frames: list[Any],
    *,
    canvas_max_side: int,
    image_module: Any,
    image_draw_module: Any,
) -> tuple[Any, int, int]:
    """Assemble sampled RGB frames into an aspect-preserving storyboard grid on ``#FFFFFF``."""
    count = len(frames)
    grid_cols, grid_rows = _resolve_grid_dimensions(count)
    if count == 1:
        single = _resize_to_fit(frames[0], canvas_max_side, canvas_max_side, image_module)
        return single, 1, 1

    divider = 2 if canvas_max_side >= 120 else (1 if canvas_max_side >= 32 else 0)
    max_cell_w = max(1, (canvas_max_side - (grid_cols - 1) * divider) // grid_cols)
    max_cell_h = max(1, (canvas_max_side - (grid_rows - 1) * divider) // grid_rows)

    ref_w = max(f.width for f in frames)
    ref_h = max(f.height for f in frames)
    scale = min(1.0, max_cell_w / ref_w, max_cell_h / ref_h)
    cell_w = min(max_cell_w, max(1, int(round(ref_w * scale))))
    cell_h = min(max_cell_h, max(1, int(round(ref_h * scale))))

    canvas_w = grid_cols * cell_w + (grid_cols - 1) * divider
    canvas_h = grid_rows * cell_h + (grid_rows - 1) * divider
    canvas = image_module.new("RGB", (canvas_w, canvas_h), _WHITE_BG_RGB)

    for idx, frame in enumerate(frames):
        row, col = divmod(idx, grid_cols)
        fitted = _resize_to_fit(frame, cell_w, cell_h, image_module)
        cell_x = col * (cell_w + divider)
        cell_y = row * (cell_h + divider)
        offset_x = cell_x + (cell_w - fitted.width) // 2
        offset_y = cell_y + (cell_h - fitted.height) // 2
        canvas.paste(fitted, (offset_x, offset_y))

    if divider > 0:
        draw = image_draw_module.Draw(canvas)
        for col in range(grid_cols - 1):
            x0 = col * (cell_w + divider) + cell_w
            draw.rectangle(
                [x0, 0, x0 + divider - 1, canvas_h - 1],
                fill=_GRID_DIVIDER_RGB,
            )
        for row in range(grid_rows - 1):
            y0 = row * (cell_h + divider) + cell_h
            draw.rectangle(
                [0, y0, canvas_w - 1, y0 + divider - 1],
                fill=_GRID_DIVIDER_RGB,
            )

    return canvas, grid_cols, grid_rows


def _preprocess_animated_image(
    img: Any,
    *,
    discovery: _BoundedFrameDiscovery,
    original_bytes: int,
    original_mime: str,
    max_side: int,
    max_bytes: int,
    max_anim_frames: int,
    anim_frame_pixel_limit: int,
    aggregate_pixel_limit: int,
    image_module: Any,
    image_draw_module: Any,
) -> PreprocessedVisionImage:
    canvas_cap = min(max_side, _MAX_STORYBOARD_CANVAS_SIDE)
    frames = _extract_animated_frames(
        img,
        total_frames=discovery.frame_count,
        exceeded_hard_cap=discovery.exceeded_hard_cap,
        max_frame_size=discovery.max_frame_size,
        max_anim_frames=max_anim_frames,
        canvas_max_side=canvas_cap,
        anim_frame_pixel_limit=anim_frame_pixel_limit,
        aggregate_pixel_limit=aggregate_pixel_limit,
        image_module=image_module,
    )
    if not frames:
        raise ValueError("Animated image produced zero decodable frames")

    storyboard, grid_cols, grid_rows = _compose_storyboard(
        frames,
        canvas_max_side=canvas_cap,
        image_module=image_module,
        image_draw_module=image_draw_module,
    )
    jpeg_bytes, out_w, out_h = _encode_adaptive_jpeg(
        storyboard,
        max_bytes=max_bytes,
        image_module=image_module,
    )
    sampled_count = len(frames)
    tokens = _estimate_vision_tokens(
        width=out_w,
        height=out_h,
        is_animated=True,
        sampled_frames=sampled_count,
    )
    return PreprocessedVisionImage(
        data=jpeg_bytes,
        mime="image/jpeg",
        original_bytes=original_bytes,
        processed_bytes=len(jpeg_bytes),
        original_mime=original_mime,
        width=out_w,
        height=out_h,
        is_animated=True,
        total_frames=discovery.frame_count,
        sampled_frames=sampled_count,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        estimated_tokens=tokens,
        degraded_text=None,
    )


def _preprocess_static_image(
    img: Any,
    *,
    img_format: str,
    original_bytes: int,
    original_mime: str,
    max_side: int,
    max_bytes: int,
    pixel_limit: int,
    image_module: Any,
    image_ops_module: Any,
) -> PreprocessedVisionImage:
    _check_pixel_ceiling(img.size, pixel_limit)

    if (
        img_format == "JPEG"
        and getattr(img, "mode", "") in ("RGB", "L", "YCbCr")
        and max(img.size) > max_side * 2
    ):
        try:
            img.draft("RGB", (max_side, max_side))
        except Exception as exc:  # noqa: BLE001
            logger.debug("JPEG draft downscale skipped (%s)", exc)

    orig_transparency = (getattr(img, "info", None) or {}).get("transparency")
    work = img
    try:
        work = image_ops_module.exif_transpose(img)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "EXIF transpose failed for %s image (%s); continuing without orientation transform",
            img_format or original_mime,
            exc,
        )
        work = img
    if (
        orig_transparency is not None
        and work is not img
        and isinstance(getattr(work, "info", None), dict)
        and work.info.get("transparency") is None
        and work.mode not in _ALPHA_MODES
    ):
        work.info["transparency"] = orig_transparency

    _check_pixel_ceiling(work.size, pixel_limit)

    # Preserve static transparent PNG (alpha or tRNS) when resized output fits within max_bytes.
    if img_format == "PNG":
        transparent_rgba = _extract_rgba_if_transparent(work)
        if transparent_rgba is not None:
            resized_rgba = _resize_to_fit(transparent_rgba, max_side, max_side, image_module)
            png_buf = io.BytesIO()
            resized_rgba.save(png_buf, format="PNG", optimize=True)
            png_bytes = png_buf.getvalue()
            if png_bytes and len(png_bytes) <= max_bytes:
                out_w, out_h = resized_rgba.size
                return PreprocessedVisionImage(
                    data=png_bytes,
                    mime="image/png",
                    original_bytes=original_bytes,
                    processed_bytes=len(png_bytes),
                    original_mime=original_mime,
                    width=out_w,
                    height=out_h,
                    is_animated=False,
                    total_frames=1,
                    sampled_frames=1,
                    grid_cols=1,
                    grid_rows=1,
                    estimated_tokens=_estimate_vision_tokens(
                        width=out_w,
                        height=out_h,
                        is_animated=False,
                        sampled_frames=1,
                    ),
                    degraded_text=None,
                )
            logger.info(
                "Transparent PNG (%dx%d) encoded to %d bytes (> max_bytes=%d); "
                "flattening to white-bg JPEG",
                resized_rgba.width,
                resized_rgba.height,
                len(png_bytes),
                max_bytes,
            )
            rgb_img = _flatten_to_rgb_white(resized_rgba, image_module)
        else:
            rgb_img = work if work.mode == "RGB" else _flatten_to_rgb_white(work, image_module)
            rgb_img = _resize_to_fit(rgb_img, max_side, max_side, image_module)
    else:
        rgb_img = _flatten_to_rgb_white(work, image_module)
        rgb_img = _resize_to_fit(rgb_img, max_side, max_side, image_module)

    jpeg_bytes, out_w, out_h = _encode_adaptive_jpeg(
        rgb_img,
        max_bytes=max_bytes,
        image_module=image_module,
    )
    return PreprocessedVisionImage(
        data=jpeg_bytes,
        mime="image/jpeg",
        original_bytes=original_bytes,
        processed_bytes=len(jpeg_bytes),
        original_mime=original_mime,
        width=out_w,
        height=out_h,
        is_animated=False,
        total_frames=1,
        sampled_frames=1,
        grid_cols=1,
        grid_rows=1,
        estimated_tokens=_estimate_vision_tokens(
            width=out_w,
            height=out_h,
            is_animated=False,
            sampled_frames=1,
        ),
        degraded_text=None,
    )


def preprocess_image_for_llm(
    raw_bytes: bytes,
    original_mime: str,
    *,
    cache_key: str | None = None,
    max_side: int = DEFAULT_VISION_MAX_SIDE,
    max_bytes: int = DEFAULT_VISION_MAX_BYTES,
    max_anim_frames: int = DEFAULT_VISION_MAX_ANIM_FRAMES,
) -> PreprocessedVisionImage:
    """Preprocess an image or animated GIF/WebP in memory for LLM multimodal input.

    Never mutates any file on disk. On corrupt, empty, or decompression-bomb input, logs a
    warning and returns a fail-safe degraded result with ``data=b""`` and ``degraded_text``.
    """
    norm_mime = _normalize_mime(original_mime)

    if isinstance(raw_bytes, (bytearray, memoryview)):
        raw_bytes = bytes(raw_bytes)
    if not isinstance(raw_bytes, bytes) or len(raw_bytes) == 0:
        is_gif_hint = norm_mime == "image/gif" or norm_mime.endswith("/gif")
        logger.warning(
            "Vision preprocessing received empty or invalid bytes (mime=%s); degrading safely",
            norm_mime,
        )
        return _make_degraded_result(
            original_bytes=0,
            original_mime=norm_mime,
            is_animated_hint=is_gif_hint,
        )

    original_size = len(raw_bytes)
    is_gif_hint = _looks_like_gif(raw_bytes, norm_mime)

    eff_max_side = max(16, int(max_side)) if int(max_side) > 0 else DEFAULT_VISION_MAX_SIDE
    eff_max_bytes = int(max_bytes) if int(max_bytes) > 0 else DEFAULT_VISION_MAX_BYTES
    raw_anim_frames = int(max_anim_frames)
    if raw_anim_frames <= 0:
        eff_max_anim_frames = DEFAULT_VISION_MAX_ANIM_FRAMES
    elif raw_anim_frames > _MAX_STORYBOARD_FRAMES:
        logger.debug(
            "Clamped max_anim_frames from %d to storyboard ceiling %d",
            raw_anim_frames,
            _MAX_STORYBOARD_FRAMES,
        )
        eff_max_anim_frames = _MAX_STORYBOARD_FRAMES
    else:
        eff_max_anim_frames = raw_anim_frames

    identity = (
        cache_key
        if isinstance(cache_key, str) and cache_key
        else hashlib.sha256(raw_bytes).hexdigest()
    )
    full_cache_key: _CacheKey = (
        identity,
        norm_mime,
        eff_max_side,
        eff_max_bytes,
        eff_max_anim_frames,
    )
    cached = _VISION_CACHE.get(full_cache_key)
    if cached is not None:
        return cached

    try:
        from PIL import Image, ImageDraw, ImageOps
    except ImportError as exc:
        logger.warning(
            "Pillow unavailable (%s); degrading vision image safely (mime=%s bytes=%d)",
            exc,
            norm_mime,
            original_size,
        )
        return _make_degraded_result(
            original_bytes=original_size,
            original_mime=norm_mime,
            is_animated_hint=is_gif_hint,
        )

    pixel_limit = _resolve_pixel_ceiling(Image)
    anim_frame_pixel_limit = _resolve_anim_frame_pixel_ceiling(pixel_limit)
    aggregate_pixel_limit = max(1, int(_MAX_ANIM_AGGREGATE_PIXELS))
    detected_animated = is_gif_hint

    try:
        gif_discovery: _BoundedFrameDiscovery | None = None
        if len(raw_bytes) >= 6 and raw_bytes[:6] in _GIF_HEADERS:
            # Validate GIF Logical Screen dimensions and scan bounded frame descriptors
            # BEFORE Pillow allocates buffers or walks frames.
            if len(raw_bytes) >= 13:
                lsd_w, lsd_h = struct.unpack_from("<HH", raw_bytes, 6)
                _check_pixel_ceiling((lsd_w, lsd_h), pixel_limit, label="GIF canvas")
            gif_discovery = _scan_gif_frame_info(
                raw_bytes,
                hard_cap=_MAX_ANIM_HARD_FRAME_CAP,
            )
            if gif_discovery.frame_count > 1:
                detected_animated = True
                _check_pixel_ceiling(
                    gif_discovery.max_frame_size,
                    anim_frame_pixel_limit,
                    label="Animated GIF frame",
                )
            else:
                _check_pixel_ceiling(
                    gif_discovery.max_frame_size,
                    pixel_limit,
                    label="GIF frame",
                )
        else:
            webp_probe = _probe_webp_header(raw_bytes)
            if webp_probe is not None:
                webp_size, webp_is_anim = webp_probe
                _check_pixel_ceiling(webp_size, pixel_limit, label="WebP image")
                if webp_is_anim:
                    detected_animated = True
                    _check_pixel_ceiling(
                        webp_size,
                        anim_frame_pixel_limit,
                        label="Animated WebP frame",
                    )
            else:
                png_size = _probe_png_header(raw_bytes)
                if png_size is not None:
                    _check_pixel_ceiling(png_size, pixel_limit, label="PNG image")

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = str(img.format or "").upper()
            _check_pixel_ceiling(img.size, pixel_limit)

            discovery = _discover_frame_count_bounded(
                img,
                img_format=img_format,
                gif_discovery=gif_discovery if img_format == "GIF" else None,
                hard_cap=_MAX_ANIM_HARD_FRAME_CAP,
            )

            if discovery.frame_count > 1:
                detected_animated = True
                result = _preprocess_animated_image(
                    img,
                    discovery=discovery,
                    original_bytes=original_size,
                    original_mime=norm_mime,
                    max_side=eff_max_side,
                    max_bytes=eff_max_bytes,
                    max_anim_frames=eff_max_anim_frames,
                    anim_frame_pixel_limit=anim_frame_pixel_limit,
                    aggregate_pixel_limit=aggregate_pixel_limit,
                    image_module=Image,
                    image_draw_module=ImageDraw,
                )
            else:
                detected_animated = False
                result = _preprocess_static_image(
                    img,
                    img_format=img_format,
                    original_bytes=original_size,
                    original_mime=norm_mime,
                    max_side=eff_max_side,
                    max_bytes=eff_max_bytes,
                    pixel_limit=pixel_limit,
                    image_module=Image,
                    image_ops_module=ImageOps,
                )
    except Image.DecompressionBombError as exc:
        logger.warning(
            "Rejected decompression-bomb vision image (mime=%s bytes=%d): %s",
            norm_mime,
            original_size,
            exc,
        )
        return _make_degraded_result(
            original_bytes=original_size,
            original_mime=norm_mime,
            is_animated_hint=detected_animated,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Vision image preprocessing failed (mime=%s bytes=%d err=%s): %s",
            norm_mime,
            original_size,
            type(exc).__name__,
            exc,
        )
        return _make_degraded_result(
            original_bytes=original_size,
            original_mime=norm_mime,
            is_animated_hint=detected_animated,
        )

    if not result.data or len(result.data) > eff_max_bytes:
        logger.warning(
            "Vision image preprocessing could not satisfy byte budget "
            "(mime=%s original_bytes=%d processed_bytes=%d max_bytes=%d); degrading safely",
            norm_mime,
            original_size,
            len(result.data),
            eff_max_bytes,
        )
        return _make_degraded_result(
            original_bytes=original_size,
            original_mime=norm_mime,
            is_animated_hint=detected_animated,
        )

    _VISION_CACHE.put(full_cache_key, result)
    return result


async def preprocess_image_for_llm_async(
    raw_bytes: bytes,
    original_mime: str,
    *,
    cache_key: str | None = None,
    max_side: int = DEFAULT_VISION_MAX_SIDE,
    max_bytes: int = DEFAULT_VISION_MAX_BYTES,
    max_anim_frames: int = DEFAULT_VISION_MAX_ANIM_FRAMES,
) -> PreprocessedVisionImage:
    """Async wrapper executing ``preprocess_image_for_llm`` under a bounded concurrency semaphore."""
    async_sem = _get_async_vision_semaphore()
    worker_sem = _get_worker_vision_semaphore()

    def _run_throttled() -> PreprocessedVisionImage:
        with worker_sem:
            return preprocess_image_for_llm(
                raw_bytes,
                original_mime,
                cache_key=cache_key,
                max_side=max_side,
                max_bytes=max_bytes,
                max_anim_frames=max_anim_frames,
            )

    async with async_sem:
        return await asyncio.to_thread(_run_throttled)
