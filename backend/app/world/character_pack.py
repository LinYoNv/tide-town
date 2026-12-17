"""SillyTavern PNG v2/v3 & JSON card parser and Tide Town character-pack ZIP import/export.

Security guarantees:
- Strictly prevents Zip Slip (rejects `..`, absolute paths, Windows drive prefixes, NUL bytes).
- Rejects ZIP symlinks, file counts > 80, and decompressed totals > 32 MiB (streaming chunk enforcement).
- Verifies every embedded image with Pillow (`Image.verify()` + format & pixel ceiling checks).
- Exports are sanitized (no private chat logs, no memories, no TTS secrets; `core_card.json` opt-in only).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import logging
import math
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

from app.config import APP_VERSION, AppError
from app.db.database import utc_now_iso

logger = logging.getLogger(__name__)

CHARACTER_PACK_FORMAT = "tide-town-character-pack"
CHARACTER_PACK_SCHEMA_VERSION = 1
ERR_CHAR_PACK_EXPORT_LIMIT = "ERR_CHAR_PACK_EXPORT_LIMIT"

CHAR_ZIP_MAX_BYTES: int = 32 * 1024 * 1024  # 32 MiB upload & decompressed ceiling
CHAR_ZIP_MAX_FILES: int = 80
CHAR_SINGLE_IMAGE_MAX_BYTES: int = 10 * 1024 * 1024  # 10 MiB per image
CHAR_JSON_MAX_BYTES: int = 5 * 1024 * 1024  # 5 MiB per JSON card
ST_PNG_MAX_BYTES: int = 15 * 1024 * 1024  # 15 MiB per SillyTavern PNG
MAX_IMAGE_PIXELS: int = 40_000_000  # Anti decompression bomb ceiling
MAX_PACK_WARDROBE_ITEMS: int = 200
MAX_PACK_CORE_CARDS: int = 100

VALID_CORE_CARD_KINDS = frozenset({"address", "profile", "boundary", "relationship", "promise", "rule"})

_ZIP_READ_CHUNK_SIZE = 64 * 1024
_ZIP_MAGIC_PREFIXES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_ASCII_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_UNSAFE_FILENAME_RE = re.compile(r'[\x00-\x1f\x7f"\\/:*?<>|]+')

_PILLOW_FORMAT_TO_MIME_EXT: dict[str, tuple[str, str]] = {
    "PNG": ("image/png", "png"),
    "JPEG": ("image/jpeg", "jpg"),
    "WEBP": ("image/webp", "webp"),
    "GIF": ("image/gif", "gif"),
}
_CHAR_ASSET_FORMATS = frozenset({"PNG", "JPEG", "WEBP"})
_WARDROBE_ASSET_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "GIF"})
_SECRET_KEY_PARTS = ("api_key", "secret", "token", "password", "authorization")

# Explicit export allowlist for per-character TTS configuration (prevents nested dict / secret leakage).
_TTS_EXPORT_NUMBER_KEYS: dict[str, tuple[float, float]] = {
    "speed": (0.5, 2.0),
    "volume": (-20.0, 20.0),
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "repetition_penalty": (0.1, 5.0),
}
_TTS_EXPORT_BOOL_KEYS: frozenset[str] = frozenset({"strip_narration", "preserve_emotion_tags"})
_TTS_EXPORT_STR_KEYS: frozenset[str] = frozenset({"model", "model_id", "format", "emotion", "language"})
_TTS_EXPORT_STR_LIST_KEYS: frozenset[str] = frozenset({"narration_patterns", "custom_regexes"})
_TTS_EXPORT_TEXT_FILTER_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "strip_cn_parens",
        "strip_en_parens",
        "strip_cn_quotes",
        "strip_en_quotes",
        "strip_angle_brackets",
        "strip_square_cn",
        "strip_asterisks",
        "preserve_emotion_tags",
    }
)
_TTS_EXPORT_MAX_STR_LEN = 100
_TTS_EXPORT_MAX_LIST_ITEMS = 32
_TTS_EXPORT_MAX_LIST_ITEM_LEN = 200
_ST_AVATAR_MIN_EDGE_PX = 256
_ST_AVATAR_SCALE_STEP = 0.85
_ST_AVATAR_MAX_RESIZE_PASSES = 10


@dataclass(slots=True)
class VerifiedImageAsset:
    """Validated image payload ready for atomic persistence."""

    data: bytes
    mime: str
    ext: str
    filename: str
    sha256: str


@dataclass(slots=True)
class ParsedCharacterPack:
    """Normalized import payload produced from ST PNG/JSON or Tide Town JSON/ZIP."""

    source_format: str  # st_v3 | st_v2 | st_v1 | tide_town_json | tide_town_zip
    character: dict[str, Any]
    avatar: VerifiedImageAsset | None = None
    reference_image: VerifiedImageAsset | None = None
    wardrobe: list[dict[str, Any]] = field(default_factory=list)
    wardrobe_images: dict[int, VerifiedImageAsset] = field(default_factory=dict)
    core_cards: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    first_mes: str = ""


def _is_secret_key(key: str) -> bool:
    low = key.strip().lower()
    return any(part in low for part in _SECRET_KEY_PARTS)


def find_nested_secret_keys(value: Any, *, prefix: str = "") -> list[str]:
    """Recursively scan nested dicts/lists for secret-like keys and return their dotted paths."""
    found: list[str] = []
    if isinstance(value, dict):
        for raw_k, sub_v in value.items():
            k_str = str(raw_k)
            path = f"{prefix}.{k_str}" if prefix else k_str
            if isinstance(raw_k, str) and _is_secret_key(raw_k):
                found.append(path)
            found.extend(find_nested_secret_keys(sub_v, prefix=path))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            item_path = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            found.extend(find_nested_secret_keys(item, prefix=item_path))
    return found


def _sanitize_str_list(raw: Any) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        tok = item.strip()
        if not tok or len(tok) > _TTS_EXPORT_MAX_LIST_ITEM_LEN:
            continue
        cleaned.append(tok)
        if len(cleaned) >= _TTS_EXPORT_MAX_LIST_ITEMS:
            break
    return cleaned


def sanitize_tts_config_for_export(raw_cfg: Any) -> dict[str, Any]:
    """Export ONLY an explicit allowlist of safe, non-secret TTS playback/filter parameters."""
    if isinstance(raw_cfg, dict):
        parsed = raw_cfg
    elif isinstance(raw_cfg, str) and raw_cfg.strip():
        try:
            parsed = json.loads(raw_cfg)
        except ValueError:
            logger.warning("Ignored malformed tts_config JSON during character export")
            return {}
    else:
        return {}

    if not isinstance(parsed, dict):
        return {}

    sanitized: dict[str, Any] = {}
    dropped_keys: list[str] = []

    for raw_key, val in parsed.items():
        if not isinstance(raw_key, str):
            dropped_keys.append(str(raw_key))
            continue
        key = raw_key.strip()
        if not key or _is_secret_key(key):
            dropped_keys.append(raw_key)
            continue

        if key in _TTS_EXPORT_NUMBER_KEYS:
            lo, hi = _TTS_EXPORT_NUMBER_KEYS[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                dropped_keys.append(key)
                continue
            fval = float(val)
            if not math.isfinite(fval) or not (lo <= fval <= hi):
                dropped_keys.append(key)
                continue
            sanitized[key] = round(fval, 4)
        elif key in _TTS_EXPORT_BOOL_KEYS:
            if isinstance(val, bool):
                sanitized[key] = val
            else:
                dropped_keys.append(key)
        elif key in _TTS_EXPORT_STR_KEYS:
            if isinstance(val, str) and val.strip() and len(val.strip()) <= _TTS_EXPORT_MAX_STR_LEN:
                sanitized[key] = val.strip()
            else:
                dropped_keys.append(key)
        elif key in _TTS_EXPORT_STR_LIST_KEYS:
            cleaned_list = _sanitize_str_list(val)
            if cleaned_list is not None:
                sanitized[key] = cleaned_list
            else:
                dropped_keys.append(key)
        elif key == "text_filter" and isinstance(val, dict):
            tf_clean: dict[str, Any] = {}
            tf_dropped: list[str] = []
            for tf_k, tf_v in val.items():
                if not isinstance(tf_k, str) or _is_secret_key(tf_k):
                    tf_dropped.append(f"text_filter.{tf_k}")
                    continue
                if tf_k in _TTS_EXPORT_TEXT_FILTER_BOOL_KEYS and isinstance(tf_v, bool):
                    tf_clean[tf_k] = tf_v
                elif tf_k == "custom_regexes":
                    regexes = _sanitize_str_list(tf_v)
                    if regexes is not None:
                        tf_clean["custom_regexes"] = regexes
                    else:
                        tf_dropped.append("text_filter.custom_regexes")
                else:
                    tf_dropped.append(f"text_filter.{tf_k}")
            if tf_clean:
                sanitized["text_filter"] = tf_clean
            dropped_keys.extend(tf_dropped)
        else:
            dropped_keys.append(key)

    if dropped_keys:
        logger.info(
            "Stripped %d non-allowlisted tts_config key(s) during character export: %s",
            len(dropped_keys),
            sorted(set(dropped_keys))[:20],
        )
    return sanitized


@dataclass
class CharacterPackBudgetTracker:
    """Shared import/export budget enforcer guaranteeing exported ZIPs always pass importer limits."""

    mode: str  # "import" | "export"
    max_files: int = field(default_factory=lambda: CHAR_ZIP_MAX_FILES)
    max_zip_bytes: int = field(default_factory=lambda: CHAR_ZIP_MAX_BYTES)
    max_single_image_bytes: int = field(default_factory=lambda: CHAR_SINGLE_IMAGE_MAX_BYTES)
    max_json_bytes: int = field(default_factory=lambda: CHAR_JSON_MAX_BYTES)
    max_wardrobe_items: int = field(default_factory=lambda: MAX_PACK_WARDROBE_ITEMS)
    max_core_cards: int = field(default_factory=lambda: MAX_PACK_CORE_CARDS)
    file_count: int = 0
    total_uncompressed_bytes: int = 0

    def _raise_limit(self, import_code: str, message: str, detail: dict[str, Any]) -> None:
        code = ERR_CHAR_PACK_EXPORT_LIMIT if self.mode == "export" else import_code
        logger.warning(
            "Character pack %s budget exceeded (%s): %s detail=%s",
            self.mode,
            code,
            message,
            detail,
        )
        raise AppError(code, message, status_code=400, detail=detail)

    def check_archive_bytes(self, compressed_bytes: int) -> None:
        if compressed_bytes > self.max_zip_bytes:
            max_mib = self.max_zip_bytes // (1024 * 1024)
            verb = "导出角色包" if self.mode == "export" else "ZIP 文件"
            self._raise_limit(
                "ERR_CHAR_PACK_ZIP_LIMIT",
                f"{verb}体积超过上限（当前 {compressed_bytes} 字节，最大 {max_mib} MiB）",
                {"bytes": compressed_bytes, "max_bytes": self.max_zip_bytes},
            )

    def check_wardrobe_count(self, count: int) -> None:
        if count > self.max_wardrobe_items:
            verb = "角色衣橱服饰超过导出上限" if self.mode == "export" else "角色包衣橱服饰超过上限"
            self._raise_limit(
                "ERR_CHAR_PACK_INVALID",
                f"{verb}（当前 {count} 件，最多 {self.max_wardrobe_items} 件）",
                {"wardrobe_count": count, "max_wardrobe_items": self.max_wardrobe_items},
            )

    def check_core_card_count(self, count: int) -> None:
        if count > self.max_core_cards:
            verb = "核心人物卡条目超过导出上限" if self.mode == "export" else "核心人物卡条目超过上限"
            self._raise_limit(
                "ERR_INVALID_CHARACTER_IMPORT",
                f"{verb}（当前 {count} 条，最多 {self.max_core_cards} 条）",
                {"core_card_count": count, "max_core_cards": self.max_core_cards},
            )

    def check_json_bytes(self, name: str, size: int) -> None:
        if size > self.max_json_bytes:
            max_mib = self.max_json_bytes // (1024 * 1024)
            verb = "导出" if self.mode == "export" else ""
            self._raise_limit(
                "ERR_CHAR_PACK_INVALID",
                f"{name} {verb}体积超过上限（当前 {size} 字节，最大 {max_mib} MiB）",
                {"filename": name, "bytes": size, "max_bytes": self.max_json_bytes},
            )

    def check_single_image_bytes(self, name: str, size: int) -> None:
        if size > self.max_single_image_bytes:
            max_mib = self.max_single_image_bytes // (1024 * 1024)
            verb = "导出单图" if self.mode == "export" else "图片"
            self._raise_limit(
                "ERR_INVALID_IMAGE",
                f"{verb}体积超过上限（当前 {size} 字节，最大 {max_mib} MiB）：{name}",
                {"filename": name, "bytes": size, "max_bytes": self.max_single_image_bytes},
            )

    def check_total_file_count(self, projected_files: int) -> None:
        if projected_files > self.max_files:
            verb = "角色包文件总数超过导出上限" if self.mode == "export" else "ZIP 压缩包文件数超过安全上限"
            self._raise_limit(
                "ERR_CHAR_PACK_ZIP_LIMIT",
                f"{verb}（当前 {projected_files} 个文件，最多 {self.max_files} 个文件）",
                {"file_count": projected_files, "max_files": self.max_files},
            )

    def reserve_file(self, name: str, *, declared_bytes: int = 0) -> None:
        self.file_count += 1
        self.check_total_file_count(self.file_count)
        if declared_bytes > self.max_zip_bytes or (self.total_uncompressed_bytes + declared_bytes) > self.max_zip_bytes:
            max_mib = self.max_zip_bytes // (1024 * 1024)
            projected = self.total_uncompressed_bytes + declared_bytes
            verb = "角色包解压总大小超过导出上限" if self.mode == "export" else "ZIP 解压总大小超过安全上限"
            self._raise_limit(
                "ERR_CHAR_PACK_ZIP_LIMIT",
                f"{verb}（预计 {projected} 字节，最大 {max_mib} MiB）：{name}",
                {
                    "filename": name,
                    "declared_bytes": declared_bytes,
                    "projected_bytes": projected,
                    "max_bytes": self.max_zip_bytes,
                },
            )

    def add_uncompressed_bytes(self, chunk_size: int, *, name: str = "") -> None:
        self.total_uncompressed_bytes += chunk_size
        if self.total_uncompressed_bytes > self.max_zip_bytes:
            max_mib = self.max_zip_bytes // (1024 * 1024)
            verb = "角色包解压总大小超过导出上限" if self.mode == "export" else "ZIP 实际解压总大小超过安全上限"
            suffix = f"：{name}" if name else ""
            self._raise_limit(
                "ERR_CHAR_PACK_ZIP_LIMIT",
                f"{verb}（当前 {self.total_uncompressed_bytes} 字节，最大 {max_mib} MiB）{suffix}",
                {
                    "filename": name,
                    "total_bytes": self.total_uncompressed_bytes,
                    "max_bytes": self.max_zip_bytes,
                },
            )


def _normalize_zip_rel_path(raw_name: str) -> str | None:
    """Normalize a ZIP entry path and strictly block Zip Slip (absolute paths, drives, `..`, NUL)."""
    if not isinstance(raw_name, str) or not raw_name or "\x00" in raw_name:
        return None
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or _WIN_DRIVE_RE.match(normalized):
        return None
    raw_segments = normalized.split("/")
    if any(seg == ".." for seg in raw_segments):
        return None
    parts = [p for p in raw_segments if p and p != "."]
    if not parts:
        return None
    return "/".join(parts)


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    unix_mode = (info.external_attr >> 16) & 0o170000
    return unix_mode == 0o120000


def verify_image_bytes(
    raw_bytes: bytes,
    *,
    filename: str = "image.png",
    allow_gif: bool = False,
    max_bytes: int | None = None,
) -> VerifiedImageAsset:
    """Verify image integrity, format, size, and pixel limits using Pillow."""
    limit = CHAR_SINGLE_IMAGE_MAX_BYTES if max_bytes is None else max_bytes
    if not raw_bytes:
        raise AppError("ERR_INVALID_IMAGE", f"图片文件为空：{filename}", status_code=400)
    if len(raw_bytes) > limit:
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"图片体积超过上限（最大 {limit // (1024 * 1024)} MiB）：{filename}",
            status_code=400,
            detail={"filename": filename, "bytes": len(raw_bytes), "max_bytes": limit},
        )

    allowed_formats = _WARDROBE_ASSET_FORMATS if allow_gif else _CHAR_ASSET_FORMATS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > MAX_IMAGE_PIXELS:
                raise AppError("ERR_INVALID_IMAGE", f"图片尺寸无效或超过安全上限：{filename}", status_code=400)
            img.verify()
    except AppError:
        raise
    except Image.DecompressionBombError as exc:
        logger.warning("Rejected decompression-bomb image %r: %s", filename, exc)
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"图片像素尺寸超过安全上限：{filename}",
            status_code=400,
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        logger.warning("Rejected invalid/corrupt image %r: %s", filename, exc)
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"图片文件损坏或格式不受支持：{filename}",
            status_code=400,
        ) from exc
    if fmt not in allowed_formats or fmt not in _PILLOW_FORMAT_TO_MIME_EXT:
        allowed_label = "PNG/JPEG/WEBP/GIF" if allow_gif else "PNG/JPEG/WEBP"
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"不支持的图片格式 {fmt or 'unknown'}（仅支持 {allowed_label}）：{filename}",
            status_code=400,
        )

    mime, ext = _PILLOW_FORMAT_TO_MIME_EXT[fmt]
    return VerifiedImageAsset(
        data=raw_bytes,
        mime=mime,
        ext=ext,
        filename=filename,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def _rebuild_clean_raster_frame(img: Image.Image, *, target_format: str) -> Image.Image:
    """Create a fresh pixel-only Pillow Image with zero inherited metadata (`info`, `exif`, text chunks)."""
    work = img
    if target_format in ("JPEG", "WEBP"):
        try:
            work = ImageOps.exif_transpose(img)
        except Exception:  # noqa: BLE001
            work = img

    if target_format == "JPEG":
        if work.mode not in ("RGB", "L"):
            work = work.convert("RGB")
    elif target_format == "PNG":
        if work.mode == "P":
            work = work.convert("RGBA" if "transparency" in (img.info or {}) else "RGB")
        elif work.mode not in ("RGB", "RGBA", "L", "LA", "1"):
            work = work.convert("RGBA" if "A" in work.mode else "RGB")
    elif target_format == "WEBP":
        if work.mode == "P":
            work = work.convert("RGBA" if "transparency" in (img.info or {}) else "RGB")
        elif work.mode not in ("RGB", "RGBA"):
            work = work.convert("RGBA" if "A" in work.mode else "RGB")
    elif target_format == "GIF":
        if work.mode not in ("P", "L", "RGB", "RGBA"):
            work = work.convert("RGBA")

    clean = Image.new(work.mode, work.size)
    clean.paste(work)
    return clean


def sanitize_image_bytes_for_export(
    raw_bytes: bytes,
    *,
    filename: str = "image.png",
    allow_gif: bool = False,
    max_bytes: int | None = None,
) -> tuple[bytes, str]:
    """Validate and strip non-pixel metadata (`chara`, `ccv3`, EXIF, XMP, comments) before exporting.

    Returns ``(clean_bytes, canonical_ext)``. Local source files on disk are never touched.
    """
    if not raw_bytes:
        raise AppError("ERR_INVALID_IMAGE", f"图片文件为空：{filename}", status_code=400)

    # First verify integrity, format, and pixel ceiling without failing yet on metadata bloat.
    allowed_formats = _WARDROBE_ASSET_FORMATS if allow_gif else _CHAR_ASSET_FORMATS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > MAX_IMAGE_PIXELS:
                raise AppError("ERR_INVALID_IMAGE", f"图片尺寸无效或超过安全上限：{filename}", status_code=400)
            img.verify()
    except AppError:
        raise
    except Image.DecompressionBombError as exc:
        logger.warning("Rejected decompression-bomb image on export %r: %s", filename, exc)
        raise AppError("ERR_INVALID_IMAGE", f"图片像素尺寸超过安全上限：{filename}", status_code=400) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        logger.warning("Rejected invalid/corrupt image on export %r: %s", filename, exc)
        raise AppError("ERR_INVALID_IMAGE", f"图片文件损坏或格式不受支持：{filename}", status_code=400) from exc

    if fmt not in allowed_formats or fmt not in _PILLOW_FORMAT_TO_MIME_EXT:
        allowed_label = "PNG/JPEG/WEBP/GIF" if allow_gif else "PNG/JPEG/WEBP"
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"不支持的图片格式 {fmt or 'unknown'}（仅支持 {allowed_label}）：{filename}",
            status_code=400,
        )

    _, canonical_ext = _PILLOW_FORMAT_TO_MIME_EXT[fmt]
    size_limit = CHAR_SINGLE_IMAGE_MAX_BYTES if max_bytes is None else max_bytes

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            raw_info_keys = sorted(str(k) for k in (img.info or {}).keys())
            raw_text_keys = sorted(str(k) for k in (getattr(img, "text", None) or {}).keys())
            had_meta = bool(
                raw_text_keys
                or any(k.lower() in ("chara", "ccv3", "exif", "xmp", "comment", "icc_profile") for k in raw_info_keys)
            )

            out = io.BytesIO()
            is_animated = bool(getattr(img, "is_animated", False)) and int(getattr(img, "n_frames", 1)) > 1
            if fmt == "GIF" and is_animated:
                frames: list[Image.Image] = []
                durations: list[int] = []
                for frame in ImageSequence.Iterator(img):
                    frame_copy = frame.convert("RGBA")
                    clean_frame = Image.new("RGBA", frame_copy.size)
                    clean_frame.paste(frame_copy)
                    frames.append(clean_frame)
                    durations.append(int(frame.info.get("duration", img.info.get("duration", 100)) or 100))
                frames[0].save(
                    out,
                    format="GIF",
                    save_all=True,
                    append_images=frames[1:],
                    duration=durations,
                    loop=int(img.info.get("loop", 0) or 0),
                    disposal=2,
                )
            elif fmt == "WEBP" and is_animated:
                frames = []
                durations = []
                for frame in ImageSequence.Iterator(img):
                    frame_copy = frame.convert("RGBA")
                    clean_frame = Image.new("RGBA", frame_copy.size)
                    clean_frame.paste(frame_copy)
                    frames.append(clean_frame)
                    durations.append(int(frame.info.get("duration", img.info.get("duration", 100)) or 100))
                frames[0].save(
                    out,
                    format="WEBP",
                    save_all=True,
                    append_images=frames[1:],
                    duration=durations,
                    loop=int(img.info.get("loop", 0) or 0),
                    quality=92,
                )
            else:
                clean = _rebuild_clean_raster_frame(img, target_format=fmt)
                if fmt == "PNG":
                    clean.save(out, format="PNG")
                    if len(out.getvalue()) > size_limit:
                        out = io.BytesIO()
                        clean.save(out, format="PNG", optimize=True, compress_level=9)
                elif fmt == "JPEG":
                    clean.save(out, format="JPEG", quality=92, optimize=True)
                elif fmt == "WEBP":
                    clean.save(out, format="WEBP", quality=92)
                else:
                    clean.save(out, format="GIF")
            clean_bytes = out.getvalue()
    except AppError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        logger.warning("Failed stripping metadata for export image %r: %s", filename, exc)
        raise AppError("ERR_INVALID_IMAGE", f"导出图片重编码失败：{filename}", status_code=400) from exc

    if had_meta:
        logger.info(
            "Stripped non-pixel image metadata on export: filename=%r fmt=%s raw_bytes=%d clean_bytes=%d keys=%s",
            filename,
            fmt,
            len(raw_bytes),
            len(clean_bytes),
            sorted(set(raw_info_keys + raw_text_keys))[:12],
        )
    return clean_bytes, canonical_ext


def _fit_st_png_avatar_within_limit(
    verified_avatar: VerifiedImageAsset,
    *,
    max_bytes: int | None = None,
) -> VerifiedImageAsset:
    """Ensure a valid 10~15 MiB SillyTavern PNG avatar fits within `CHAR_SINGLE_IMAGE_MAX_BYTES` without dropping it."""
    limit = CHAR_SINGLE_IMAGE_MAX_BYTES if max_bytes is None else max_bytes
    if len(verified_avatar.data) <= limit:
        return verified_avatar

    orig_len = len(verified_avatar.data)
    with Image.open(io.BytesIO(verified_avatar.data)) as img:
        img.load()
        orig_w, orig_h = img.size
        clean = _rebuild_clean_raster_frame(img, target_format="PNG")

    # Pass 0: strip text chunks & re-compress losslessly at full resolution
    buf = io.BytesIO()
    clean.save(buf, format="PNG", optimize=True, compress_level=9)
    candidate = buf.getvalue()
    cur_img = clean
    cur_w, cur_h = orig_w, orig_h

    # Iterative proportional Lanczos downscale until PNG fits within limit
    for _ in range(_ST_AVATAR_MAX_RESIZE_PASSES):
        if len(candidate) <= limit:
            break
        if max(cur_w, cur_h) <= _ST_AVATAR_MIN_EDGE_PX:
            break
        next_w = max(1, int(round(cur_w * _ST_AVATAR_SCALE_STEP)))
        next_h = max(1, int(round(cur_h * _ST_AVATAR_SCALE_STEP)))
        if next_w == cur_w and next_h == cur_h:
            break
        cur_img = clean.resize((next_w, next_h), Image.Resampling.LANCZOS)
        cur_w, cur_h = cur_img.size
        buf = io.BytesIO()
        cur_img.save(buf, format="PNG", optimize=True, compress_level=9)
        candidate = buf.getvalue()

    out_filename = verified_avatar.filename
    # Final fallback to WEBP/JPEG if pathological incompressible noise still exceeds limit
    if len(candidate) > limit:
        for fallback_fmt, fallback_ext, qualities in (
            ("WEBP", "webp", (90, 82, 72)),
            ("JPEG", "jpg", (90, 80, 70)),
        ):
            fb_img = _rebuild_clean_raster_frame(cur_img, target_format=fallback_fmt)
            for q in qualities:
                buf = io.BytesIO()
                fb_img.save(buf, format=fallback_fmt, quality=q)
                candidate = buf.getvalue()
                if len(candidate) <= limit:
                    stem = verified_avatar.filename.rsplit(".", 1)[0] if "." in verified_avatar.filename else verified_avatar.filename
                    out_filename = f"{stem}.{fallback_ext}"
                    break
            if len(candidate) <= limit:
                break

    fitted = verify_image_bytes(
        candidate,
        filename=out_filename,
        allow_gif=False,
        max_bytes=limit,
    )
    logger.info(
        "Downscaled oversized SillyTavern PNG avatar %r to fit %d-byte limit: %d -> %d bytes (%dx%d -> %dx%d, ext=%s)",
        verified_avatar.filename,
        limit,
        orig_len,
        len(fitted.data),
        orig_w,
        orig_h,
        cur_w,
        cur_h,
        fitted.ext,
    )
    return fitted


def _decode_base64_json(raw_b64: str, chunk_name: str) -> dict[str, Any]:
    compact = re.sub(r"\s+", "", raw_b64 or "")
    if not compact:
        raise AppError("ERR_INVALID_ST_CARD", f"PNG 区块 {chunk_name} 为空", status_code=400)
    padded = compact + "=" * (-len(compact) % 4)
    try:
        decoded = base64.b64decode(padded, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise AppError(
            "ERR_INVALID_ST_CARD",
            f"PNG 区块 {chunk_name} Base64 解码失败",
            status_code=400,
        ) from exc
    if len(decoded) > CHAR_JSON_MAX_BYTES:
        raise AppError(
            "ERR_INVALID_ST_CARD",
            f"角色卡元数据体积超过上限（最大 {CHAR_JSON_MAX_BYTES // (1024 * 1024)} MiB）",
            status_code=400,
        )
    try:
        obj = json.loads(decoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AppError(
            "ERR_INVALID_ST_CARD",
            f"PNG 区块 {chunk_name} 不是合法 UTF-8 JSON：{exc}",
            status_code=400,
        ) from exc
    if not isinstance(obj, dict):
        raise AppError("ERR_INVALID_ST_CARD", f"PNG 区块 {chunk_name} 顶层必须为 JSON 对象", status_code=400)
    return obj


def _clean_short_bio_candidate(raw: Any, max_chars: int = 280) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return ""
    cleaned = _HTML_TAG_RE.sub("", raw)
    cleaned = _MULTI_NL_RE.sub("\n\n", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def _compose_st_persona(data: dict[str, Any]) -> str:
    """Elegantly combine SillyTavern description/personality/scenario/mes_example into persona_text."""
    description = str(data.get("description") or "").strip()
    personality = str(data.get("personality") or "").strip()
    scenario = str(data.get("scenario") or "").strip()
    mes_example = str(data.get("mes_example") or "").strip()
    system_prompt = str(data.get("system_prompt") or "").strip()

    extra_sections: list[tuple[str, str]] = []
    if personality:
        extra_sections.append(("性格特点", personality))
    if scenario:
        extra_sections.append(("背景情境", scenario))
    if mes_example:
        extra_sections.append(("对话示例", mes_example))
    if system_prompt:
        extra_sections.append(("补充设定", system_prompt))

    if description and not extra_sections:
        return description

    parts: list[str] = []
    if description:
        parts.append(f"【角色设定】\n{description}")
    for title, content in extra_sections:
        parts.append(f"【{title}】\n{content}")
    return "\n\n".join(parts)


def _extract_st_tags(raw_tags: Any) -> list[str]:
    if not isinstance(raw_tags, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in raw_tags:
        if not isinstance(item, str):
            continue
        tok = item.strip()
        if not tok or len(tok) > 64:
            continue
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            result.append(tok)
        if len(result) >= 32:
            break
    return result


def _parse_sillytavern_dict(
    payload: dict[str, Any],
    *,
    chunk_hint: str | None = None,
    avatar: VerifiedImageAsset | None = None,
) -> ParsedCharacterPack:
    spec = str(payload.get("spec") or "").strip().lower()
    raw_data = payload.get("data")
    if isinstance(raw_data, dict):
        data = {**payload, **raw_data}
        if spec == "chara_card_v3" or chunk_hint == "ccv3":
            source_format = "st_v3"
        else:
            source_format = "st_v2"
    else:
        data = payload
        if spec == "chara_card_v3" or chunk_hint == "ccv3":
            source_format = "st_v3"
        elif spec == "chara_card_v2":
            source_format = "st_v2"
        else:
            source_format = "st_v1"

    raw_name = str(data.get("name") or "").strip()
    if not raw_name:
        raise AppError("ERR_INVALID_ST_CARD", "角色卡缺少有效的角色名称（name）", status_code=400)
    name = raw_name[:64].strip()

    persona_text = _compose_st_persona(data)
    first_mes = str(data.get("first_mes") or "").strip()
    creator_notes = str(data.get("creator_notes") or "").strip()

    short_bio = (
        _clean_short_bio_candidate(creator_notes)
        or _clean_short_bio_candidate(first_mes)
        or _clean_short_bio_candidate(data.get("personality"))
        or _clean_short_bio_candidate(data.get("description"))
    )

    aliases: list[str] = []
    raw_nick = data.get("nickname")
    if isinstance(raw_nick, str) and raw_nick.strip() and raw_nick.strip() != name:
        aliases.append(raw_nick.strip()[:64])
    raw_aliases = data.get("aliases")
    if isinstance(raw_aliases, list):
        for a in raw_aliases:
            if isinstance(a, str) and a.strip() and a.strip() != name and a.strip() not in aliases:
                aliases.append(a.strip()[:64])
            if len(aliases) >= 32:
                break

    tags = _extract_st_tags(data.get("tags"))

    appearance_tags = ""
    extensions = data.get("extensions")
    if isinstance(extensions, dict):
        tt_ext = extensions.get("tide_town")
        if isinstance(tt_ext, dict) and isinstance(tt_ext.get("appearance_tags"), str):
            appearance_tags = tt_ext["appearance_tags"].strip()[:500]

    character_dict: dict[str, Any] = {
        "name": name,
        "aliases": aliases,
        "short_bio": short_bio,
        "appearance_tags": appearance_tags,
        "persona_text": persona_text,
        "default_routine": {},
        "tts_provider": "fish_audio",
        "tts_voice_id": None,
        "tts_config": {},
    }

    return ParsedCharacterPack(
        source_format=source_format,
        character=character_dict,
        avatar=avatar,
        reference_image=avatar,
        wardrobe=[],
        wardrobe_images={},
        core_cards=[],
        tags=tags,
        first_mes=first_mes,
    )


def parse_sillytavern_png(raw_png: bytes, *, filename: str = "card.png") -> ParsedCharacterPack:
    """Parse a SillyTavern PNG v2/v3 character card (prefers `ccv3` chunk over `chara`), keeping the PNG as avatar."""
    if not raw_png or not raw_png.startswith(_PNG_MAGIC):
        raise AppError("ERR_INVALID_ST_CARD", "上传的文件不是有效的 PNG 图片", status_code=400)

    verified_avatar = verify_image_bytes(
        raw_png,
        filename=filename,
        allow_gif=False,
        max_bytes=ST_PNG_MAX_BYTES,
    )

    try:
        with Image.open(io.BytesIO(raw_png)) as img:
            # Fully decode the validated PNG stream so post-IDAT tEXt / iTXt / zTXt chunks are populated.
            img.load()
            info: dict[str, Any] = dict(img.info or {})
            text_chunks = getattr(img, "text", None)
            if isinstance(text_chunks, dict):
                info.update(text_chunks)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise AppError("ERR_INVALID_ST_CARD", f"无法读取 PNG 元数据：{exc}", status_code=400) from exc

    lower_map = {str(k).lower(): v for k, v in info.items() if isinstance(k, str)}
    chunk_name: str | None = None
    raw_chunk: Any = None
    if "ccv3" in lower_map and lower_map["ccv3"]:
        chunk_name = "ccv3"
        raw_chunk = lower_map["ccv3"]
    elif "chara" in lower_map and lower_map["chara"]:
        chunk_name = "chara"
        raw_chunk = lower_map["chara"]

    if chunk_name is None or not isinstance(raw_chunk, (str, bytes)):
        raise AppError(
            "ERR_INVALID_ST_CARD",
            "该 PNG 图片未包含 SillyTavern 角色卡元数据（缺少 ccv3 或 chara 文本区块）",
            status_code=400,
        )

    b64_text = raw_chunk.decode("utf-8", errors="replace") if isinstance(raw_chunk, bytes) else str(raw_chunk)
    payload = _decode_base64_json(b64_text, chunk_name)

    # Align 10~15 MiB ST PNG avatars to the 10 MiB character-assets ceiling via proportional downscale
    # rather than silently dropping the avatar/reference image.
    usable_avatar = _fit_st_png_avatar_within_limit(verified_avatar)
    return _parse_sillytavern_dict(payload, chunk_hint=chunk_name, avatar=usable_avatar)


def _normalize_core_cards(raw_cards: Any) -> list[dict[str, Any]]:
    if raw_cards is None:
        return []
    if isinstance(raw_cards, dict) and isinstance(raw_cards.get("cards"), list):
        raw_list = raw_cards["cards"]
    elif isinstance(raw_cards, list):
        raw_list = raw_cards
    else:
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "core_card.json 格式无效", status_code=400)

    if len(raw_list) > MAX_PACK_CORE_CARDS:
        raise AppError(
            "ERR_INVALID_CHARACTER_IMPORT",
            f"核心人物卡条目超过上限（最多 {MAX_PACK_CORE_CARDS} 条）",
            status_code=400,
        )

    cards: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for idx, entry in enumerate(raw_list):
        if not isinstance(entry, dict):
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"core_cards[{idx}] 必须为对象", status_code=400)
        raw_label = entry.get("label")
        raw_content = entry.get("content")
        if not isinstance(raw_label, str) or not raw_label.strip() or len(raw_label.strip()) > 64:
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"core_cards[{idx}].label 必须为 1~64 字非空字符串", status_code=400)
        if not isinstance(raw_content, str) or not raw_content.strip() or len(raw_content) > 2_000:
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"core_cards[{idx}].content 必须为 1~2000 字非空字符串", status_code=400)
        label = raw_label.strip()
        if label in seen_labels:
            continue
        seen_labels.add(label)

        kind = str(entry.get("kind") or "profile").strip()
        if kind not in VALID_CORE_CARD_KINDS:
            kind = "profile"
        raw_prio = entry.get("priority", 50)
        if isinstance(raw_prio, bool) or not isinstance(raw_prio, int):
            priority = 50
        else:
            priority = max(0, min(100, raw_prio))
        cards.append(
            {
                "label": label,
                "kind": kind,
                "content": raw_content,  # preserve verbatim
                "priority": priority,
            }
        )
    return cards


def parse_character_json_card(raw_json: bytes | dict[str, Any]) -> ParsedCharacterPack:
    """Parse either a Tide Town native character JSON card or a SillyTavern v1/v2/v3 JSON card."""
    if isinstance(raw_json, dict):
        payload = raw_json
    else:
        if not raw_json:
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", "上传的 JSON 文件为空", status_code=400)
        if len(raw_json) > CHAR_JSON_MAX_BYTES:
            raise AppError(
                "ERR_INVALID_CHARACTER_IMPORT",
                f"JSON 文件超过上限（最大 {CHAR_JSON_MAX_BYTES // (1024 * 1024)} MiB）",
                status_code=400,
            )
        try:
            payload = json.loads(raw_json.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"JSON 解析失败：{exc}", status_code=400) from exc

    if not isinstance(payload, dict):
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "角色卡 JSON 顶层必须为对象", status_code=400)

    is_native = (
        payload.get("format") in ("tide-town-character-card", CHARACTER_PACK_FORMAT)
        or (isinstance(payload.get("character"), dict) and "persona_text" in payload["character"])
    )
    if is_native:
        char_obj = payload.get("character")
        if not isinstance(char_obj, dict):
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", "character 字段必须为对象", status_code=400)
        wardrobe_raw = payload.get("wardrobe")
        wardrobe = wardrobe_raw if isinstance(wardrobe_raw, list) else []
        core_cards = _normalize_core_cards(payload.get("core_cards"))
        return ParsedCharacterPack(
            source_format="tide_town_json",
            character=dict(char_obj),
            wardrobe=list(wardrobe),
            core_cards=core_cards,
        )

    return _parse_sillytavern_dict(payload)


def unpack_character_pack_zip(raw_zip: bytes) -> ParsedCharacterPack:
    """Safely unpack a Tide Town `.zip` character pack with Zip Slip, symlink, bomb, and Pillow image defenses."""
    if not raw_zip or not raw_zip.startswith(_ZIP_MAGIC_PREFIXES):
        raise AppError("ERR_CHAR_PACK_BAD_ZIP", "上传的 ZIP 文件格式无效", status_code=400)

    budget = CharacterPackBudgetTracker(mode="import")
    budget.check_archive_bytes(len(raw_zip))

    entries: dict[str, bytes] = {}

    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if _is_zip_symlink(info):
                    logger.warning("Rejected character-pack ZIP symlink entry: %r", info.filename)
                    raise AppError(
                        "ERR_CHAR_PACK_UNSAFE_ZIP",
                        f"ZIP 压缩包不允许包含符号链接：{info.filename}",
                        status_code=400,
                    )

                norm_path = _normalize_zip_rel_path(info.filename)
                if norm_path is None:
                    logger.warning("Rejected character-pack ZIP unsafe path (Zip Slip): %r", info.filename)
                    raise AppError(
                        "ERR_CHAR_PACK_UNSAFE_ZIP",
                        f"ZIP 压缩包包含非法路径（禁止绝对路径或 ..）：{info.filename}",
                        status_code=400,
                    )

                if norm_path.startswith("__MACOSX/") or norm_path.endswith("/.DS_Store") or norm_path == ".DS_Store":
                    continue

                budget.reserve_file(norm_path, declared_bytes=info.file_size)

                chunks: list[bytes] = []
                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(_ZIP_READ_CHUNK_SIZE)
                        if not chunk:
                            break
                        budget.add_uncompressed_bytes(len(chunk), name=norm_path)
                        chunks.append(chunk)
                entries[norm_path] = b"".join(chunks)
    except AppError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError, EOFError) as exc:
        logger.warning("Failed to unpack character-pack ZIP: %s", type(exc).__name__)
        raise AppError(
            "ERR_CHAR_PACK_BAD_ZIP",
            f"ZIP 压缩包损坏或无法解压（{type(exc).__name__}）",
            status_code=400,
        ) from exc

    if not entries:
        raise AppError("ERR_CHAR_PACK_BAD_ZIP", "ZIP 压缩包为空", status_code=400)

    # Support root or single wrapper folder
    prefix = ""
    if "character.json" not in entries and "manifest.json" not in entries:
        top_folders = {p.split("/", 1)[0] for p in entries if "/" in p}
        if len(top_folders) == 1:
            cand_prefix = f"{next(iter(top_folders))}/"
            if f"{cand_prefix}character.json" in entries or f"{cand_prefix}manifest.json" in entries:
                prefix = cand_prefix

    rel_entries: dict[str, bytes] = {}
    for path, raw in entries.items():
        rel = path[len(prefix) :] if prefix and path.startswith(prefix) else path
        rel_entries[rel] = raw

    if "manifest.json" in rel_entries:
        manifest_bytes = rel_entries["manifest.json"]
        budget.check_json_bytes("manifest.json", len(manifest_bytes))
        try:
            manifest_obj = json.loads(manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AppError("ERR_CHAR_PACK_INVALID", f"manifest.json 解析失败：{exc}", status_code=400) from exc
        if not isinstance(manifest_obj, dict):
            raise AppError("ERR_CHAR_PACK_INVALID", "manifest.json 顶层必须为 JSON 对象", status_code=400)
        fmt = manifest_obj.get("format")
        if fmt is not None and fmt != CHARACTER_PACK_FORMAT:
            raise AppError("ERR_CHAR_PACK_INVALID", f"不支持的角色包格式：{fmt}", status_code=400)
    else:
        manifest_obj = {}

    if "character.json" not in rel_entries:
        raise AppError("ERR_CHAR_PACK_MISSING_CHARACTER", "ZIP 角色包缺少 character.json", status_code=400)

    char_bytes = rel_entries["character.json"]
    budget.check_json_bytes("character.json", len(char_bytes))
    try:
        char_payload = json.loads(char_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AppError("ERR_CHAR_PACK_INVALID", f"character.json 解析失败：{exc}", status_code=400) from exc
    if not isinstance(char_payload, dict):
        raise AppError("ERR_CHAR_PACK_INVALID", "character.json 顶层必须为 JSON 对象", status_code=400)

    # Support both direct character object and {character: {...}, wardrobe: [...]} shape inside character.json
    if isinstance(char_payload.get("character"), dict) and "persona_text" in char_payload["character"]:
        char_data = dict(char_payload["character"])
        wardrobe_raw = char_payload.get("wardrobe")
        if wardrobe_raw is None and isinstance(char_data.get("wardrobe"), list):
            wardrobe_raw = char_data.pop("wardrobe")
    else:
        char_data = dict(char_payload)
        wardrobe_raw = char_data.pop("wardrobe", [])

    if wardrobe_raw is None:
        wardrobe_raw = []
    if not isinstance(wardrobe_raw, list):
        raise AppError("ERR_CHAR_PACK_INVALID", "character.json 中的 wardrobe 必须为数组", status_code=400)
    budget.check_wardrobe_count(len(wardrobe_raw))

    core_cards: list[dict[str, Any]] = []
    if "core_card.json" in rel_entries:
        cc_bytes = rel_entries["core_card.json"]
        budget.check_json_bytes("core_card.json", len(cc_bytes))
        try:
            cc_obj = json.loads(cc_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AppError("ERR_CHAR_PACK_INVALID", f"core_card.json 解析失败：{exc}", status_code=400) from exc
        core_cards = _normalize_core_cards(cc_obj)
        budget.check_core_card_count(len(core_cards))

    json_control_files = {"manifest.json", "character.json", "core_card.json"}
    image_map: dict[str, bytes] = {}
    for rel_path, raw in rel_entries.items():
        if rel_path in json_control_files:
            continue
        image_map[rel_path] = raw

    def _resolve_ref_path(ref: Any) -> str | None:
        if not isinstance(ref, str) or not ref.strip():
            return None
        norm = _normalize_zip_rel_path(ref.strip())
        if norm is None:
            raise AppError("ERR_CHAR_PACK_UNSAFE_ZIP", f"角色包引用了非法路径：{ref}", status_code=400)
        return norm

    # Resolve avatar
    avatar_asset: VerifiedImageAsset | None = None
    avatar_ref = _resolve_ref_path(
        char_data.pop("avatar_file", None)
        or (manifest_obj.get("assets", {}).get("avatar") if isinstance(manifest_obj.get("assets"), dict) else None)
    )
    if avatar_ref and avatar_ref in image_map:
        avatar_asset = verify_image_bytes(image_map[avatar_ref], filename=avatar_ref, allow_gif=False)
    else:
        for cand_name in sorted(image_map.keys()):
            if cand_name.startswith("avatar.") and "/" not in cand_name:
                avatar_asset = verify_image_bytes(image_map[cand_name], filename=cand_name, allow_gif=False)
                break

    # Resolve reference image (first valid entry in reference_images)
    ref_asset: VerifiedImageAsset | None = None
    raw_ref_list = char_data.pop("reference_images", None)
    if raw_ref_list is None and isinstance(manifest_obj.get("assets"), dict):
        raw_ref_list = manifest_obj["assets"].get("reference_images")
    if isinstance(raw_ref_list, list):
        for ref_item in raw_ref_list:
            ref_path = _resolve_ref_path(ref_item)
            if ref_path and ref_path in image_map:
                ref_asset = verify_image_bytes(image_map[ref_path], filename=ref_path, allow_gif=False)
                break
    if ref_asset is None:
        for cand_name in sorted(image_map.keys()):
            if cand_name.startswith("reference_images/"):
                ref_asset = verify_image_bytes(image_map[cand_name], filename=cand_name, allow_gif=False)
                break

    # Resolve wardrobe images and strip image_file keys before standard wardrobe validation
    wardrobe_list: list[dict[str, Any]] = []
    wardrobe_images: dict[int, VerifiedImageAsset] = {}
    manifest_wardrobe_imgs = (
        manifest_obj.get("assets", {}).get("wardrobe_images")
        if isinstance(manifest_obj.get("assets"), dict)
        else None
    )
    for idx, entry in enumerate(wardrobe_raw):
        if not isinstance(entry, dict):
            raise AppError("ERR_CHAR_PACK_INVALID", f"wardrobe[{idx}] 必须为对象", status_code=400)
        item_copy = dict(entry)
        img_ref_raw = item_copy.pop("image_file", None)
        if not img_ref_raw and isinstance(manifest_wardrobe_imgs, dict):
            img_ref_raw = manifest_wardrobe_imgs.get(str(idx))
        img_ref = _resolve_ref_path(img_ref_raw)
        if img_ref and img_ref in image_map:
            wardrobe_images[idx] = verify_image_bytes(image_map[img_ref], filename=img_ref, allow_gif=True)
        wardrobe_list.append(item_copy)

    # Verify any remaining non-JSON files inside the ZIP so unexpected executables/garbage are rejected
    verified_paths = set()
    if avatar_asset is not None:
        verified_paths.add(avatar_asset.filename)
    if ref_asset is not None:
        verified_paths.add(ref_asset.filename)
    for w_img in wardrobe_images.values():
        verified_paths.add(w_img.filename)
    for rel_path, raw in image_map.items():
        if rel_path not in verified_paths:
            verify_image_bytes(raw, filename=rel_path, allow_gif=True)

    return ParsedCharacterPack(
        source_format="tide_town_zip",
        character=char_data,
        avatar=avatar_asset,
        reference_image=ref_asset,
        wardrobe=wardrobe_list,
        wardrobe_images=wardrobe_images,
        core_cards=core_cards,
    )


def parse_character_upload(raw_bytes: bytes, *, filename: str = "") -> ParsedCharacterPack:
    """Auto-detect character upload format by magic bytes first (.zip / .png / .json) and parse safely."""
    if not raw_bytes:
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "上传的文件为空", status_code=400)

    lower_name = (filename or "").strip().lower()
    if raw_bytes.startswith(_ZIP_MAGIC_PREFIXES):
        return unpack_character_pack_zip(raw_bytes)
    if raw_bytes.startswith(_PNG_MAGIC):
        return parse_sillytavern_png(raw_bytes, filename=filename or "card.png")
    if lower_name.endswith(".zip"):
        raise AppError("ERR_CHAR_PACK_BAD_ZIP", "上传的 .zip 文件格式无效或已损坏", status_code=400)
    if lower_name.endswith(".png"):
        raise AppError("ERR_INVALID_ST_CARD", "上传的 .png 文件格式无效或已损坏", status_code=400)
    return parse_character_json_card(raw_bytes)


def build_character_pack_zip(
    *,
    character: dict[str, Any],
    wardrobe_items: list[dict[str, Any]],
    avatar: tuple[bytes, str] | None = None,
    reference_images: list[tuple[str, bytes, str]] | None = None,
    wardrobe_images: dict[int, tuple[bytes, str]] | None = None,
    core_cards: list[dict[str, Any]] | None = None,
    include_core_card: bool = False,
) -> bytes:
    """Build a sanitized Tide Town `.zip` character pack strictly enforcing importer-aligned budgets."""
    exported_at = utc_now_iso()
    includes_core = bool(include_core_card)
    budget = CharacterPackBudgetTracker(mode="export")

    budget.check_wardrobe_count(len(wardrobe_items))
    if includes_core:
        budget.check_core_card_count(len(core_cards or []))

    # Fail fast on projected entry count before spending CPU stripping dozens of images.
    w_img_map = wardrobe_images or {}
    valid_refs = [(stem, raw, ext) for stem, raw, ext in (reference_images or ()) if raw]
    valid_wardrobe_img_indices = [
        idx for idx in range(len(wardrobe_items)) if idx in w_img_map and bool(w_img_map[idx][0])
    ]
    control_file_count = 2 + (1 if includes_core else 0)
    projected_file_count = (
        control_file_count
        + (1 if (avatar is not None and avatar[0]) else 0)
        + len(valid_refs)
        + len(valid_wardrobe_img_indices)
    )
    budget.check_total_file_count(projected_file_count)

    assets_manifest: dict[str, Any] = {
        "avatar": None,
        "reference_images": [],
        "wardrobe_images": {},
    }

    sanitized_tts_cfg = sanitize_tts_config_for_export(character.get("tts_config"))

    char_export: dict[str, Any] = {
        "name": str(character.get("name") or ""),
        "aliases": list(character.get("aliases") or []),
        "short_bio": str(character.get("short_bio") or ""),
        "appearance_tags": str(character.get("appearance_tags") or ""),
        "persona_text": str(character.get("persona_text") or ""),  # verbatim
        "default_routine": dict(character.get("default_routine") or {}),
        "tts_provider": str(character.get("tts_provider") or "fish_audio"),
        "tts_voice_id": character.get("tts_voice_id"),
        "tts_config": sanitized_tts_cfg,
        "avatar_file": None,
        "reference_images": [],
        "wardrobe": [],
    }

    zip_entries: list[tuple[str, bytes]] = []

    def _stage_entry(path: str, data: bytes) -> None:
        budget.reserve_file(path, declared_bytes=len(data))
        budget.add_uncompressed_bytes(len(data), name=path)
        zip_entries.append((path, data))

    if avatar is not None and avatar[0]:
        av_bytes_raw, av_ext_hint = avatar
        clean_av_bytes, clean_av_ext = sanitize_image_bytes_for_export(
            av_bytes_raw,
            filename=f"avatar.{re.sub(r'[^a-z0-9]', '', av_ext_hint.lower()) or 'png'}",
            allow_gif=False,
            max_bytes=budget.max_single_image_bytes,
        )
        av_path = f"avatar.{clean_av_ext}"
        budget.check_single_image_bytes(av_path, len(clean_av_bytes))
        _stage_entry(av_path, clean_av_bytes)
        char_export["avatar_file"] = av_path
        assets_manifest["avatar"] = av_path

    for idx, (stem, ref_bytes_raw, ref_ext_hint) in enumerate(valid_refs):
        safe_stem = _ASCII_SLUG_RE.sub("_", stem).strip("_") or f"ref_{idx}"
        hint_ext = re.sub(r"[^a-z0-9]", "", ref_ext_hint.lower()) or "png"
        clean_ref_bytes, clean_ref_ext = sanitize_image_bytes_for_export(
            ref_bytes_raw,
            filename=f"reference_images/{safe_stem}.{hint_ext}",
            allow_gif=False,
            max_bytes=budget.max_single_image_bytes,
        )
        ref_path = f"reference_images/{safe_stem}.{clean_ref_ext}"
        budget.check_single_image_bytes(ref_path, len(clean_ref_bytes))
        _stage_entry(ref_path, clean_ref_bytes)
        char_export["reference_images"].append(ref_path)
        assets_manifest["reference_images"].append(ref_path)

    for idx, item in enumerate(wardrobe_items):
        item_entry: dict[str, Any] = {
            "name": str(item.get("name") or ""),
            "category": str(item.get("category") or "outdoor"),
            "description": str(item.get("description") or ""),
            "visual_tags": str(item.get("visual_tags") or ""),
            "seasons": list(item.get("seasons") or []),
            "weather_tags": list(item.get("weather_tags") or []),
            "is_favorite": bool(item.get("is_favorite", False)),
            "image_style": str(item.get("image_style") or ""),
            "image_file": None,
        }
        if idx in w_img_map and w_img_map[idx][0]:
            w_bytes_raw, w_ext_hint = w_img_map[idx]
            hint_ext = re.sub(r"[^a-z0-9]", "", w_ext_hint.lower()) or "png"
            clean_w_bytes, clean_w_ext = sanitize_image_bytes_for_export(
                w_bytes_raw,
                filename=f"wardrobe/item_{idx}.{hint_ext}",
                allow_gif=True,
                max_bytes=budget.max_single_image_bytes,
            )
            w_path = f"wardrobe/item_{idx}.{clean_w_ext}"
            budget.check_single_image_bytes(w_path, len(clean_w_bytes))
            _stage_entry(w_path, clean_w_bytes)
            item_entry["image_file"] = w_path
            assets_manifest["wardrobe_images"][str(idx)] = w_path
        char_export["wardrobe"].append(item_entry)

    if includes_core:
        sanitized_cards = [
            {
                "label": str(c.get("label") or ""),
                "kind": str(c.get("kind") or "profile"),
                "content": str(c.get("content") or ""),
                "priority": int(c.get("priority", 50)),
            }
            for c in (core_cards or [])
        ]
        core_bytes = (json.dumps({"cards": sanitized_cards}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        budget.check_json_bytes("core_card.json", len(core_bytes))
        _stage_entry("core_card.json", core_bytes)

    manifest = {
        "format": CHARACTER_PACK_FORMAT,
        "schema_version": CHARACTER_PACK_SCHEMA_VERSION,
        "app_version": APP_VERSION,
        "exported_at": exported_at,
        "includes_core_card": includes_core,
        "assets": assets_manifest,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    budget.check_json_bytes("manifest.json", len(manifest_bytes))
    _stage_entry("manifest.json", manifest_bytes)

    char_bytes = (json.dumps(char_export, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    budget.check_json_bytes("character.json", len(char_bytes))
    _stage_entry("character.json", char_bytes)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, payload in zip_entries:
            zf.writestr(path, payload)

    zip_bytes = buf.getvalue()
    budget.check_archive_bytes(len(zip_bytes))
    return zip_bytes


def resolve_unique_character_name(base_name: str, existing_names: set[str], max_chars: int = 64) -> str:
    """Return `base_name` if unique, otherwise append a clean numeric suffix within `max_chars`."""
    clean = (base_name or "").strip()[:max_chars].strip()
    if not clean:
        clean = "新角色"
    if clean not in existing_names:
        return clean
    suffix_num = 2
    while True:
        tail = f" ({suffix_num})"
        head = clean[: max(1, max_chars - len(tail))].rstrip()
        candidate = f"{head}{tail}"
        if candidate not in existing_names:
            return candidate
        suffix_num += 1


def build_safe_zip_content_disposition(character_name: str, character_id: str) -> str:
    """Build an injection-safe RFC 6266 + RFC 5987 Content-Disposition header for `.zip` downloads."""
    ascii_base = _ASCII_SLUG_RE.sub("-", (character_id or "").strip()).strip("-")
    if not ascii_base:
        ascii_base = "character"
    ascii_filename = f"{ascii_base[:48]}-character-pack.zip"

    cleaned_utf8 = _UNSAFE_FILENAME_RE.sub("_", (character_name or "").strip()).strip(" ._-")
    if not cleaned_utf8:
        cleaned_utf8 = ascii_base
    utf8_filename = f"{cleaned_utf8[:48]}-character-pack.zip"
    encoded_utf8 = quote(utf8_filename, safe="")
    return f"attachment; filename=\"{ascii_filename}\"; filename*=UTF-8''{encoded_utf8}"
