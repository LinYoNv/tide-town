"""Independent user persona (protagonist) reference image storage, GC, URL helpers, and vision tag extraction."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from app.config import AppError
from app.db.crypto import atomic_write_bytes
from app.world.wardrobe_assets import etag_matches, format_http_etag, normalize_etag

logger = logging.getLogger(__name__)

USER_ASSET_MAX_BYTES: int = 10 * 1024 * 1024
USER_APPEARANCE_TAGS_MAX_CHARS: int = 1000
USER_ASSET_ID_RE = re.compile(r"^ua_[A-Za-z0-9_-]{8,48}\Z")

_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "webp": "image/webp",
}
_WS_RE = re.compile(r"\s+")
_THOUGHT_RE = re.compile(r"<(?:thought|think)\b[^>]*>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```$")
_ASCII_RE = re.compile(r"[A-Za-z]")
# Strip generic quality/framing boilerplate while preserving protagonist subject/gender tags (1boy/1girl/1other).
_USER_BOILERPLATE_TAGS = frozenset(
    {
        "best quality",
        "amazing quality",
        "very aesthetic",
        "masterpiece",
        "absurdres",
        "highres",
        "newest",
        "solo",
    }
)

__all__ = [
    "USER_ASSET_ID_RE",
    "USER_ASSET_MAX_BYTES",
    "USER_APPEARANCE_TAGS_MAX_CHARS",
    "SavedUserAsset",
    "validate_user_asset_id",
    "save_user_asset",
    "resolve_user_asset_path",
    "load_user_asset_bytes",
    "load_user_asset",
    "gc_unreferenced_user_assets",
    "gc_unreferenced_user_assets_async",
    "build_user_asset_url",
    "extract_user_appearance_tags",
    "normalize_etag",
    "format_http_etag",
    "etag_matches",
]


@dataclass(frozen=True)
class SavedUserAsset:
    """Immutable metadata for a persisted protagonist reference image."""

    asset_id: str
    mime_type: str
    ext: str
    etag: str
    size_bytes: int
    path: Path


def _detect_magic(data: bytes) -> tuple[str, str] | None:
    """Sniff strict PNG/JPEG/WebP magic bytes; rejects GIF/SVG/HTML/corrupt payloads."""
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png", "png"
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "image/jpeg", "jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "webp"
    return None


def _compute_etag(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:24]


def _ensure_private_dir(user_assets_dir: Path) -> Path:
    root = Path(user_assets_dir)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    return root


def validate_user_asset_id(asset_id: str) -> str:
    """Validate strict ``ua_<8..48>`` asset ID; rejects traversal, slashes, and newlines."""
    if (
        not isinstance(asset_id, str)
        or "\n" in asset_id
        or "\r" in asset_id
        or not USER_ASSET_ID_RE.fullmatch(asset_id)
    ):
        logger.warning("Rejected invalid user asset_id: %r", asset_id)
        raise AppError(
            "ERR_INVALID_ASSET_ID",
            "非法的主角参考图资产 ID",
            status_code=400,
            detail={"asset_id": asset_id if isinstance(asset_id, str) else None},
        )
    return asset_id


def build_user_asset_url(asset_id: Optional[str], etag: Optional[str] = None) -> Optional[str]:
    """Build versioned URL ``/api/system/user-persona/assets/{asset_id}?v={etag}`` or ``None``."""
    if not asset_id or not isinstance(asset_id, str):
        return None
    clean_id = asset_id.strip()
    if not clean_id:
        return None
    clean_etag = normalize_etag(etag)
    if clean_etag:
        return f"/api/system/user-persona/assets/{clean_id}?v={clean_etag}"
    return f"/api/system/user-persona/assets/{clean_id}"


def save_user_asset(
    user_assets_dir: Path,
    raw_bytes: bytes,
    *,
    filename: str = "reference.png",
) -> SavedUserAsset:
    """Validate PNG/JPEG/WebP magic bytes & <=10MB limit, then atomically write with 0o600 mode."""
    data = raw_bytes if isinstance(raw_bytes, bytes) else bytes(raw_bytes)
    if not data:
        logger.warning("Rejected empty user reference image: filename=%r", filename)
        raise AppError("ERR_INVALID_IMAGE", "图片文件为空", status_code=400, detail={"filename": filename})
    if len(data) > USER_ASSET_MAX_BYTES:
        logger.warning("Rejected oversized user reference image: filename=%r bytes=%d", filename, len(data))
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"图片体积超过上限（最大 {USER_ASSET_MAX_BYTES // (1024 * 1024)} MB）",
            status_code=400,
            detail={"filename": filename, "bytes": len(data), "max_bytes": USER_ASSET_MAX_BYTES},
        )
    detected = _detect_magic(data)
    if detected is None:
        logger.warning("Rejected invalid user reference image magic: filename=%r head=%s", filename, data[:12].hex())
        raise AppError(
            "ERR_INVALID_IMAGE",
            "不支持的图片格式或文件已损坏（仅支持 PNG/JPEG/WebP）",
            status_code=400,
            detail={"filename": filename},
        )

    mime_type, ext = detected
    asset_id = f"ua_{secrets.token_hex(8)}"
    etag = _compute_etag(data)
    root = _ensure_private_dir(user_assets_dir)
    target_path = root / f"{asset_id}.{ext}"
    atomic_write_bytes(target_path, data, mode=0o600)
    return SavedUserAsset(
        asset_id=asset_id,
        mime_type=mime_type,
        ext=ext,
        etag=etag,
        size_bytes=len(data),
        path=target_path,
    )


def resolve_user_asset_path(user_assets_dir: Path, asset_id: str) -> Optional[Path]:
    """Resolve ``asset_id`` safely inside ``user_assets_dir``; blocks traversal & symlinks."""
    try:
        clean_id = validate_user_asset_id(asset_id)
    except AppError:
        return None

    base_dir = Path(user_assets_dir)
    if not base_dir.exists() or base_dir.is_symlink() or not base_dir.is_dir():
        return None
    resolved_base = base_dir.resolve()

    for ext in _EXT_TO_MIME:
        raw_cand = base_dir / f"{clean_id}.{ext}"
        if raw_cand.is_symlink():
            logger.warning("Rejected symlink user asset during resolve: %s", raw_cand.name)
            continue
        if not raw_cand.exists():
            continue
        try:
            resolved_cand = raw_cand.resolve()
            resolved_cand.relative_to(resolved_base)
        except (OSError, ValueError):
            logger.warning("Rejected out-of-root user asset during resolve: %r", asset_id)
            continue
        if resolved_cand.parent == resolved_base and resolved_cand.is_file() and not resolved_cand.is_symlink():
            return resolved_cand
    return None


def load_user_asset_bytes(user_assets_dir: Path, asset_id: str) -> Optional[bytes]:
    """Read raw bytes for a valid user reference asset, or return ``None`` if absent/invalid."""
    path = resolve_user_asset_path(user_assets_dir, asset_id)
    if path is None:
        return None
    try:
        raw = path.read_bytes()
    except OSError as exc:
        logger.warning("Failed reading user asset %s: %s", asset_id, exc)
        return None
    if not raw:
        logger.warning("User asset %s is empty on disk", asset_id)
        return None
    return raw


def load_user_asset(user_assets_dir: Path, asset_id: str) -> tuple[bytes, str, str]:
    """Load user reference asset ``(raw_bytes, mime_type, bare_etag)`` or raise 404 ``AppError``."""
    path = resolve_user_asset_path(user_assets_dir, asset_id)
    if path is None:
        raise AppError("ERR_ASSET_NOT_FOUND", f"主角参考图资产不存在：{asset_id}", status_code=404)
    ext = path.suffix.lstrip(".").lower()
    mime_type = _EXT_TO_MIME.get(ext, "image/png")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        logger.error("Failed reading user asset %s: %s", asset_id, exc)
        raise AppError("ERR_IMAGE_READ_FAILED", f"读取主角参考图失败：{asset_id}", status_code=500) from exc
    if not raw:
        raise AppError("ERR_ASSET_NOT_FOUND", f"主角参考图文件为空：{asset_id}", status_code=404)
    return raw, mime_type, _compute_etag(raw)


def _parse_referenced_user_asset_id(row: Any) -> tuple[bool, Optional[str]]:
    """Parse ``ref_image_asset_id`` from a ``system_config`` row; fail-closed on malformed JSON.

    Returns ``(ok_to_gc, referenced_asset_id)``.
    """
    if row is None:
        return True, None
    raw_json = row[0]
    if raw_json is None:
        return True, None
    if isinstance(raw_json, dict):
        parsed: Any = raw_json
    elif isinstance(raw_json, str):
        text = raw_json.strip()
        if not text:
            return True, None
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError) as exc:
            logger.warning("Aborted user asset GC due to malformed user_persona JSON: %s", exc)
            return False, None
    else:
        logger.warning("Aborted user asset GC due to unexpected user_persona payload type: %s", type(raw_json).__name__)
        return False, None

    if not isinstance(parsed, dict):
        logger.warning("Aborted user asset GC because user_persona JSON root is not an object")
        return False, None

    raw_ref = parsed.get("ref_image_asset_id")
    if isinstance(raw_ref, str) and raw_ref.strip():
        return True, raw_ref.strip()
    return True, None


def _sweep_unreferenced_user_asset_files(user_assets_dir: Path, referenced_asset_id: Optional[str]) -> int:
    """Delete unreferenced ``ua_*`` image files in ``user_assets_dir``; never touches other files."""
    base_dir = Path(user_assets_dir)
    if not base_dir.exists() or base_dir.is_symlink() or not base_dir.is_dir():
        return 0
    resolved_base = base_dir.resolve()

    deleted = 0
    for child in base_dir.iterdir():
        if child.is_symlink() or not child.is_file() or child.name.startswith("."):
            continue
        try:
            resolved_child = child.resolve()
            resolved_child.relative_to(resolved_base)
        except (OSError, ValueError):
            continue
        if resolved_child.parent != resolved_base:
            continue
        if child.suffix.lstrip(".").lower() not in _EXT_TO_MIME:
            continue
        if not USER_ASSET_ID_RE.fullmatch(child.stem):
            continue
        if referenced_asset_id is not None and child.stem == referenced_asset_id:
            continue
        try:
            child.unlink(missing_ok=True)
            deleted += 1
            logger.info("GC deleted unreferenced user asset: %s", child.name)
        except OSError as exc:
            logger.warning("Failed deleting user asset %s: %s", child.name, exc)
    return deleted


def gc_unreferenced_user_assets(conn: sqlite3.Connection, user_assets_dir: Path) -> int:
    """Synchronously delete ``ua_*`` files in ``user_assets_dir`` not referenced by ``user_persona``."""
    base_dir = Path(user_assets_dir)
    if not base_dir.exists() or base_dir.is_symlink() or not base_dir.is_dir():
        return 0
    sql = "SELECT value_json FROM system_config WHERE key = 'user_persona'"
    try:
        cur = conn.execute(sql)
        row = cur.fetchone()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Aborted user asset GC due to reference query failure: %s", exc)
        return 0

    ok_to_gc, referenced_id = _parse_referenced_user_asset_id(row)
    if not ok_to_gc:
        return 0
    return _sweep_unreferenced_user_asset_files(base_dir, referenced_id)


async def gc_unreferenced_user_assets_async(db: Any, user_assets_dir: Path) -> int:
    """Async counterpart of ``gc_unreferenced_user_assets`` for ``Database`` / ``aiosqlite`` callers."""
    base_dir = Path(user_assets_dir)
    if not base_dir.exists() or base_dir.is_symlink() or not base_dir.is_dir():
        return 0
    sql = "SELECT value_json FROM system_config WHERE key = 'user_persona'"
    try:
        if callable(getattr(db, "fetchone", None)):
            row = await db.fetchone(sql)
        else:
            async with db.execute(sql) as cur:
                row = await cur.fetchone()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Aborted async user asset GC due to reference query failure: %s", exc)
        return 0

    ok_to_gc, referenced_id = _parse_referenced_user_asset_id(row)
    if not ok_to_gc:
        return 0
    return _sweep_unreferenced_user_asset_files(base_dir, referenced_id)


def _clean_user_appearance_tags(raw_value: Any) -> str:
    text = (
        ", ".join(str(x).strip() for x in raw_value if str(x).strip())
        if isinstance(raw_value, list)
        else str(raw_value or "").strip()
    )
    text = _THOUGHT_RE.sub("", text).strip()
    fence = _FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    text = text.replace("\n", ", ").replace("，", ", ").replace("、", ", ").replace("；", ", ")

    seen: set[str] = set()
    tags: list[str] = []
    for part in text.split(","):
        tok = _WS_RE.sub(" ", part).strip(" .;:-\"'`")
        if not tok or not _ASCII_RE.search(tok) or any("\u4e00" <= ch <= "\u9fff" for ch in tok):
            continue
        low = tok.lower()
        if low not in _USER_BOILERPLATE_TAGS and low not in seen:
            seen.add(low)
            tags.append(tok)

    joined = ", ".join(tags)
    if len(joined) > USER_APPEARANCE_TAGS_MAX_CHARS:
        return joined[:USER_APPEARANCE_TAGS_MAX_CHARS].rsplit(",", 1)[0].strip()
    return joined


def _validate_user_appearance_tags_payload(raw_content: str) -> str:
    from app.world.wardrobe_ai import _extract_json_object

    text = _THOUGHT_RE.sub("", str(raw_content or "")).strip()
    candidate: Any = text
    try:
        parsed = _extract_json_object(text)
        candidate = next((parsed[k] for k in ("appearance_tags", "tags", "visual_tags") if parsed.get(k)), text)
    except ValueError:
        pass
    tags = _clean_user_appearance_tags(candidate)
    if not tags:
        raise ValueError("Vision response contained no valid English appearance tags")
    return tags


async def extract_user_appearance_tags(
    image_bytes: bytes,
    *,
    mime_type: str = "image/png",
    llm_client: Any,
    model: Optional[str] = None,
    user_name: str = "",
    user_description: str = "",
    raise_on_error: bool = False,
) -> str:
    """Extract permanent English appearance tags for the protagonist from a reference image.

    Non-blocking by default (logs warnings and returns ``""`` on errors). Set
    ``raise_on_error=True`` when the caller wants structured ``AppError`` messages
    for UI feedback (e.g. populating ``extract_error`` without failing upload).
    """
    if not image_bytes:
        logger.warning("Skipped user appearance_tags extraction: empty image_bytes")
        if raise_on_error:
            raise AppError("ERR_INVALID_IMAGE", "主角参考图为空，无法提取外貌标签", status_code=400)
        return ""
    if llm_client is None:
        logger.warning("Skipped user appearance_tags extraction: llm_client is None")
        if raise_on_error:
            raise AppError(
                "ERR_VISION_UNAVAILABLE",
                "尚未配置可用于识图的视觉模型，可手动填写英文外貌特征词。",
                status_code=503,
            )
        return ""

    try:
        from app.world.wardrobe_ai import (
            VISION_MAX_EDGE_PX,
            _complete_with_vision_fallback,
            prepare_vision_data_uri,
        )

        data_uri, img_meta = prepare_vision_data_uri(image_bytes, mime_type, max_edge=VISION_MAX_EDGE_PX)
        system_prompt = (
            "Extract ONLY the protagonist's PERMANENT physical appearance traits as concise English Danbooru/NovelAI tags.\n"
            'Output ONLY JSON: {"appearance_tags": "tag1, tag2, ..."}\n'
            "INCLUDE ONLY: gender/presentation tag if visually clear (1boy, 1girl, or 1other), hair color/length/style/bangs/ahoge, "
            "eye color/shape, skin tone, signature eyewear (glasses), permanent species traits (cat ears, tail, horns, wings, elf ears), "
            "permanent marks (mole, freckles, scar), body build, overall vibe.\n"
            "STRICTLY EXCLUDE: ALL changeable clothing, dresses, tops, skirts, pants, coats, shoes, socks, hats, "
            "removable jewelry/bags, poses, expressions, lighting, backgrounds, and quality/artist tags.\n"
            "Output 8-22 clean English tags, no Chinese text."
        )
        desc_hint = (user_description or "").strip()[:800]
        user_text = f"Protagonist: {user_name or 'Protagonist'}\n"
        if desc_hint:
            user_text += f"Persona reference (disambiguate permanent traits only):\n{desc_hint}\n"
        user_text += "Extract permanent English appearance tags only (exclude all clothing) as JSON."

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ]
        manifest: dict[str, Any] = {
            "task": "user_persona_extract_appearance_tags",
            "image_meta": img_meta,
        }
        call_params: dict[str, Any] | None = None
        if isinstance(model, str) and model.strip():
            clean_model = model.strip()
            manifest["requested_model"] = clean_model
            call_params = {"model": clean_model}

        _res, tags, route = await _complete_with_vision_fallback(
            llm_client,
            system_prompt=system_prompt,
            messages=messages,
            manifest=manifest,
            character_id=None,
            params=call_params,
            validator=_validate_user_appearance_tags_payload,
        )
        logger.info("Extracted user appearance_tags via route=%s (len=%d)", route, len(tags))
        return str(tags)
    except Exception as exc:  # noqa: BLE001
        logger.warning("extract_user_appearance_tags failed (%s); returning empty string", exc)
        if raise_on_error:
            raise
        return ""
