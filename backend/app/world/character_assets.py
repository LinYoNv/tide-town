"""Independent character reference image storage, GC, ETag helpers, and vision appearance-tag extraction."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
from pathlib import Path
from typing import Any

from app.config import AppError, Settings
from app.world.wardrobe_assets import etag_matches, format_http_etag, normalize_etag

logger = logging.getLogger(__name__)

CHARACTER_ASSET_MAX_BYTES: int = 10 * 1024 * 1024
APPEARANCE_TAGS_MAX_CHARS: int = 500

_ASSET_ID_RE = re.compile(r"^ca_[A-Za-z0-9_-]{8,48}$")
_EXT_TO_MIME: dict[str, str] = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}
_WS_RE = re.compile(r"\s+")
_THOUGHT_RE = re.compile(r"<(?:thought|think)\b[^>]*>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```$")
_ASCII_RE = re.compile(r"[A-Za-z]")
_BOILERPLATE_TAGS = frozenset(
    {"best quality", "amazing quality", "very aesthetic", "masterpiece", "absurdres", "highres", "newest", "solo", "1girl", "1boy"}
)

__all__ = [
    "CHARACTER_ASSET_MAX_BYTES", "APPEARANCE_TAGS_MAX_CHARS", "character_assets_dir",
    "build_character_asset_url", "save_character_asset", "resolve_character_asset",
    "load_character_asset", "gc_unreferenced_character_assets", "extract_appearance_tags_from_image",
    "normalize_etag", "format_http_etag", "etag_matches",
]


def character_assets_dir(settings: Settings) -> Path:
    """Return the independent ``data_dir/character-assets`` directory path."""
    return Path(settings.data_dir) / "character-assets"


def _ensure_dir(settings: Settings) -> Path:
    root = character_assets_dir(settings)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    return root


def _detect_magic(data: bytes) -> tuple[str, str] | None:
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png", "png"
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "image/jpeg", "jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "webp"
    return None


def _compute_etag(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:24]


def _atomic_write_binary(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Cross-platform binary-safe atomic write (uses ``os.O_BINARY`` on Windows)."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), mode)
    try:
        try:
            view, written = memoryview(data), 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def build_character_asset_url(asset_id: str | None, etag: str | None = None) -> str | None:
    """Build versioned character asset URL ``/api/characters/assets/{asset_id}?v={etag}``."""
    if not asset_id or not isinstance(asset_id, str):
        return None
    clean_id = asset_id.strip()
    if not clean_id:
        return None
    clean_etag = normalize_etag(etag)
    return f"/api/characters/assets/{clean_id}?v={clean_etag}" if clean_etag else f"/api/characters/assets/{clean_id}"


def save_character_asset(settings: Settings, raw_bytes: bytes, filename: str = "reference.png") -> dict[str, Any]:
    """Validate PNG/JPEG/WebP magic bytes & <=10MB limit, then save atomically to ``character-assets/``."""
    data = raw_bytes if isinstance(raw_bytes, bytes) else bytes(raw_bytes)
    if not data:
        logger.warning("Rejected empty character reference image: filename=%r", filename)
        raise AppError("ERR_INVALID_IMAGE", "图片文件为空", status_code=400, detail={"filename": filename})
    if len(data) > CHARACTER_ASSET_MAX_BYTES:
        logger.warning("Rejected oversized character image: filename=%r bytes=%d", filename, len(data))
        raise AppError("ERR_INVALID_IMAGE", f"图片体积超过上限（最大 {CHARACTER_ASSET_MAX_BYTES // (1024 * 1024)} MB）", status_code=400)
    detected = _detect_magic(data)
    if detected is None:
        logger.warning("Rejected invalid character image magic: filename=%r head=%s", filename, data[:12].hex())
        raise AppError("ERR_INVALID_IMAGE", "不支持的图片格式或文件已损坏（仅支持 PNG/JPEG/WebP）", status_code=400)

    mime, ext = detected
    asset_id = f"ca_{secrets.token_hex(8)}"
    etag = _compute_etag(data)
    _atomic_write_binary(_ensure_dir(settings) / f"{asset_id}.{ext}", data, mode=0o600)
    return {"asset_id": asset_id, "etag": etag, "mime": mime, "ext": ext, "bytes": len(data), "url": build_character_asset_url(asset_id, etag)}


def _resolve_path_and_mime(settings: Settings, asset_id: str) -> tuple[Path, str] | None:
    if not asset_id or not isinstance(asset_id, str) or not _ASSET_ID_RE.fullmatch(asset_id):
        if asset_id:
            logger.warning("Rejected invalid character asset_id during resolve: %r", asset_id)
        return None
    root = character_assets_dir(settings).resolve()
    if not root.is_dir():
        return None
    for ext, mime in _EXT_TO_MIME.items():
        cand = (root / f"{asset_id}.{ext}").resolve()
        if cand.parent == root and cand.is_file() and not cand.is_symlink():
            return cand, mime
    return None


def resolve_character_asset(settings: Settings, asset_id: str) -> tuple[Path, str, str] | None:
    """Safely resolve ``asset_id`` to ``(path, mime, etag)``; blocks path traversal & symlinks."""
    found = _resolve_path_and_mime(settings, asset_id)
    if found is None:
        return None
    cand, mime = found
    try:
        return cand, mime, _compute_etag(cand.read_bytes())
    except OSError as exc:
        logger.warning("Failed reading character asset %s: %s", asset_id, exc)
        return None


def load_character_asset(settings: Settings, asset_id: str) -> tuple[bytes, str, str]:
    """Load character reference asset ``(raw_bytes, mime, bare_etag)`` or raise 404 ``AppError``."""
    found = _resolve_path_and_mime(settings, asset_id)
    if found is None:
        raise AppError("ERR_ASSET_NOT_FOUND", f"角色参考图资产不存在：{asset_id}", status_code=404)
    path, mime = found
    try:
        raw = path.read_bytes()
    except OSError as exc:
        logger.error("Failed reading character asset %s: %s", asset_id, exc)
        raise AppError("ERR_IMAGE_READ_FAILED", f"读取角色参考图失败：{asset_id}", status_code=500) from exc
    if not raw:
        raise AppError("ERR_ASSET_NOT_FOUND", f"角色参考图文件为空：{asset_id}", status_code=404)
    return raw, mime, _compute_etag(raw)


async def gc_unreferenced_character_assets(conn: Any, settings: Settings) -> list[str]:
    """Delete disk files in ``character-assets/`` not referenced by ``characters.ref_image_asset_id``."""
    root = character_assets_dir(settings).resolve()
    if not root.is_dir():
        return []
    sql = "SELECT ref_image_asset_id FROM characters WHERE ref_image_asset_id IS NOT NULL AND ref_image_asset_id != ''"
    try:
        if callable(getattr(conn, "fetchall", None)):
            rows = await conn.fetchall(sql)
        else:
            async with conn.execute(sql) as cur:
                rows = await cur.fetchall()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Aborted character asset GC due to reference query failure: %s", exc)
        return []

    referenced = {str(r[0]).strip() for r in rows if r and r[0]}
    deleted: list[str] = []
    for child in root.iterdir():
        if not child.is_file() or child.is_symlink() or child.name.startswith(".") or child.parent.resolve() != root:
            continue
        if child.suffix.lstrip(".").lower() not in _EXT_TO_MIME or not _ASSET_ID_RE.fullmatch(child.stem):
            continue
        if child.stem in referenced:
            continue
        try:
            child.unlink(missing_ok=True)
            deleted.append(child.stem)
            logger.info("GC deleted unreferenced character asset: %s", child.name)
        except OSError as exc:
            logger.warning("Failed deleting character asset %s: %s", child.name, exc)
    return deleted


def _clean_appearance_tags(raw_value: Any) -> str:
    text = ", ".join(str(x).strip() for x in raw_value if str(x).strip()) if isinstance(raw_value, list) else str(raw_value or "").strip()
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
        if low not in _BOILERPLATE_TAGS and low not in seen:
            seen.add(low)
            tags.append(tok)
    joined = ", ".join(tags)
    return joined[:APPEARANCE_TAGS_MAX_CHARS].rsplit(",", 1)[0].strip() if len(joined) > APPEARANCE_TAGS_MAX_CHARS else joined


def _validate_appearance_tags_payload(raw_content: str) -> str:
    from app.world.wardrobe_ai import _extract_json_object

    text = _THOUGHT_RE.sub("", str(raw_content or "")).strip()
    candidate: Any = text
    try:
        parsed = _extract_json_object(text)
        candidate = next((parsed[k] for k in ("appearance_tags", "tags", "visual_tags") if parsed.get(k)), text)
    except ValueError:
        pass
    tags = _clean_appearance_tags(candidate)
    if not tags:
        raise ValueError("Vision response contained no valid English appearance tags")
    return tags


async def extract_appearance_tags_from_image(
    image_bytes: bytes, mime: str | None = None, *, character_name: str = "",
    persona_text: str = "", llm_client: Any = None, conn: Any = None, character_id: str | None = None,
) -> str:
    """Extract permanent English appearance tags (NO clothing) via ``_complete_with_vision_fallback``."""
    _ = conn
    if not image_bytes or llm_client is None:
        logger.warning("Skipped appearance_tags extraction for %r: missing bytes or llm_client", character_name)
        return ""
    try:
        from app.world.schedule_service import _extract_persona_profile
        from app.world.wardrobe_ai import VISION_MAX_EDGE_PX, _complete_with_vision_fallback, prepare_vision_data_uri

        data_uri, img_meta = prepare_vision_data_uri(image_bytes, mime, max_edge=VISION_MAX_EDGE_PX)
        system_prompt = (
            "Extract ONLY the character's PERMANENT physical appearance traits as concise English Danbooru/NovelAI tags.\n"
            'Output ONLY JSON: {"appearance_tags": "tag1, tag2, ..."}\n'
            "INCLUDE ONLY: hair color/length/style/bangs/ahoge, eye color/shape, skin tone, permanent species traits "
            "(cat ears, tail, horns, wings, elf ears), permanent marks (mole, freckles, scar), body build, overall vibe.\n"
            "STRICTLY EXCLUDE: ALL changeable clothing, dresses, tops, skirts, pants, coats, shoes, socks, hats, "
            "removable accessories/jewelry, poses, expressions, lighting, backgrounds, and quality/artist tags.\n"
            "Output 8-22 clean English tags, no Chinese text."
        )
        profile_hint = _extract_persona_profile(persona_text or "", max_chars=800) if persona_text else ""
        user_text = f"Character: {character_name or 'Character'}\n"
        if profile_hint:
            user_text += f"Persona reference (disambiguate permanent traits only):\n{profile_hint}\n"
        user_text += "Extract permanent English appearance tags only (exclude all clothing) as JSON."
        messages = [{"role": "user", "content": [{"type": "text", "text": user_text}, {"type": "image_url", "image_url": {"url": data_uri}}]}]
        manifest = {"task": "character_extract_appearance_tags", "character_id": character_id, "image_meta": img_meta}
        _res, tags, route = await _complete_with_vision_fallback(
            llm_client, system_prompt=system_prompt, messages=messages, manifest=manifest,
            character_id=character_id, validator=_validate_appearance_tags_payload,
        )
        logger.info("Extracted appearance_tags for char=%r via route=%s (len=%d)", character_name or character_id, route, len(tags))
        return str(tags)
    except Exception as exc:  # noqa: BLE001
        logger.warning("extract_appearance_tags_from_image failed for %r (%s); returning empty string", character_name or character_id, exc)
        return ""
