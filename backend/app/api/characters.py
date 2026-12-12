"""Characters CRUD API — verbatim persona_text, live room state, no per-character model overrides."""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Body, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.auth.deps import get_container, require_auth
from app.auth.service import AuthSessionInfo
from app.config import AppError
from app.db.database import Database, utc_now_iso
from app.image_gen.service import ImageGenService
from app.image_gen.types import IMAGE_GEN_BACKENDS, normalize_prompt
from app.world.map_service import get_active_world_id
from app.world.schedule_service import load_active_world_meta
from app.world.character_assets import (
    APPEARANCE_TAGS_MAX_CHARS,
    CHARACTER_ASSET_MAX_BYTES,
    build_character_asset_url,
    etag_matches,
    extract_appearance_tags_from_image,
    format_http_etag,
    gc_unreferenced_character_assets as _gc_unreferenced_character_assets,
    load_character_asset,
    normalize_etag,
    save_character_asset,
)
from app.world.state_service import format_mood_whisper
from app.world.wardrobe_store import (
    WARDROBE_CATEGORIES,
    WARDROBE_ITEM_DESC_MAX_CHARS,
    WARDROBE_ITEM_NAME_MAX_CHARS,
    WARDROBE_SEASONS,
    WARDROBE_VISUAL_TAGS_MAX_CHARS,
    list_wardrobe_items,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["characters"])

_SAFE_CHAR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_GEN_ASSET_ID_RE = re.compile(r"^gen_[A-Za-z0-9_-]{8,48}$")
_THOUGHT_BLOCK_RE = re.compile(r"<(?:thought|think)\b[^>]*>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```$")
_PROMPT_LABEL_RE = re.compile(r"^(?:(?:positive\s+)?(?:image\s+)?prompt|tags?|output|提示词)\s*[:：]\s*", re.IGNORECASE)
_NAI_BOILERPLATE_TAGS = frozenset(
    {"best quality", "amazing quality", "very aesthetic", "masterpiece", "absurdres", "highres", "newest", "year 2024", "year 2025", "year 2026"}
)
_NAI_ARTIST_TAG_RE = re.compile(r"^(?:artist\s*:.*|by\s+[a-z0-9_ .-]+)$", re.IGNORECASE)
_GEN_EXT_TO_MIME: dict[str, str] = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}
_BACKEND_UNCONFIGURED_MSG: dict[str, str] = {
    "gpt_image": "GPT Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
    "nai_native": "官方 / 中转 NAI 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
    "sta1n": "sta1n 渠道尚未配置 Token，请先在「模型与设置 → 生图引擎」配置后再试",
}

# Explicitly forbidden single-character model override fields (all characters share chat_main).
_FORBIDDEN_MODEL_OVERRIDE_KEYS = frozenset(
    {
        "model_id",
        "provider_id",
        "chat_model",
        "llm_model",
        "model_override",
        "model",
        "provider",
    }
)


class CharacterCreateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    name: str
    aliases: list[str] = Field(default_factory=list)
    avatar_url: str | None = None
    appearance_tags: str = ""
    short_bio: str = ""
    persona_text: str
    default_routine: dict[str, Any] = Field(default_factory=dict)
    tts_provider: str = "fish_audio"
    tts_voice_id: str | None = None
    tts_config: dict[str, Any] = Field(default_factory=dict)
    tts_config_json: dict[str, Any] | str | None = None
    sort_order: int = 0
    enabled: bool = True
    room_id: str | None = None
    activity_text: str = ""


class CharacterUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str | None = None
    aliases: list[str] | None = None
    avatar_url: str | None = None
    appearance_tags: str | None = None
    short_bio: str | None = None
    persona_text: str | None = None
    default_routine: dict[str, Any] | None = None
    tts_provider: str | None = None
    tts_voice_id: str | None = None
    tts_config: dict[str, Any] | None = None
    tts_config_json: dict[str, Any] | str | None = None
    sort_order: int | None = None
    enabled: bool | None = None
    room_id: str | None = None
    activity_text: str | None = None


class CharacterImportRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    format: str | None = None
    schema_version: int | None = None
    character: dict[str, Any]
    wardrobe: list[dict[str, Any]] = Field(default_factory=list)
    id: str | None = None
    room_id: str | None = None
    enabled: bool = True


_TTS_SECRET_KEY_PARTS: tuple[str, ...] = ("api_key", "secret", "token", "password", "authorization")
_MAX_IMPORT_WARDROBE_ITEMS: int = 200


def _is_secret_key(key: str) -> bool:
    low = key.strip().lower()
    return any(part in low for part in _TTS_SECRET_KEY_PARTS)


def _validate_and_normalize_tts_config(raw: Any) -> dict[str, Any]:
    """Validate per-character tts_config (speed 0.5..2.0, volume -20..20 dB) and block secret fields."""
    if raw is None:
        return {}
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return {}
        try:
            parsed = json.loads(cleaned)
        except ValueError as exc:
            raise AppError("ERR_INVALID_TTS_CONFIG", "tts_config_json 必须为合法 JSON 对象", status_code=400) from exc
    elif isinstance(raw, dict):
        parsed = raw
    else:
        raise AppError("ERR_INVALID_TTS_CONFIG", "tts_config 必须为 JSON 对象", status_code=400)

    if not isinstance(parsed, dict):
        raise AppError("ERR_INVALID_TTS_CONFIG", "tts_config 必须为 JSON 对象", status_code=400)

    normalized: dict[str, Any] = {}
    for key, val in parsed.items():
        if not isinstance(key, str) or not key.strip():
            raise AppError("ERR_INVALID_TTS_CONFIG", "tts_config 键必须为非空字符串", status_code=400)
        if _is_secret_key(key):
            raise AppError(
                "ERR_INVALID_TTS_CONFIG",
                f"角色 TTS 配置不允许保存密钥字段：{key}",
                status_code=400,
            )
        if key == "speed":
            if val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise AppError("ERR_INVALID_TTS_CONFIG", "角色语速（speed）必须为 0.5~2.0 之间的数值", status_code=400)
            speed_f = float(val)
            if not (0.5 <= speed_f <= 2.0):
                raise AppError("ERR_INVALID_TTS_CONFIG", "角色语速（speed）必须在 0.5~2.0 之间", status_code=400)
            normalized["speed"] = round(speed_f, 3)
        elif key == "volume":
            if val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise AppError("ERR_INVALID_TTS_CONFIG", "角色音量（volume）必须为 -20.0~20.0 之间的数值", status_code=400)
            vol_f = float(val)
            if not (-20.0 <= vol_f <= 20.0):
                raise AppError("ERR_INVALID_TTS_CONFIG", "角色音量（volume）必须在 -20.0~20.0 dB 之间", status_code=400)
            normalized["volume"] = round(vol_f, 3)
        elif key in ("model_id", "format"):
            if val is None:
                continue
            if not isinstance(val, str) or len(val.strip()) > 100:
                raise AppError("ERR_INVALID_TTS_CONFIG", f"tts_config.{key} 必须为不超过 100 字符的字符串", status_code=400)
            if val.strip():
                normalized[key] = val.strip()
        else:
            normalized[key] = val
    return normalized


def _sanitize_tts_config_for_export(raw_json: Any) -> dict[str, Any]:
    if isinstance(raw_json, dict):
        parsed = raw_json
    elif isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
        except ValueError:
            return {}
    else:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): v for k, v in parsed.items() if isinstance(k, str) and not _is_secret_key(k)}


def _validate_import_wardrobe_items(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "wardrobe 必须为列表", status_code=400)
    if len(raw_items) > _MAX_IMPORT_WARDROBE_ITEMS:
        raise AppError(
            "ERR_INVALID_CHARACTER_IMPORT",
            f"导入衣橱最多支持 {_MAX_IMPORT_WARDROBE_ITEMS} 件服饰",
            status_code=400,
        )
    prepared: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"wardrobe[{idx}] 必须为对象", status_code=400)
        raw_name = entry.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip() or len(raw_name.strip()) > WARDROBE_ITEM_NAME_MAX_CHARS:
            raise AppError(
                "ERR_INVALID_CHARACTER_IMPORT",
                f"wardrobe[{idx}].name 必须为 1~{WARDROBE_ITEM_NAME_MAX_CHARS} 字的非空字符串",
                status_code=400,
            )
        raw_desc = entry.get("description")
        if not isinstance(raw_desc, str) or not raw_desc.strip() or len(raw_desc) > WARDROBE_ITEM_DESC_MAX_CHARS:
            raise AppError(
                "ERR_INVALID_CHARACTER_IMPORT",
                f"wardrobe[{idx}].description 必须为 1~{WARDROBE_ITEM_DESC_MAX_CHARS} 字的非空字符串",
                status_code=400,
            )
        category = entry.get("category", "outdoor")
        if not isinstance(category, str) or category not in WARDROBE_CATEGORIES:
            raise AppError(
                "ERR_INVALID_CHARACTER_IMPORT",
                f"wardrobe[{idx}].category 非法：{category!r}",
                status_code=400,
                detail={"allowed": list(WARDROBE_CATEGORIES)},
            )
        visual_tags = entry.get("visual_tags", "")
        if visual_tags is None:
            visual_tags = ""
        if not isinstance(visual_tags, str) or len(visual_tags) > WARDROBE_VISUAL_TAGS_MAX_CHARS:
            raise AppError(
                "ERR_INVALID_CHARACTER_IMPORT",
                f"wardrobe[{idx}].visual_tags 必须为不超过 {WARDROBE_VISUAL_TAGS_MAX_CHARS} 字的字符串",
                status_code=400,
            )
        raw_seasons = entry.get("seasons", [])
        if raw_seasons is None:
            raw_seasons = []
        if not isinstance(raw_seasons, list):
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"wardrobe[{idx}].seasons 必须为数组", status_code=400)
        seasons: list[str] = []
        for s in raw_seasons:
            if not isinstance(s, str) or s not in WARDROBE_SEASONS:
                raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"wardrobe[{idx}].seasons 包含非法值：{s!r}", status_code=400)
            if s not in seasons:
                seasons.append(s)
        raw_weather = entry.get("weather_tags", [])
        if raw_weather is None:
            raw_weather = []
        if not isinstance(raw_weather, list):
            raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"wardrobe[{idx}].weather_tags 必须为数组", status_code=400)
        weather_tags: list[str] = []
        for w in raw_weather:
            if not isinstance(w, str):
                raise AppError("ERR_INVALID_CHARACTER_IMPORT", f"wardrobe[{idx}].weather_tags 元素必须为字符串", status_code=400)
            tok = w.strip()
            if tok and tok not in weather_tags and len(tok) <= 32:
                weather_tags.append(tok)
            if len(weather_tags) >= 16:
                break

        prepared.append(
            {
                "name": raw_name.strip(),
                "category": category,
                "description": raw_desc,  # preserve verbatim
                "visual_tags": visual_tags,
                "seasons": seasons,
                "weather_tags": weather_tags,
                "is_favorite": bool(entry.get("is_favorite", False)),
            }
        )
    return prepared


class CharacterRefGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    backend_override: str | None = None
    extra_prompt: str = ""
    set_as_avatar: bool = False
    extract_tags: bool = False
    overwrite_tags: bool = False


def _parse_bool_flag(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "y", "on", "是"):
            return True
        if low in ("false", "0", "no", "n", "off", "否", ""):
            return False
    return default


def _validate_appearance_tags(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise AppError("ERR_INVALID_CHARACTER", "外貌视觉标签（appearance_tags）必须为字符串", status_code=400)
    if len(value) > APPEARANCE_TAGS_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_CHARACTER",
            f"外貌视觉标签（appearance_tags）不能超过 {APPEARANCE_TAGS_MAX_CHARS} 个字符",
            status_code=400,
            detail={"max_length": APPEARANCE_TAGS_MAX_CHARS, "actual_length": len(value)},
        )
    return value


def _avatar_points_to_asset(avatar_url: str | None, asset_id: str | None) -> bool:
    if not isinstance(avatar_url, str) or not isinstance(asset_id, str):
        return False
    clean_url = avatar_url.strip()
    clean_id = asset_id.strip()
    if not clean_url or not clean_id:
        return False
    prefix = f"/api/characters/assets/{clean_id}"
    return clean_url == prefix or clean_url.startswith(f"{prefix}?")


_AVATAR_ASSET_URL_RE = re.compile(r"^/api/characters/assets/([A-Za-z0-9_-]+)(?:\?[^#]*)?(?:#.*)?$")


async def gc_unreferenced_character_assets(conn: Any, settings: Any) -> list[str]:
    """Protect assets referenced by either a reference image or a character avatar."""
    rows = await conn.fetchall("SELECT ref_image_asset_id, avatar_url FROM characters")
    referenced_ids = {str(row[0]).strip() for row in rows if row[0]}
    for row in rows:
        match = _AVATAR_ASSET_URL_RE.fullmatch(str(row[1] or "").strip())
        if match:
            referenced_ids.add(match.group(1))

    class _GCReferenceView:
        async def fetchall(self, _query: str) -> list[tuple[str]]:
            return [(asset_id,) for asset_id in referenced_ids]

    return await _gc_unreferenced_character_assets(_GCReferenceView(), settings)


def _get_image_gen_service(request: Request) -> Any:
    state_svc = getattr(request.app.state, "image_gen_service", None)
    if state_svc is not None:
        return state_svc
    container = get_container(request)
    svc = getattr(container, "image_gen_service", None)
    if svc is not None:
        return svc
    svc = ImageGenService(db=container.db, settings=container.settings, secrets=container.secrets)
    container.image_gen_service = svc
    return svc


def _validate_backend_override(backend_override: str | None) -> str | None:
    if backend_override is None:
        return None
    if not isinstance(backend_override, str):
        raise AppError("ERR_IMAGE_GEN_UNSUPPORTED_BACKEND", "生图渠道参数必须为字符串", status_code=400)
    cleaned = backend_override.strip()
    if not cleaned:
        return None
    if cleaned not in IMAGE_GEN_BACKENDS:
        raise AppError(
            "ERR_IMAGE_GEN_UNSUPPORTED_BACKEND",
            f"不支持的生图渠道：{cleaned}（可选：nai_native / sta1n / gpt_image）",
            status_code=400,
            detail={"allowed": list(IMAGE_GEN_BACKENDS)},
        )
    return cleaned


async def _resolve_and_check_backend(image_gen_service: Any, backend_override: str | None) -> str:
    """Resolve effective backend and fail fast with HTTP 400 when a real ImageGenService lacks keys."""
    if image_gen_service is None:
        raise AppError("ERR_IMAGE_GEN_NOT_CONFIGURED", "生图引擎服务未初始化，请先检查后端配置", status_code=400)

    raw_cfg: dict[str, Any] | None = None
    get_raw_fn = getattr(image_gen_service, "get_raw_config", None)
    if callable(get_raw_fn):
        res = get_raw_fn()
        raw_cfg = await res if inspect.isawaitable(res) else res

    effective = backend_override or (str(raw_cfg.get("active_backend") or "sta1n") if isinstance(raw_cfg, dict) else "sta1n")
    if isinstance(raw_cfg, dict) and getattr(image_gen_service, "_provider_factory", None) is None:
        if effective == "gpt_image" and not (raw_cfg.get("gpt_image") or {}).get("api_key_enc"):
            raise AppError("ERR_IMAGE_GEN_NOT_CONFIGURED", _BACKEND_UNCONFIGURED_MSG["gpt_image"], status_code=400, detail={"backend": effective})
        if effective == "nai_native" and not (raw_cfg.get("nai_native") or {}).get("api_key_enc"):
            raise AppError("ERR_IMAGE_GEN_NOT_CONFIGURED", _BACKEND_UNCONFIGURED_MSG["nai_native"], status_code=400, detail={"backend": effective})
        if effective == "sta1n":
            sta1n_cfg = raw_cfg.get("sta1n") or {}
            if not sta1n_cfg.get("token_enc"):
                raise AppError("ERR_IMAGE_GEN_NOT_CONFIGURED", _BACKEND_UNCONFIGURED_MSG["sta1n"], status_code=400, detail={"backend": effective})
            if not str(sta1n_cfg.get("base_url") or "").strip():
                raise AppError("ERR_IMAGE_GEN_NOT_CONFIGURED", "请先在生图设置中填写中转接口地址 (Base URL)", status_code=400, detail={"backend": effective})
    return effective


async def _read_generated_image_bytes(image_gen_service: Any, settings: Any, asset_id: str) -> tuple[bytes, str]:
    """Read raw image bytes + mime from a generated_images record via ImageGenService or disk fallback."""
    clean_id = (asset_id or "").strip()
    if not clean_id:
        raise AppError("ERR_INVALID_INPUT", "generated_image_id 不能为空", status_code=400)

    read_fn = getattr(image_gen_service, "read_asset_bytes", None)
    if callable(read_fn):
        result = read_fn(clean_id)
        resolved = await result if inspect.isawaitable(result) else result
        if isinstance(resolved, tuple) and len(resolved) >= 2 and resolved[0]:
            return bytes(resolved[0]), str(resolved[1] or "image/png")

    load_fn = getattr(image_gen_service, "load_asset", None)
    if callable(load_fn):
        try:
            loaded = load_fn(clean_id)
            loaded = await loaded if inspect.isawaitable(loaded) else loaded
            if isinstance(loaded, tuple) and len(loaded) >= 2 and loaded[0]:
                return bytes(loaded[0]), str(loaded[1] or "image/png")
        except AppError as exc:
            if exc.status_code != 404:
                raise

    if _SAFE_GEN_ASSET_ID_RE.fullmatch(clean_id):
        gen_root = (Path(settings.data_dir) / "generated-images").resolve()
        if gen_root.is_dir():
            for ext, mime in _GEN_EXT_TO_MIME.items():
                cand = (gen_root / f"{clean_id}.{ext}").resolve()
                if cand.parent == gen_root and cand.is_file() and not cand.is_symlink():
                    raw = cand.read_bytes()
                    if raw:
                        return raw, mime

    raise AppError(
        "ERR_IMAGE_ASSET_NOT_FOUND",
        f"生图记录不存在或图片文件已被清理：{clean_id}",
        status_code=404,
        detail={"generated_image_id": clean_id},
    )


def _extract_gen_result(
    gen_res: Any,
    *,
    fallback_prompt: str,
    fallback_backend: str,
) -> tuple[str, str, str, bytes | None, str | None]:
    """Normalize dict / GeneratedImageResponse / ImageGenResult from ImageGenService.generate_image."""
    asset_id = ""
    backend_used = fallback_backend
    prompt_used = fallback_prompt
    inline_bytes: bytes | None = None
    inline_mime: str | None = None

    if isinstance(gen_res, dict):
        asset_id = str(gen_res.get("asset_id") or "").strip()
        backend_used = str(gen_res.get("backend") or gen_res.get("backend_type") or fallback_backend)
        prompt_used = str(gen_res.get("final_prompt") or fallback_prompt)
        images = gen_res.get("images")
        if isinstance(images, list) and images:
            first = images[0]
            if isinstance(first, dict):
                if not asset_id:
                    asset_id = str(first.get("asset_id") or first.get("id") or "").strip()
                if isinstance(first.get("data"), (bytes, bytearray)):
                    inline_bytes = bytes(first["data"])
                    inline_mime = str(first.get("mime_type") or first.get("mime") or "image/png")
            elif hasattr(first, "data"):
                inline_bytes = bytes(getattr(first, "data"))
                inline_mime = str(getattr(first, "mime", "image/png"))
    else:
        asset_id = str(getattr(gen_res, "asset_id", "") or "").strip()
        backend_used = str(getattr(gen_res, "backend", "") or fallback_backend)
        prompt_used = str(getattr(gen_res, "final_prompt", "") or fallback_prompt)
        images = getattr(gen_res, "images", None)
        if isinstance(images, list) and images:
            first = images[0]
            if isinstance(first, dict):
                if not asset_id:
                    asset_id = str(first.get("asset_id") or first.get("id") or "").strip()
            elif hasattr(first, "data"):
                inline_bytes = bytes(getattr(first, "data"))
                inline_mime = str(getattr(first, "mime", "image/png"))

    return asset_id, backend_used, prompt_used, inline_bytes, inline_mime


def _sanitize_ref_prompt(raw_text: str, *, backend_type: str) -> str:
    text = _THOUGHT_BLOCK_RE.sub("", str(raw_text or "")).strip()
    if not text:
        return ""
    fence = _CODE_FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    text = _PROMPT_LABEL_RE.sub("", text).strip().strip("\"'`")
    if backend_type in ("sta1n", "nai_native"):
        lines = [re.sub(r"^\s*[-*•]\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]
        joined = ", ".join(lines).replace("，", ", ").replace("、", ", ").replace("；", ", ")
        norm = normalize_prompt(joined)
        if not norm:
            return ""
        tags = [t.strip() for t in norm.split(",") if t.strip()]
        filtered = [t for t in tags if t.lower() not in _NAI_BOILERPLATE_TAGS and not _NAI_ARTIST_TAG_RE.match(t)]
        return normalize_prompt(", ".join(filtered or tags))
    return re.sub(r"\s+", " ", text).strip()


async def _compose_character_ref_prompt(
    char_row: Any,
    *,
    llm_client: Any,
    backend_type: str,
    extra_prompt: str = "",
) -> str:
    """Compose a clean full-body character reference sheet prompt via ``chat_main`` with rule fallback."""
    char_id = str(char_row["id"])
    char_name = str(char_row["name"] or char_id)
    row_keys = char_row.keys() if hasattr(char_row, "keys") else ()
    appearance_tags = str(char_row["appearance_tags"] or "").strip() if "appearance_tags" in row_keys else ""
    short_bio = str(char_row["short_bio"] or "").strip()
    persona_text = str(char_row["persona_text"] or "")
    extra = extra_prompt.strip()

    if llm_client is not None:
        try:
            from app.world.schedule_service import _extract_persona_profile

            profile = _extract_persona_profile(persona_text, max_chars=2200) or short_bio
            if backend_type in ("sta1n", "nai_native"):
                sys_prompt = (
                    "You write concise English Danbooru/NovelAI tag prompts for clean character reference sheets.\n"
                    "Rules:\n"
                    "1. Output ONLY a single comma-separated English tag line (20-45 tags), NO Chinese, NO markdown, NO explanations.\n"
                    "2. Must include: 1girl, solo, standing, full body portrait, character reference sheet, "
                    "clean neutral background, soft even lighting, looking at viewer.\n"
                    "3. Stay strictly faithful to permanent physical appearance (hair, eyes, species traits, build) "
                    "and a simple signature everyday outfit fitting the persona.\n"
                    "4. Do NOT include quality tags (best quality, masterpiece) or artist tags."
                )
            else:
                sys_prompt = (
                    "You write concise English image generation prompts for clean full-body character reference portraits.\n"
                    "Rules:\n"
                    "1. Output ONLY one clear English visual description paragraph (60-130 words), NO markdown, NO Chinese.\n"
                    "2. Depict a single full-body standing character portrait against a clean neutral studio background "
                    "with soft even lighting, clear face and hair details, natural expression, looking at the viewer.\n"
                    "3. Stay strictly faithful to the character's permanent physical features and simple signature style."
                )
            user_parts = [f"角色名：{char_name}"]
            if appearance_tags:
                user_parts.append(f"永久外貌英文标签（必须严格遵守）：{appearance_tags}")
            if profile:
                user_parts.append(f"角色设定：\n{profile}")
            if extra:
                user_parts.append(f"用户补充要求：{extra}")
            user_parts.append("请直接输出最终英文立绘/定妆参考图提示词。")

            res = await llm_client.complete(
                purpose="chat_main",
                system_prompt=sys_prompt,
                messages=[{"role": "user", "content": "\n\n".join(user_parts)}],
                manifest={"task": "character_ref_prompt", "character_id": char_id, "backend_type": backend_type},
                character_id=char_id,
            )
            cleaned = _sanitize_ref_prompt(str(getattr(res, "content", "") or ""), backend_type=backend_type)
            if cleaned:
                if extra and extra.lower() not in cleaned.lower():
                    cleaned = f"{cleaned}, {extra}"
                return cleaned
            logger.warning("chat_main returned empty character_ref prompt for %s; using deterministic fallback", char_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("chat_main failed composing character_ref prompt for %s (%s); using deterministic fallback", char_id, exc)

    parts = [
        "1girl, solo, standing, clean neutral background, full body portrait, character reference sheet, soft even studio lighting, looking at viewer",
    ]
    if appearance_tags:
        parts.append(appearance_tags)
    if extra:
        parts.append(extra)
    return normalize_prompt(", ".join(parts)) if backend_type in ("sta1n", "nai_native") else ", ".join(parts)


def _reject_forbidden_fields(model_extra: dict[str, Any] | None) -> None:
    if not model_extra:
        return
    forbidden = sorted(_FORBIDDEN_MODEL_OVERRIDE_KEYS.intersection(model_extra.keys()))
    if forbidden:
        raise AppError(
            "ERR_NO_PER_CHAR_MODEL_OVERRIDE",
            "所有角色主对话统一使用唯一 chat_main 模型，不支持单角色模型覆盖",
            status_code=400,
            detail={"forbidden_fields": forbidden},
        )
    unknown = sorted(model_extra.keys())
    if unknown:
        raise AppError(
            "ERR_INVALID_CHARACTER_FIELDS",
            f"包含不支持的角色字段：{', '.join(unknown)}",
            status_code=400,
            detail={"unknown_fields": unknown},
        )


def _build_wardrobe_asset_url(asset_id: str | None, etag: str | None = None) -> str | None:
    if not isinstance(asset_id, str) or not asset_id.strip():
        return None
    clean_id = asset_id.strip()
    clean_etag = etag.strip().strip('"') if isinstance(etag, str) and etag.strip() else ""
    if clean_etag:
        return f"/api/wardrobe/assets/{clean_id}?v={clean_etag}"
    return f"/api/wardrobe/assets/{clean_id}"


def _parse_current_outfit_json(raw: Any) -> dict[str, Any] | None:
    """O(1) parse of character_states.current_outfit_json; returns None when empty."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        obj = raw
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned or cleaned == "{}":
            return None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("Malformed JSON in character_states.current_outfit_json")
            return None
        if not isinstance(parsed, dict):
            return None
        obj = parsed
    else:
        return None

    name = str(obj.get("name") or obj.get("outfit_name") or "")
    description = str(obj.get("description") or obj.get("outfit_description") or "")
    wardrobe_item_id = obj.get("wardrobe_item_id")
    if not isinstance(wardrobe_item_id, str) or not wardrobe_item_id.strip():
        wardrobe_item_id = None
    image_asset_id = obj.get("image_asset_id")
    if not isinstance(image_asset_id, str) or not image_asset_id.strip():
        image_asset_id = None
    image_etag = obj.get("image_etag")
    if not isinstance(image_etag, str) or not image_etag.strip():
        image_etag = None
    image_url = obj.get("image_url")
    if not isinstance(image_url, str) or not image_url.strip():
        image_url = _build_wardrobe_asset_url(image_asset_id, image_etag)

    if not any((name, description, wardrobe_item_id, image_asset_id, image_url)):
        return None

    return {
        "local_date": str(obj.get("local_date") or ""),
        "wardrobe_item_id": wardrobe_item_id,
        "name": name,
        "category": str(obj.get("category") or "outdoor"),
        "description": description,
        "visual_tags": str(obj.get("visual_tags") or ""),
        "accessories_text": str(obj.get("accessories_text") or ""),
        "state_note": str(obj.get("state_note") or ""),
        "image_asset_id": image_asset_id,
        "image_etag": image_etag,
        "image_url": image_url,
        "source": str(obj.get("source") or "daily_gen"),
        "locked_by_user": bool(obj.get("locked_by_user", False)),
        "updated_at": str(obj.get("updated_at") or ""),
    }


def _fallback_outfit_from_daily_map(
    char_id: str,
    daily_outfit_map: dict[str, Any] | None,
    local_date: str | None,
) -> dict[str, Any] | None:
    if not daily_outfit_map or not local_date:
        return None
    raw_desc = daily_outfit_map.get(f"{char_id}:{local_date}")
    if not isinstance(raw_desc, str) or not raw_desc.strip():
        return None
    return {
        "local_date": local_date,
        "wardrobe_item_id": None,
        "name": "",
        "category": "outdoor",
        "description": raw_desc,
        "visual_tags": "",
        "accessories_text": "",
        "state_note": "",
        "image_asset_id": None,
        "image_etag": None,
        "image_url": None,
        "source": "daily_gen",
        "locked_by_user": False,
        "updated_at": "",
    }


async def _load_daily_outfit_fallback(db: Database) -> tuple[dict[str, Any], str]:
    tz_name = str(await db.get_config("system_timezone", "Asia/Shanghai") or "Asia/Shanghai")
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        tz = ZoneInfo("Asia/Shanghai")
    local_date = datetime.now(timezone.utc).astimezone(tz).strftime("%Y-%m-%d")
    raw_map = await db.get_config("daily_outfit_by_char_date", {})
    return (raw_map if isinstance(raw_map, dict) else {}), local_date


def _row_to_character(
    row: Any,
    user_room_id: str | None,
    *,
    daily_outfit_map: dict[str, Any] | None = None,
    local_date: str | None = None,
    transit_service: Any = None,
) -> dict[str, Any]:
    char_id = str(row["id"])
    room_id = row["room_id"]
    same_room = bool(user_room_id and room_id and room_id == user_room_id)
    row_keys = row.keys() if hasattr(row, "keys") else ()
    raw_outfit = row["current_outfit_json"] if "current_outfit_json" in row_keys else None
    current_outfit = _parse_current_outfit_json(raw_outfit)
    if current_outfit is None:
        current_outfit = _fallback_outfit_from_daily_map(char_id, daily_outfit_map, local_date)

    raw_ref_aid = row["ref_image_asset_id"] if "ref_image_asset_id" in row_keys else None
    ref_image_asset_id = raw_ref_aid.strip() if isinstance(raw_ref_aid, str) and raw_ref_aid.strip() else None
    raw_ref_etag = row["ref_image_etag"] if "ref_image_etag" in row_keys else None
    ref_image_etag = normalize_etag(raw_ref_etag) or None if ref_image_asset_id else None
    ref_image_url = build_character_asset_url(ref_image_asset_id, ref_image_etag)
    appearance_tags = str(row["appearance_tags"] or "") if "appearance_tags" in row_keys else ""

    return {
        "id": row["id"],
        "name": row["name"],
        "aliases": json.loads(row["aliases_json"] or "[]"),
        "avatar_url": row["avatar_url"],
        "ref_image_asset_id": ref_image_asset_id,
        "ref_image_etag": ref_image_etag,
        "ref_image_url": ref_image_url,
        "appearance_tags": appearance_tags,
        "short_bio": row["short_bio"] or "",
        "persona_text": row["persona_text"],
        "default_routine": json.loads(row["default_routine_json"] or "{}"),
        "tts_provider": row["tts_provider"],
        "tts_voice_id": row["tts_voice_id"],
        "tts_config": json.loads(row["tts_config_json"] or "{}"),
        "sort_order": int(row["sort_order"]),
        "enabled": bool(row["enabled"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "room_id": room_id,
        "room_name": row["room_name"],
        "place_id": row["place_id"],
        "place_name": row["place_name"],
        "activity_text": row["activity_text"] or "",
        "activity_basis": row["activity_basis"] or "planned",
        "sleep_state": row["sleep_state"] or "awake",
        "mood_whisper": format_mood_whisper(row),
        "input_epoch": int(row["input_epoch"]) if row["input_epoch"] is not None else 0,
        "current_outfit": current_outfit,
        "same_room_as_user": same_room,
        "transit": transit_service.get_transit(char_id) if transit_service is not None else None,
    }


_CHARACTER_WITH_STATE_SELECT = """
        SELECT c.*,
               cs.room_id,
               cs.activity_text,
               cs.activity_basis,
               cs.sleep_state,
               cs.input_epoch,
               cs.current_outfit_json,
               cs.mood_joy,
               cs.mood_anger,
               cs.mood_sorrow,
               cs.mood_fear,
               cs.conditions_json,
               r.name AS room_name,
               r.place_id AS place_id,
               tp.name AS place_name
        FROM characters c
        LEFT JOIN character_states cs ON cs.character_id = c.id
        LEFT JOIN rooms r ON r.id = cs.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
"""


async def _fetch_character_with_state(
    db: Database,
    char_id: str,
    user_room_id: str | None,
    *,
    transit_service: Any = None,
) -> dict[str, Any] | None:
    row = await db.fetchone(
        f"{_CHARACTER_WITH_STATE_SELECT} WHERE c.id = ?",
        (char_id,),
    )
    if row is None:
        return None
    daily_outfit_map: dict[str, Any] | None = None
    local_date: str | None = None
    if _parse_current_outfit_json(row["current_outfit_json"]) is None:
        daily_outfit_map, local_date = await _load_daily_outfit_fallback(db)
    return _row_to_character(
        row,
        user_room_id,
        daily_outfit_map=daily_outfit_map,
        local_date=local_date,
        transit_service=transit_service,
    )


async def _resolve_active_world_spawn_room_id(db: Database) -> tuple[str, str | None]:
    """Resolve (active_world_id, default_spawn_room_id -> first living room -> first enabled room)."""
    world_meta = await load_active_world_meta(db)
    active_wid = str(world_meta.get("id") or "tide_town")
    rows = await db.fetchall(
        """
        SELECT r.id, r.room_role, r.auto_schedule_excluded
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE tp.world_id = ? AND r.enabled = 1 AND tp.enabled = 1
        ORDER BY tp.sort_order ASC, r.sort_order ASC, r.id ASC
        """,
        (active_wid,),
    )
    if not rows:
        return active_wid, None
    room_ids = {str(r["id"]) for r in rows}
    raw_spawn = world_meta.get("default_spawn_room_id")
    if isinstance(raw_spawn, str) and raw_spawn.strip() in room_ids:
        return active_wid, raw_spawn.strip()
    for r in rows:
        if str(r["room_role"] or "").strip().lower() == "living" and not bool(r["auto_schedule_excluded"]):
            return active_wid, str(r["id"])
    for r in rows:
        if str(r["room_role"] or "").strip().lower() == "living":
            return active_wid, str(r["id"])
    for r in rows:
        if not bool(r["auto_schedule_excluded"]):
            return active_wid, str(r["id"])
    return active_wid, str(rows[0]["id"])


async def _upsert_character_world_profile_tx(
    conn: Any,
    *,
    char_id: str,
    world_id: str,
    room_id: str | None,
    routine: dict[str, Any],
    now: str,
) -> None:
    """Sync character's (room_id, bedroom_room_id, favorite_rooms) into character_world_profiles for world_id."""
    async with conn.execute("SELECT 1 FROM worlds WHERE id = ? LIMIT 1", (world_id,)) as cur:
        if await cur.fetchone() is None:
            return
    async with conn.execute(
        """
        SELECT r.id
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE tp.world_id = ?
        """,
        (world_id,),
    ) as cur:
        world_room_ids = {str(r["id"]) for r in await cur.fetchall()}

    safe_room_id = room_id.strip() if isinstance(room_id, str) and room_id.strip() in world_room_ids else None
    raw_bed = routine.get("bedroom_room_id") if isinstance(routine, dict) else None
    safe_bed_id = raw_bed.strip() if isinstance(raw_bed, str) and raw_bed.strip() in world_room_ids else None
    raw_favs = routine.get("favorite_rooms") if isinstance(routine, dict) else None
    safe_favs: list[str] = []
    if isinstance(raw_favs, list):
        seen: set[str] = set()
        for item in raw_favs:
            if isinstance(item, str) and item.strip() in world_room_ids and item.strip() not in seen:
                seen.add(item.strip())
                safe_favs.append(item.strip())

    await conn.execute(
        """
        INSERT INTO character_world_profiles
          (character_id, world_id, room_id, bedroom_room_id, favorite_rooms_json, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(character_id, world_id) DO UPDATE SET
          room_id = excluded.room_id,
          bedroom_room_id = excluded.bedroom_room_id,
          favorite_rooms_json = excluded.favorite_rooms_json,
          updated_at = excluded.updated_at
        """,
        (
            char_id,
            world_id,
            safe_room_id,
            safe_bed_id,
            json.dumps(safe_favs, ensure_ascii=False),
            now,
        ),
    )


async def _validate_room_exists(db: Database, room_id: str | None) -> None:
    if room_id is None:
        return
    active_wid = await get_active_world_id(db)
    row = await db.fetchone(
        """
        SELECT r.id
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE r.id = ? AND tp.world_id = ?
        """,
        (room_id, active_wid),
    )
    if row is None:
        raise AppError(
            "ERR_ROOM_NOT_FOUND",
            f"房间不存在或不属于当前世界：{room_id}",
            status_code=400,
            detail={"room_id": room_id, "world_id": active_wid},
        )


async def _validate_and_normalize_default_routine(
    db: Database,
    routine: dict[str, Any],
) -> dict[str, Any]:
    """Validate structured fields of default_routine while preserving unknown compatible keys verbatim."""
    if not isinstance(routine, dict):
        raise AppError(
            "ERR_INVALID_DEFAULT_ROUTINE",
            "default_routine 必须为 JSON 对象",
            status_code=400,
        )

    normalized: dict[str, Any] = dict(routine)
    active_wid = await get_active_world_id(db)

    # 1. bedroom_room_id: optional string, must exist in active world's rooms when non-empty
    if "bedroom_room_id" in routine:
        raw_bed = routine["bedroom_room_id"]
        if raw_bed is None:
            normalized["bedroom_room_id"] = None
        elif isinstance(raw_bed, str):
            cleaned_bed = raw_bed.strip()
            if not cleaned_bed:
                normalized["bedroom_room_id"] = None
            else:
                row = await db.fetchone(
                    """
                    SELECT r.id
                    FROM rooms r
                    JOIN town_places tp ON tp.id = r.place_id
                    WHERE r.id = ? AND tp.world_id = ?
                    """,
                    (cleaned_bed, active_wid),
                )
                if row is None:
                    raise AppError(
                        "ERR_INVALID_DEFAULT_ROUTINE",
                        f"专属卧室房间不存在或不属于当前世界：{cleaned_bed}",
                        status_code=400,
                        detail={"field": "bedroom_room_id", "room_id": cleaned_bed, "world_id": active_wid},
                    )
                normalized["bedroom_room_id"] = cleaned_bed
        else:
            raise AppError(
                "ERR_INVALID_DEFAULT_ROUTINE",
                "专属卧室（bedroom_room_id）必须为字符串或空值",
                status_code=400,
                detail={"field": "bedroom_room_id"},
            )

    # 2. favorite_rooms: list[str] of existing active-world room IDs, deduplicated preserving order
    if "favorite_rooms" in routine:
        raw_favs = routine["favorite_rooms"]
        if raw_favs is None:
            normalized["favorite_rooms"] = None
        elif not isinstance(raw_favs, list):
            raise AppError(
                "ERR_INVALID_DEFAULT_ROUTINE",
                "常去房间（favorite_rooms）必须为房间 ID 字符串列表",
                status_code=400,
                detail={"field": "favorite_rooms"},
            )
        else:
            deduped: list[str] = []
            seen: set[str] = set()
            for item in raw_favs:
                if not isinstance(item, str) or not item.strip():
                    raise AppError(
                        "ERR_INVALID_DEFAULT_ROUTINE",
                        "常去房间（favorite_rooms）的每一项都必须为非空房间 ID 字符串",
                        status_code=400,
                        detail={"field": "favorite_rooms"},
                    )
                rid = item.strip()
                if rid not in seen:
                    seen.add(rid)
                    deduped.append(rid)

            if deduped:
                placeholders = ",".join("?" for _ in deduped)
                rows = await db.fetchall(
                    f"""
                    SELECT r.id
                    FROM rooms r
                    JOIN town_places tp ON tp.id = r.place_id
                    WHERE r.id IN ({placeholders}) AND tp.world_id = ?
                    """,
                    (*deduped, active_wid),
                )
                existing_ids = {str(r["id"]) for r in rows}
                missing = [rid for rid in deduped if rid not in existing_ids]
                if missing:
                    raise AppError(
                        "ERR_INVALID_DEFAULT_ROUTINE",
                        f"常去房间不存在或不属于当前世界：{', '.join(missing)}",
                        status_code=400,
                        detail={"field": "favorite_rooms", "missing_room_ids": missing, "world_id": active_wid},
                    )
            normalized["favorite_rooms"] = deduped

    # 3. wake_hour / sleep_hour: optional int in 0..23 (strictly rejecting bool)
    for field_name, label in (("wake_hour", "起床时间"), ("sleep_hour", "入睡时间")):
        if field_name not in routine:
            continue
        raw_hour = routine[field_name]
        if raw_hour is None:
            normalized[field_name] = None
        elif isinstance(raw_hour, bool) or not isinstance(raw_hour, int) or not (0 <= raw_hour <= 23):
            raise AppError(
                "ERR_INVALID_DEFAULT_ROUTINE",
                f"{label}（{field_name}）必须为 0~23 之间的整数",
                status_code=400,
                detail={"field": field_name, "value": raw_hour},
            )
        else:
            normalized[field_name] = raw_hour

    # 4. default_outfit: optional string <= 80 chars (preserve verbatim text when non-empty)
    if "default_outfit" in routine:
        raw_outfit = routine["default_outfit"]
        if raw_outfit is None:
            normalized["default_outfit"] = None
        elif not isinstance(raw_outfit, str):
            raise AppError(
                "ERR_INVALID_DEFAULT_ROUTINE",
                "默认穿搭风格（default_outfit）必须为字符串",
                status_code=400,
                detail={"field": "default_outfit"},
            )
        elif not raw_outfit.strip():
            normalized["default_outfit"] = None
        elif len(raw_outfit) > 80:
            raise AppError(
                "ERR_INVALID_DEFAULT_ROUTINE",
                "默认穿搭风格（default_outfit）不能超过 80 字",
                status_code=400,
                detail={"field": "default_outfit", "max_length": 80, "actual_length": len(raw_outfit)},
            )
        else:
            normalized["default_outfit"] = raw_outfit

    return normalized


@router.get("/characters")
async def list_characters(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    user_room_id = await container.db.get_config("user_room_id")
    rows = await container.db.fetchall(
        f"{_CHARACTER_WITH_STATE_SELECT} ORDER BY c.sort_order ASC, c.created_at ASC"
    )
    daily_outfit_map: dict[str, Any] | None = None
    local_date: str | None = None
    if any(_parse_current_outfit_json(r["current_outfit_json"]) is None for r in rows):
        daily_outfit_map, local_date = await _load_daily_outfit_fallback(container.db)
    return {
        "characters": [
            _row_to_character(
                r,
                user_room_id,
                daily_outfit_map=daily_outfit_map,
                local_date=local_date,
                transit_service=container.transit_service,
            )
            for r in rows
        ],
        "user_room_id": user_room_id,
    }


@router.get("/characters/assets/{asset_id}")
async def get_character_asset_endpoint(
    asset_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> Response:
    container = get_container(request)
    raw, media_type, bare_etag = load_character_asset(container.settings, asset_id)
    http_etag = format_http_etag(bare_etag)
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": http_etag,
    }
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and etag_matches(if_none_match, http_etag):
        return Response(status_code=304, headers=headers)
    return Response(content=raw, media_type=media_type, headers=headers)


@router.post("/characters/import", status_code=201)
async def import_character_card(
    body: CharacterImportRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Validate and atomically import a character card + wardrobe items JSON into a new character."""
    char_data = body.character
    if not isinstance(char_data, dict):
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "character 必须为 JSON 对象", status_code=400)

    forbidden = sorted(_FORBIDDEN_MODEL_OVERRIDE_KEYS.intersection(char_data.keys()))
    if forbidden:
        raise AppError(
            "ERR_NO_PER_CHAR_MODEL_OVERRIDE",
            "所有角色主对话统一使用唯一 chat_main 模型，不支持单角色模型覆盖",
            status_code=400,
            detail={"forbidden_fields": forbidden},
        )

    raw_name = char_data.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip() or len(raw_name.strip()) > 64:
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "角色名称必须为 1~64 字的非空字符串", status_code=400)
    name_clean = raw_name.strip()

    raw_persona = char_data.get("persona_text")
    if not isinstance(raw_persona, str):
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "persona_text 必须为字符串", status_code=400)

    raw_aliases = char_data.get("aliases", [])
    if raw_aliases is None:
        raw_aliases = []
    if not isinstance(raw_aliases, list) or len(raw_aliases) > 32 or not all(isinstance(a, str) for a in raw_aliases):
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "aliases 必须为不超过 32 项的字符串列表", status_code=400)

    raw_bio = char_data.get("short_bio", "")
    if raw_bio is None:
        raw_bio = ""
    if not isinstance(raw_bio, str) or len(raw_bio) > 2_000:
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "short_bio 必须为不超过 2000 字的字符串", status_code=400)

    appearance_tags = _validate_appearance_tags(char_data.get("appearance_tags", ""))
    tts_provider = str(char_data.get("tts_provider") or "fish_audio").strip() or "fish_audio"
    raw_voice = char_data.get("tts_voice_id")
    if raw_voice is not None and not isinstance(raw_voice, str):
        raise AppError("ERR_INVALID_CHARACTER_IMPORT", "tts_voice_id 必须为字符串或空值", status_code=400)
    tts_voice_id = raw_voice.strip() if isinstance(raw_voice, str) and raw_voice.strip() else None

    raw_tts_cfg = char_data.get("tts_config") if "tts_config" in char_data else char_data.get("tts_config_json")
    validated_tts_cfg = _validate_and_normalize_tts_config(raw_tts_cfg)

    prepared_wardrobe = _validate_import_wardrobe_items(body.wardrobe)

    container = get_container(request)
    db = container.db

    raw_routine = char_data.get("default_routine", {})
    if raw_routine is None:
        raw_routine = {}
    if not isinstance(raw_routine, dict):
        raise AppError("ERR_INVALID_DEFAULT_ROUTINE", "default_routine 必须为 JSON 对象", status_code=400)

    # Gracefully drop foreign bedroom/favorite_rooms IDs not present in the active world before standard validation.
    active_wid = await get_active_world_id(db)
    portable_routine = dict(raw_routine)
    if isinstance(portable_routine.get("bedroom_room_id"), str) and portable_routine["bedroom_room_id"].strip():
        bed_id = portable_routine["bedroom_room_id"].strip()
        bed_row = await db.fetchone(
            """
            SELECT r.id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id = ? AND tp.world_id = ?
            """,
            (bed_id, active_wid),
        )
        if bed_row is None:
            logger.info("Character import dropped unknown/other-world bedroom_room_id=%r (world=%s)", bed_id, active_wid)
            portable_routine["bedroom_room_id"] = None
    if isinstance(portable_routine.get("favorite_rooms"), list):
        valid_favs: list[str] = []
        for rid in portable_routine["favorite_rooms"]:
            if isinstance(rid, str) and rid.strip():
                clean_rid = rid.strip()
                fav_row = await db.fetchone(
                    """
                    SELECT r.id
                    FROM rooms r
                    JOIN town_places tp ON tp.id = r.place_id
                    WHERE r.id = ? AND tp.world_id = ?
                    """,
                    (clean_rid, active_wid),
                )
                if fav_row is not None:
                    valid_favs.append(clean_rid)
                else:
                    logger.info("Character import dropped unknown/other-world favorite_room=%r (world=%s)", clean_rid, active_wid)
        portable_routine["favorite_rooms"] = valid_favs
    validated_routine = await _validate_and_normalize_default_routine(db, portable_routine)

    if body.id is not None:
        if not _SAFE_CHAR_ID_RE.fullmatch(body.id):
            raise AppError(
                "ERR_INVALID_CHARACTER",
                "角色 ID 仅支持字母、数字、下划线与连字符（1~64 位）",
                status_code=400,
            )
        char_id = body.id
        if await db.fetchone("SELECT id FROM characters WHERE id = ?", (char_id,)) is not None:
            raise AppError("ERR_CHARACTER_EXISTS", f"角色 ID 已存在：{char_id}", status_code=409)
    else:
        char_id = f"char_{secrets.token_urlsafe(6)}"

    initial_room_id = body.room_id
    if initial_room_id is not None:
        await _validate_room_exists(db, initial_room_id)
    else:
        active_wid, initial_room_id = await _resolve_active_world_spawn_room_id(db)

    now = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, appearance_tags, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (
                char_id,
                name_clean,
                json.dumps(raw_aliases, ensure_ascii=False),
                appearance_tags,
                raw_bio,
                raw_persona,  # verbatim!
                json.dumps(validated_routine, ensure_ascii=False),
                tts_provider,
                tts_voice_id,
                json.dumps(validated_tts_cfg, ensure_ascii=False),
                1 if body.enabled else 0,
                now,
                now,
            ),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              mood_updated_at, updated_at
            )
            VALUES (?, ?, '', 'planned', ?, ?)
            """,
            (char_id, initial_room_id, now, now),
        )
        await _upsert_character_world_profile_tx(
            conn,
            char_id=char_id,
            world_id=active_wid,
            room_id=initial_room_id,
            routine=validated_routine,
            now=now,
        )
        for item in prepared_wardrobe:
            item_id = f"wi_{secrets.token_hex(8)}"
            await conn.execute(
                """
                INSERT INTO wardrobe_items (
                  id, character_id, name, category, description, visual_tags,
                  seasons_json, weather_tags_json, image_asset_id, image_etag,
                  source, source_message_id, is_favorite, wear_count,
                  last_worn_date, archived, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'user', NULL, ?, 0, NULL, 0, ?, ?)
                """,
                (
                    item_id,
                    char_id,
                    item["name"],
                    item["category"],
                    item["description"],
                    item["visual_tags"],
                    json.dumps(item["seasons"], ensure_ascii=False),
                    json.dumps(item["weather_tags"], ensure_ascii=False),
                    1 if item["is_favorite"] else 0,
                    now,
                    now,
                ),
            )

    user_room_id = await db.get_config("user_room_id")
    created_char = await _fetch_character_with_state(
        db, char_id, user_room_id, transit_service=container.transit_service
    )
    assert created_char is not None
    imported_wardrobe = await list_wardrobe_items(db, char_id)
    return {
        "character": created_char,
        "wardrobe_items": imported_wardrobe,
        "imported_wardrobe_count": len(imported_wardrobe),
    }


@router.get("/characters/{character_id}/export")
async def export_character_card(
    character_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Export sanitized character card + active wardrobe items JSON (zero secrets/local asset paths)."""
    container = get_container(request)
    db = container.db
    row = await db.fetchone("SELECT * FROM characters WHERE id = ?", (character_id,))
    if row is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{character_id}", status_code=404)

    row_keys = row.keys() if hasattr(row, "keys") else ()
    appearance_tags = str(row["appearance_tags"] or "") if "appearance_tags" in row_keys else ""
    wardrobe_items = await list_wardrobe_items(db, character_id, include_archived=False)

    return {
        "format": "tide-town-character-card",
        "schema_version": 1,
        "exported_at": utc_now_iso(),
        "character": {
            "name": str(row["name"]),
            "aliases": json.loads(row["aliases_json"] or "[]"),
            "short_bio": str(row["short_bio"] or ""),
            "appearance_tags": appearance_tags,
            "persona_text": str(row["persona_text"]),  # verbatim
            "default_routine": json.loads(row["default_routine_json"] or "{}"),
            "tts_provider": str(row["tts_provider"] or "fish_audio"),
            "tts_voice_id": row["tts_voice_id"],
            "tts_config": _sanitize_tts_config_for_export(row["tts_config_json"]),
        },
        "wardrobe": [
            {
                "name": item["name"],
                "category": item["category"],
                "description": item["description"],
                "visual_tags": item["visual_tags"],
                "seasons": item["seasons"],
                "weather_tags": item["weather_tags"],
                "is_favorite": item["is_favorite"],
            }
            for item in wardrobe_items
        ],
    }


@router.get("/characters/{char_id}")
async def get_character(
    char_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    user_room_id = await container.db.get_config("user_room_id")
    character = await _fetch_character_with_state(
        container.db, char_id, user_room_id, transit_service=container.transit_service
    )
    if character is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)
    return character


@router.post("/characters", status_code=201)
async def create_character(
    body: CharacterCreateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    _reject_forbidden_fields(body.model_extra)

    name_clean = body.name.strip()
    if not name_clean or len(name_clean) > 64:
        raise AppError("ERR_INVALID_CHARACTER", "角色名称必须为 1~64 字的非空字符串", status_code=400)

    container = get_container(request)

    if body.id is not None:
        if not _SAFE_CHAR_ID_RE.fullmatch(body.id):
            raise AppError(
                "ERR_INVALID_CHARACTER",
                "角色 ID 仅支持字母、数字、下划线与连字符（1~64 位）",
                status_code=400,
            )
        char_id = body.id
        existing = await container.db.fetchone("SELECT id FROM characters WHERE id = ?", (char_id,))
        if existing is not None:
            raise AppError("ERR_CHARACTER_EXISTS", f"角色 ID 已存在：{char_id}", status_code=409)
    else:
        char_id = f"char_{secrets.token_urlsafe(6)}"

    validated_routine = await _validate_and_normalize_default_routine(container.db, body.default_routine)
    validated_appearance_tags = _validate_appearance_tags(body.appearance_tags)
    raw_tts_in = body.tts_config if ("tts_config" in body.model_fields_set or body.tts_config) else body.tts_config_json
    validated_tts_config = _validate_and_normalize_tts_config(raw_tts_in)

    initial_room_id = body.room_id
    if initial_room_id is not None:
        await _validate_room_exists(container.db, initial_room_id)
        active_wid = await get_active_world_id(container.db)
    else:
        active_wid, initial_room_id = await _resolve_active_world_spawn_room_id(container.db)

    now = utc_now_iso()
    # CRITICAL: Save body.persona_text verbatim with zero strip() or transformation!
    async with container.db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, appearance_tags, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                char_id,
                name_clean,
                json.dumps(body.aliases, ensure_ascii=False),
                body.avatar_url,
                validated_appearance_tags,
                body.short_bio,
                body.persona_text,
                json.dumps(validated_routine, ensure_ascii=False),
                body.tts_provider,
                body.tts_voice_id,
                json.dumps(validated_tts_config, ensure_ascii=False),
                body.sort_order,
                1 if body.enabled else 0,
                now,
                now,
            ),
        )
        await conn.execute(
            """
            INSERT INTO character_states (
              character_id, room_id, activity_text, activity_basis,
              mood_updated_at, updated_at
            )
            VALUES (?, ?, ?, 'planned', ?, ?)
            """,
            (char_id, initial_room_id, body.activity_text, now, now),
        )
        await _upsert_character_world_profile_tx(
            conn,
            char_id=char_id,
            world_id=active_wid,
            room_id=initial_room_id,
            routine=validated_routine,
            now=now,
        )

    user_room_id = await container.db.get_config("user_room_id")
    created = await _fetch_character_with_state(
        container.db, char_id, user_room_id, transit_service=container.transit_service
    )
    assert created is not None
    return created


@router.put("/characters/{char_id}")
async def update_character(
    char_id: str,
    body: CharacterUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    _reject_forbidden_fields(body.model_extra)

    container = get_container(request)
    existing = await container.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
    if existing is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)

    fields_set = body.model_fields_set
    if "room_id" in fields_set and body.room_id is not None:
        await _validate_room_exists(container.db, body.room_id)

    new_name = existing["name"]
    if "name" in fields_set and body.name is not None:
        cleaned = body.name.strip()
        if not cleaned or len(cleaned) > 64:
            raise AppError("ERR_INVALID_CHARACTER", "角色名称必须为 1~64 字的非空字符串", status_code=400)
        new_name = cleaned

    # CRITICAL: Never strip() persona_text!
    new_persona = body.persona_text if ("persona_text" in fields_set and body.persona_text is not None) else existing["persona_text"]
    new_aliases_json = (
        json.dumps(body.aliases, ensure_ascii=False)
        if ("aliases" in fields_set and body.aliases is not None)
        else existing["aliases_json"]
    )
    new_avatar = body.avatar_url if "avatar_url" in fields_set else existing["avatar_url"]
    existing_keys = existing.keys() if hasattr(existing, "keys") else ()
    existing_appearance_tags = str(existing["appearance_tags"] or "") if "appearance_tags" in existing_keys else ""
    new_appearance_tags = (
        _validate_appearance_tags(body.appearance_tags)
        if "appearance_tags" in fields_set
        else existing_appearance_tags
    )
    new_bio = body.short_bio if ("short_bio" in fields_set and body.short_bio is not None) else existing["short_bio"]
    if "default_routine" in fields_set and body.default_routine is not None:
        validated_routine = await _validate_and_normalize_default_routine(container.db, body.default_routine)
        new_routine_json = json.dumps(validated_routine, ensure_ascii=False)
    else:
        new_routine_json = existing["default_routine_json"]
    new_tts_provider = (
        body.tts_provider
        if ("tts_provider" in fields_set and body.tts_provider is not None)
        else existing["tts_provider"]
    )
    new_tts_voice_id = body.tts_voice_id if "tts_voice_id" in fields_set else existing["tts_voice_id"]
    if "tts_config" in fields_set and body.tts_config is not None:
        validated_tts_cfg = _validate_and_normalize_tts_config(body.tts_config)
        new_tts_config_json = json.dumps(validated_tts_cfg, ensure_ascii=False)
    elif "tts_config_json" in fields_set and body.tts_config_json is not None:
        validated_tts_cfg = _validate_and_normalize_tts_config(body.tts_config_json)
        new_tts_config_json = json.dumps(validated_tts_cfg, ensure_ascii=False)
    else:
        new_tts_config_json = existing["tts_config_json"]
    new_sort_order = (
        body.sort_order if ("sort_order" in fields_set and body.sort_order is not None) else existing["sort_order"]
    )
    new_enabled = (
        (1 if body.enabled else 0)
        if ("enabled" in fields_set and body.enabled is not None)
        else existing["enabled"]
    )

    if "room_id" in fields_set and container.transit_service is not None:
        await container.transit_service.cancel_walk(char_id)

    now = utc_now_iso()
    async with container.db.write_transaction() as conn:
        await conn.execute(
            """
            UPDATE characters
            SET name = ?, aliases_json = ?, avatar_url = ?, appearance_tags = ?, short_bio = ?,
                persona_text = ?, default_routine_json = ?, tts_provider = ?,
                tts_voice_id = ?, tts_config_json = ?, sort_order = ?,
                enabled = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                new_name,
                new_aliases_json,
                new_avatar,
                new_appearance_tags,
                new_bio,
                new_persona,
                new_routine_json,
                new_tts_provider,
                new_tts_voice_id,
                new_tts_config_json,
                new_sort_order,
                new_enabled,
                now,
                char_id,
            ),
        )

        if "room_id" in fields_set or "activity_text" in fields_set:
            async with conn.execute(
                "SELECT room_id, activity_text FROM character_states WHERE character_id = ?",
                (char_id,),
            ) as cur:
                st = await cur.fetchone()

            if st is None:
                await conn.execute(
                    """
                    INSERT INTO character_states (
                      character_id, room_id, activity_text, activity_basis,
                      mood_updated_at, updated_at
                    )
                    VALUES (?, ?, ?, 'planned', ?, ?)
                    """,
                    (
                        char_id,
                        body.room_id if "room_id" in fields_set else None,
                        body.activity_text if ("activity_text" in fields_set and body.activity_text is not None) else "",
                        now,
                        now,
                    ),
                )
            else:
                next_room = body.room_id if "room_id" in fields_set else st["room_id"]
                next_act = (
                    body.activity_text
                    if ("activity_text" in fields_set and body.activity_text is not None)
                    else st["activity_text"]
                )
                await conn.execute(
                    """
                    UPDATE character_states
                    SET room_id = ?, activity_text = ?, updated_at = ?
                    WHERE character_id = ?
                    """,
                    (next_room, next_act, now, char_id),
                )

        if "default_routine" in fields_set or "room_id" in fields_set:
            active_wid = await get_active_world_id(conn)
            async with conn.execute(
                "SELECT room_id FROM character_states WHERE character_id = ?",
                (char_id,),
            ) as cur:
                cur_st = await cur.fetchone()
            effective_room = cur_st["room_id"] if cur_st is not None else None
            try:
                effective_routine = json.loads(new_routine_json or "{}")
                if not isinstance(effective_routine, dict):
                    effective_routine = {}
            except (TypeError, ValueError):
                effective_routine = {}
            await _upsert_character_world_profile_tx(
                conn,
                char_id=char_id,
                world_id=active_wid,
                room_id=effective_room,
                routine=effective_routine,
                now=now,
            )

    user_room_id = await container.db.get_config("user_room_id")
    updated = await _fetch_character_with_state(
        container.db, char_id, user_room_id, transit_service=container.transit_service
    )
    assert updated is not None
    return updated


async def _bind_character_reference_asset(
    *,
    container: Any,
    char_id: str,
    existing: Any,
    raw_bytes: bytes,
    filename: str,
    set_as_avatar: bool,
    extract_tags: bool,
    overwrite_tags: bool,
) -> dict[str, Any]:
    """Save reference image into character-assets/, update DB/avatar/appearance_tags, GC old files."""
    saved = save_character_asset(container.settings, raw_bytes, filename=filename)
    new_asset_id = str(saved["asset_id"])
    new_etag = str(saved["etag"])
    new_ref_url = str(saved["url"])

    existing_keys = existing.keys() if hasattr(existing, "keys") else ()
    old_asset_id = str(existing["ref_image_asset_id"] or "").strip() if "ref_image_asset_id" in existing_keys else ""
    old_avatar_url = existing["avatar_url"]
    if set_as_avatar:
        next_avatar_url = new_ref_url
    else:
        next_avatar_url = old_avatar_url

    existing_tags = str(existing["appearance_tags"] or "") if "appearance_tags" in existing_keys else ""
    next_appearance_tags = existing_tags
    if extract_tags and (not existing_tags.strip() or overwrite_tags):
        extracted = await extract_appearance_tags_from_image(
            raw_bytes,
            saved["mime"],
            character_name=str(existing["name"] or ""),
            persona_text=str(existing["persona_text"] or ""),
            llm_client=container.llm_client,
            conn=container.db,
            character_id=char_id,
        )
        if extracted:
            next_appearance_tags = extracted

    now = utc_now_iso()
    try:
        async with container.db.write_transaction() as conn:
            await conn.execute(
                """
                UPDATE characters
                SET ref_image_asset_id = ?, ref_image_etag = ?, avatar_url = ?,
                    appearance_tags = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_asset_id, new_etag, next_avatar_url, next_appearance_tags, now, char_id),
            )
    except Exception:
        await gc_unreferenced_character_assets(container.db, container.settings)
        raise

    await gc_unreferenced_character_assets(container.db, container.settings)
    user_room_id = await container.db.get_config("user_room_id")
    updated = await _fetch_character_with_state(
        container.db, char_id, user_room_id, transit_service=container.transit_service
    )
    assert updated is not None
    return updated


@router.post("/characters/{char_id}/reference-image")
async def upload_or_select_character_reference_image(
    char_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Bind a character reference image from either multipart file upload or a generated_images record."""
    container = get_container(request)
    existing = await container.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
    if existing is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)

    content_type = (request.headers.get("content-type") or "").lower()
    raw_bytes: bytes | None = None
    filename = "reference.png"
    generated_image_id: str | None = None
    set_as_avatar = False
    extract_tags = False
    overwrite_tags = False

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            raw_bytes = await upload.read(CHARACTER_ASSET_MAX_BYTES + 1)
            filename = getattr(upload, "filename", None) or "reference.png"
        raw_gid = form.get("generated_image_id")
        if isinstance(raw_gid, str) and raw_gid.strip():
            generated_image_id = raw_gid.strip()
        set_as_avatar = _parse_bool_flag(form.get("set_as_avatar"), default=False)
        extract_tags = _parse_bool_flag(form.get("extract_tags"), default=False)
        overwrite_tags = _parse_bool_flag(form.get("overwrite_tags"), default=False)
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise AppError(
                "ERR_INVALID_JSON",
                "参考图请求必须为 multipart/form-data 上传或合法 JSON 对象",
                status_code=400,
            ) from exc
        if not isinstance(body, dict):
            raise AppError("ERR_INVALID_JSON", "参考图请求体必须为 JSON 对象", status_code=400)
        raw_gid = body.get("generated_image_id")
        generated_image_id = raw_gid.strip() if isinstance(raw_gid, str) and raw_gid.strip() else None
        set_as_avatar = _parse_bool_flag(body.get("set_as_avatar"), default=False)
        extract_tags = _parse_bool_flag(body.get("extract_tags"), default=False)
        overwrite_tags = _parse_bool_flag(body.get("overwrite_tags"), default=False)

    if raw_bytes is None:
        if not generated_image_id:
            raise AppError("ERR_INVALID_INPUT", "请上传参考图文件或提供 generated_image_id", status_code=400)
        img_svc = _get_image_gen_service(request)
        raw_bytes, resolved_mime = await _read_generated_image_bytes(img_svc, container.settings, generated_image_id)
        ext = "jpg" if "jpeg" in resolved_mime else ("webp" if "webp" in resolved_mime else "png")
        filename = f"{generated_image_id}.{ext}"

    return await _bind_character_reference_asset(
        container=container,
        char_id=char_id,
        existing=existing,
        raw_bytes=raw_bytes,
        filename=filename,
        set_as_avatar=set_as_avatar,
        extract_tags=extract_tags,
        overwrite_tags=overwrite_tags,
    )


@router.post("/characters/{char_id}/reference-image/generate")
async def generate_character_reference_image(
    char_id: str,
    request: Request,
    body: CharacterRefGenerateRequest | None = Body(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Generate a clean character reference portrait via ImageGenService and save to character-assets/."""
    req_body = body or CharacterRefGenerateRequest()
    container = get_container(request)
    existing = await container.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
    if existing is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)

    backend_override = _validate_backend_override(req_body.backend_override)
    img_svc = _get_image_gen_service(request)
    effective_backend = await _resolve_and_check_backend(img_svc, backend_override)

    prompt_text = await _compose_character_ref_prompt(
        existing,
        llm_client=container.llm_client,
        backend_type=effective_backend,
        extra_prompt=req_body.extra_prompt or "",
    )

    gen_res = await img_svc.generate_image(
        prompt_text,
        backend_override=backend_override,
        character_id=char_id,
        kind="character_ref",
        allow_when_disabled=True,
    )
    generated_image_id, backend_used, prompt_used, inline_bytes, inline_mime = _extract_gen_result(
        gen_res,
        fallback_prompt=prompt_text,
        fallback_backend=effective_backend,
    )

    if inline_bytes:
        raw_bytes, mime = inline_bytes, (inline_mime or "image/png")
    elif generated_image_id:
        raw_bytes, mime = await _read_generated_image_bytes(img_svc, container.settings, generated_image_id)
    else:
        raise AppError("ERR_IMAGE_GEN_EMPTY_RESULT", "生图引擎未返回有效图片结果", status_code=502)

    ext = "jpg" if "jpeg" in mime else ("webp" if "webp" in mime else "png")
    updated = await _bind_character_reference_asset(
        container=container,
        char_id=char_id,
        existing=existing,
        raw_bytes=raw_bytes,
        filename=f"{generated_image_id or char_id}.{ext}",
        set_as_avatar=req_body.set_as_avatar,
        extract_tags=req_body.extract_tags,
        overwrite_tags=req_body.overwrite_tags,
    )
    return {
        "character": updated,
        "generated_image_id": generated_image_id,
        "backend_used": backend_used,
        "prompt_used": prompt_used,
    }


@router.post("/characters/{char_id}/reference-image/set-avatar")
async def set_character_reference_as_avatar(
    char_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """One-click sync current character ref_image_url to avatar_url."""
    container = get_container(request)
    existing = await container.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
    if existing is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)

    existing_keys = existing.keys() if hasattr(existing, "keys") else ()
    ref_asset_id = str(existing["ref_image_asset_id"] or "").strip() if "ref_image_asset_id" in existing_keys else ""
    ref_etag = str(existing["ref_image_etag"] or "").strip() if "ref_image_etag" in existing_keys else ""
    if not ref_asset_id:
        raise AppError("ERR_NO_REFERENCE_IMAGE", "该角色尚未设置参考图，请先上传或生成参考图", status_code=400)

    ref_url = build_character_asset_url(ref_asset_id, ref_etag)
    now = utc_now_iso()
    await container.db.execute_write(
        "UPDATE characters SET avatar_url = ?, updated_at = ? WHERE id = ?",
        (ref_url, now, char_id),
    )
    user_room_id = await container.db.get_config("user_room_id")
    updated = await _fetch_character_with_state(
        container.db, char_id, user_room_id, transit_service=container.transit_service
    )
    assert updated is not None
    return updated


@router.delete("/characters/{char_id}/reference-image")
async def delete_character_reference_image(
    char_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Unbind character reference image, clear avatar_url if pointing to it, and GC disk files."""
    container = get_container(request)
    existing = await container.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
    if existing is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)

    existing_keys = existing.keys() if hasattr(existing, "keys") else ()
    old_asset_id = str(existing["ref_image_asset_id"] or "").strip() if "ref_image_asset_id" in existing_keys else ""
    old_avatar_url = existing["avatar_url"]
    next_avatar_url = None if (old_asset_id and _avatar_points_to_asset(old_avatar_url, old_asset_id)) else old_avatar_url

    now = utc_now_iso()
    await container.db.execute_write(
        """
        UPDATE characters
        SET ref_image_asset_id = NULL, ref_image_etag = NULL, avatar_url = ?, updated_at = ?
        WHERE id = ?
        """,
        (next_avatar_url, now, char_id),
    )
    await gc_unreferenced_character_assets(container.db, container.settings)
    user_room_id = await container.db.get_config("user_room_id")
    updated = await _fetch_character_with_state(
        container.db, char_id, user_room_id, transit_service=container.transit_service
    )
    assert updated is not None
    return updated


@router.delete("/characters/{char_id}")
async def delete_character(
    char_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    existing = await container.db.fetchone("SELECT id FROM characters WHERE id = ?", (char_id,))
    if existing is None:
        raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)

    if container.transit_service is not None:
        await container.transit_service.cancel_walk(char_id)
    await container.db.execute_write("DELETE FROM characters WHERE id = ?", (char_id,))
    await gc_unreferenced_character_assets(container.db, container.settings)
    return {"deleted": True, "id": char_id}
