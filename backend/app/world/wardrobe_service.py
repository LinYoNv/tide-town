"""Facade service unifying wardrobe storage, AI generation/vision, Plan B gifts, and WS event broadcasting."""

from __future__ import annotations

import inspect
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.image_gen.types import DEFAULT_NEGATIVE_PROMPT, IMAGE_GEN_BACKENDS, normalize_prompt
from app.world.character_assets import resolve_character_asset
from app.world.wardrobe_ai import (
    _broadcast_ws,
    _unpack_wear_result,
    generate_starter_wardrobe,
    process_chat_outfit_turn,
    recognize_outfit_from_image,
)
from app.world.wardrobe_store import (
    WARDROBE_ASSET_MAX_BYTES,
    batch_create_wardrobe_items,
    build_compact_wardrobe_catalog,
    build_planner_wardrobe_brief,
    build_wardrobe_asset_url,
    claim_pending_gift,
    create_wardrobe_item,
    delete_wardrobe_item,
    dismiss_pending_gift,
    etag_matches,
    format_outfit_one_line,
    gc_wardrobe_asset_if_unreferenced,
    get_current_outfit,
    get_town_weather,
    get_wardrobe_item,
    list_outfit_logs,
    list_pending_gifts,
    list_wardrobe_items,
    needs_wardrobe_prompt_context,
    normalize_etag,
    parse_current_outfit_json,
    resolve_wardrobe_asset,
    save_wardrobe_asset,
    set_outfit_lock,
    undo_gift_item,
    update_town_weather,
    update_wardrobe_item,
    wear_outfit,
)

logger = logging.getLogger(__name__)

WARDROBE_REF_STYLES: tuple[str, ...] = ("item_display", "character_tryon")
_ITEM_DISPLAY_PREFIX = (
    "no humans, outfit display, flat lay clothing photography, "
    "clean warm off-white studio background, soft natural lighting, high detail, centered composition"
)
_ITEM_DISPLAY_NEGATIVE_EXTRA = (
    "1girl, 1boy, person, human, face, mannequin head, hands, feet, text, watermark"
)
_BACKEND_UNCONFIGURED_MSG: dict[str, str] = {
    "gpt_image": "GPT Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
    "nai_native": "官方 / 中转 NAI 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
    "sta1n": "sta1n 渠道尚未配置 Token，请先在「模型与设置 → 生图引擎」配置后再试",
}
_SAFE_GEN_ASSET_ID_RE = re.compile(r"^gen_[A-Za-z0-9_-]{8,48}$")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_THOUGHT_BLOCK_RE = re.compile(r"<(?:thought|think)\b[^>]*>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```$")
_GEN_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}
_CATEGORY_FALLBACK_TAGS: dict[str, str] = {
    "outdoor": "casual everyday outfit, neatly folded fashion clothing set",
    "homewear": "cozy loungewear set, soft home clothing",
    "sleepwear": "soft sleepwear pajamas set, comfortable nightwear",
    "formal": "elegant formal dress outfit, refined fabric details",
    "special": "themed costume outfit set, decorative details",
    "accessory": "fashion accessory item, delicate craftsmanship",
}
_ZH_CLOTHING_HINTS: tuple[tuple[str, str], ...] = (
    ("米白", "cream white"), ("奶白", "ivory white"), ("白色", "white"), ("白", "white"),
    ("黑色", "black"), ("黑", "black"), ("粉色", "pastel pink"), ("粉", "pink"),
    ("浅蓝", "light blue"), ("藏青", "navy blue"), ("蓝色", "blue"), ("蓝", "blue"),
    ("红色", "red"), ("酒红", "burgundy red"), ("米色", "beige"), ("卡其", "khaki"),
    ("灰色", "gray"), ("灰", "gray"), ("绿色", "green"), ("浅紫", "lavender"), ("紫", "purple"),
    ("黄色", "yellow"), ("鹅黄", "butter yellow"), ("棕色", "brown"), ("驼色", "camel brown"),
    ("格子", "plaid pattern"), ("条纹", "striped"), ("碎花", "floral print"), ("蕾丝", "lace trim"),
    ("蝴蝶结", "ribbon bow"), ("荷叶边", "frills"), ("针织", "knitted"), ("毛衣", "knit sweater"),
    ("开衫", "cardigan"), ("卫衣", "hoodie"), ("衬衫", "collared shirt"), ("衬衣", "blouse"),
    ("连衣裙", "one-piece dress"), ("百褶裙", "pleated skirt"), ("半身裙", "skirt"), ("短裙", "mini skirt"),
    ("长裙", "long skirt"), ("牛仔裤", "denim jeans"), ("阔腿裤", "wide-leg trousers"), ("短裤", "shorts"),
    ("长裤", "trousers"), ("大衣", "wool coat"), ("风衣", "trench coat"), ("外套", "jacket"),
    ("西装", "blazer"), ("睡衣", "pajamas"), ("睡裙", "nightgown"), ("女仆", "maid outfit"),
    ("水手服", "sailor uniform"), ("校服", "school uniform"), ("汉服", "hanfu"), ("旗袍", "cheongsam"),
    ("围巾", "scarf"), ("贝雷帽", "beret hat"), ("帽子", "hat"), ("丝袜", "tights"),
    ("过膝袜", "thigh-high socks"), ("短袜", "ankle socks"), ("乐福鞋", "loafers"), ("玛丽珍", "mary jane shoes"),
    ("运动鞋", "sneakers"), ("靴子", "boots"), ("高跟鞋", "heels"), ("拖鞋", "slippers"),
    ("项链", "necklace"), ("耳环", "earrings"), ("发卡", "hairpin"), ("包包", "handbag"),
)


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


async def _resolve_and_check_backend(
    image_gen_service: Any,
    backend_override: str | None,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve effective backend and raise explicit HTTP 400 when a real ImageGenService lacks credentials."""
    if image_gen_service is None:
        raise AppError("ERR_IMAGE_GEN_NOT_CONFIGURED", "生图引擎服务未初始化，请先检查后端配置", status_code=400)

    raw_cfg: dict[str, Any] | None = None
    get_raw_fn = getattr(image_gen_service, "get_raw_config", None)
    if callable(get_raw_fn):
        res = get_raw_fn()
        raw_cfg = await res if inspect.isawaitable(res) else res

    effective = backend_override or (
        str(raw_cfg.get("active_backend") or "sta1n") if isinstance(raw_cfg, dict) else "sta1n"
    )
    if isinstance(raw_cfg, dict) and getattr(image_gen_service, "_provider_factory", None) is None:
        if effective == "gpt_image" and not (raw_cfg.get("gpt_image") or {}).get("api_key_enc"):
            raise AppError(
                "ERR_IMAGE_GEN_NOT_CONFIGURED",
                _BACKEND_UNCONFIGURED_MSG["gpt_image"],
                status_code=400,
                detail={"backend": effective},
            )
        if effective == "nai_native" and not (raw_cfg.get("nai_native") or {}).get("api_key_enc"):
            raise AppError(
                "ERR_IMAGE_GEN_NOT_CONFIGURED",
                _BACKEND_UNCONFIGURED_MSG["nai_native"],
                status_code=400,
                detail={"backend": effective},
            )
        if effective == "sta1n":
            sta1n_cfg = raw_cfg.get("sta1n") or {}
            if not sta1n_cfg.get("token_enc"):
                raise AppError(
                    "ERR_IMAGE_GEN_NOT_CONFIGURED",
                    _BACKEND_UNCONFIGURED_MSG["sta1n"],
                    status_code=400,
                    detail={"backend": effective},
                )
            if not str(sta1n_cfg.get("base_url") or "").strip():
                raise AppError(
                    "ERR_IMAGE_GEN_NOT_CONFIGURED",
                    "请先在生图设置中填写中转接口地址 (Base URL)",
                    status_code=400,
                    detail={"backend": effective},
                )
    return effective, raw_cfg


def _merge_negative_prompt(base_negative: str | None, extra_negative: str) -> str:
    combined = f"{base_negative or DEFAULT_NEGATIVE_PROMPT}, {extra_negative}"
    seen: set[str] = set()
    tokens: list[str] = []
    for part in combined.split(","):
        tok = part.strip()
        if not tok:
            continue
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            tokens.append(tok)
    return ", ".join(tokens)


def _weather_to_english_mood(weather_text: str) -> str:
    w = (weather_text or "").strip()
    if not w:
        return "soft natural daylight, pleasant weather atmosphere"
    if any(k in w for k in ("雪", "冰", "寒")):
        return "crisp winter daylight, soft cool sunlight"
    if any(k in w for k in ("雨", "雷", "阵雨")):
        return "soft diffused rainy day lighting, cozy indoor window glow"
    if any(k in w for k in ("阴", "多云", "雾")):
        return "soft overcast diffused daylight, gentle neutral tones"
    if any(k in w for k in ("晴", "阳", "暖", "微风")):
        return "bright warm natural sunlight, clear sunny day mood"
    return "soft natural daylight, pleasant daily lighting"


def _fallback_clothing_tags_from_zh(name: str, description: str, category: str, accessories_text: str = "") -> str:
    combined = f"{name} {description} {accessories_text}"
    matched: list[str] = []
    seen: set[str] = set()
    for zh, en in _ZH_CLOTHING_HINTS:
        if zh in combined and en not in seen:
            seen.add(en)
            matched.append(en)
        if len(matched) >= 12:
            break
    cat_tag = _CATEGORY_FALLBACK_TAGS.get(category or "outdoor", _CATEGORY_FALLBACK_TAGS["outdoor"])
    if matched:
        return ", ".join(matched)
    return cat_tag


def _extract_gen_result(
    gen_res: Any,
    *,
    fallback_prompt: str,
    fallback_backend: str,
) -> tuple[str, str, str, bytes | None, str | None]:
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


async def _read_generated_image_bytes(image_gen_service: Any, settings: Settings, asset_id: str) -> tuple[bytes, str]:
    clean_id = (asset_id or "").strip()
    if not clean_id:
        raise AppError("ERR_IMAGE_GEN_EMPTY_RESULT", "生图引擎未返回有效图片资产 ID", status_code=502)

    read_fn = getattr(image_gen_service, "read_asset_bytes", None)
    if callable(read_fn):
        res = read_fn(clean_id)
        resolved = await res if inspect.isawaitable(res) else res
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
        f"无法读取生成的图片文件：{clean_id}",
        status_code=502,
        detail={"generated_image_id": clean_id},
    )


class WardrobeService:
    """Cohesive facade over wardrobe_store + wardrobe_ai with uniform WebSocket notifications."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        llm_client: Any = None,
        ws_hub: Any = None,
        image_gen_service: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.ws_hub = ws_hub
        self.image_gen_service = image_gen_service

    async def _resolve_local_date(self, local_date: str | None = None) -> str:
        if isinstance(local_date, str) and local_date.strip():
            return local_date.strip()
        tz_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone) or "Asia/Shanghai")
        try:
            tz = ZoneInfo(tz_name)
        except Exception:
            logger.warning("Invalid system_timezone=%r; falling back to UTC", tz_name)
            tz = ZoneInfo("UTC")
        return datetime.now(timezone.utc).astimezone(tz).strftime("%Y-%m-%d")

    async def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {**data, "data": dict(data)}
        await _broadcast_ws(self.ws_hub, event_type, payload)

    # ------------------------------------------------------------------
    # Wardrobe Items CRUD
    # ------------------------------------------------------------------

    async def list_items(
        self,
        character_id: str,
        *,
        category: str | None = None,
        search: str | None = None,
        favorite_only: bool = False,
        include_archived: bool = False,
    ) -> list[dict[str, Any]]:
        clean_cat = category.strip() if isinstance(category, str) and category.strip() and category.strip() != "all" else None
        return await list_wardrobe_items(
            self.db,
            character_id,
            category=clean_cat,
            search=search,
            favorite_only=favorite_only,
            include_archived=include_archived,
        )

    async def get_item(self, item_id: str) -> dict[str, Any] | None:
        return await get_wardrobe_item(self.db, item_id)

    async def create_item(
        self,
        character_id: str,
        *,
        name: str,
        description: str,
        category: str = "outdoor",
        visual_tags: str = "",
        seasons: list[str] | None = None,
        weather_tags: list[str] | None = None,
        image_asset_id: str | None = None,
        image_etag: str | None = None,
        source: str = "user",
        source_message_id: int | None = None,
        is_favorite: bool = False,
    ) -> dict[str, Any]:
        item = await create_wardrobe_item(
            self.db,
            character_id,
            name=name,
            description=description,
            category=category,
            visual_tags=visual_tags,
            seasons=seasons,
            weather_tags=weather_tags,
            image_asset_id=image_asset_id,
            image_etag=image_etag,
            source=source,
            source_message_id=source_message_id,
            is_favorite=is_favorite,
        )
        await self._emit(
            "wardrobe.updated",
            {
                "action": "created",
                "character_id": character_id,
                "item_id": item["id"],
                "item": item,
            },
        )
        return item

    async def batch_create_items(
        self,
        character_id: str,
        items: list[dict[str, Any]],
        *,
        source: str = "ai",
    ) -> list[dict[str, Any]]:
        created = await batch_create_wardrobe_items(
            self.db,
            character_id,
            items,
            source=source,
        )
        if created:
            await self._emit(
                "wardrobe.updated",
                {
                    "action": "batch_created",
                    "character_id": character_id,
                    "count": len(created),
                    "item_ids": [it["id"] for it in created if isinstance(it, dict) and it.get("id")],
                },
            )
        return created

    async def update_item(
        self,
        item_id: str,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        updated = await update_wardrobe_item(self.db, self.settings, item_id, updates)
        char_id = str(updated.get("character_id") or "")
        await self._emit(
            "wardrobe.updated",
            {
                "action": "updated",
                "character_id": char_id,
                "item_id": updated["id"],
                "item": updated,
            },
        )
        if char_id:
            cur_outfit = await get_current_outfit(self.db, char_id)
            if cur_outfit and cur_outfit.get("wardrobe_item_id") == updated["id"]:
                await self._emit(
                    "outfit.updated",
                    {
                        "action": "item_updated",
                        "character_id": char_id,
                        "current_outfit": cur_outfit,
                    },
                )
        return updated

    async def delete_item(self, item_id: str) -> dict[str, Any]:
        existing = await get_wardrobe_item(self.db, item_id)
        char_id = str(existing.get("character_id") or "") if isinstance(existing, dict) else ""
        was_worn = False
        if char_id:
            before_outfit = await get_current_outfit(self.db, char_id)
            was_worn = bool(before_outfit and before_outfit.get("wardrobe_item_id") == item_id)

        result = await delete_wardrobe_item(self.db, self.settings, item_id)
        if not char_id and isinstance(result, dict):
            char_id = str(result.get("character_id") or "")

        await self._emit(
            "wardrobe.updated",
            {
                "action": "deleted",
                "character_id": char_id,
                "item_id": item_id,
            },
        )
        if char_id and was_worn:
            after_outfit = await get_current_outfit(self.db, char_id)
            await self._emit(
                "outfit.updated",
                {
                    "action": "item_deleted",
                    "character_id": char_id,
                    "current_outfit": after_outfit,
                },
            )
        return {
            "ok": True,
            "deleted": True,
            "id": item_id,
            **(result if isinstance(result, dict) else {}),
        }

    async def undo_gift_item(self, item_id: str) -> dict[str, Any]:
        existing = await get_wardrobe_item(self.db, item_id)
        char_id = str(existing.get("character_id") or "") if isinstance(existing, dict) else ""
        raw_res = await undo_gift_item(self.db, self.settings, item_id)

        if not char_id and isinstance(raw_res, dict):
            char_id = str(raw_res.get("character_id") or "")
        restored_outfit = (
            raw_res.get("restored_outfit")
            if isinstance(raw_res, dict) and "restored_outfit" in raw_res
            else (raw_res.get("current_outfit") if isinstance(raw_res, dict) else None)
        )
        if restored_outfit is None and char_id:
            restored_outfit = await get_current_outfit(self.db, char_id)

        await self._emit(
            "wardrobe.updated",
            {
                "action": "gift_undone",
                "character_id": char_id,
                "item_id": item_id,
                "deleted_item_id": item_id,
            },
        )
        if char_id:
            await self._emit(
                "outfit.updated",
                {
                    "action": "gift_undone",
                    "character_id": char_id,
                    "current_outfit": restored_outfit,
                },
            )
            await self._emit(
                "schedule.updated",
                {
                    "action": "outfit_restored",
                    "character_id": char_id,
                    "local_date": (
                        str(restored_outfit.get("local_date") or "")
                        if isinstance(restored_outfit, dict)
                        else await self._resolve_local_date()
                    ),
                },
            )

        return {
            "ok": bool(raw_res.get("ok", True)) if isinstance(raw_res, dict) else True,
            "undone": bool(raw_res.get("undone", True)) if isinstance(raw_res, dict) else True,
            "deleted_item_id": str(raw_res.get("deleted_item_id") or item_id) if isinstance(raw_res, dict) else item_id,
            "restored_outfit": restored_outfit,
        }

    # ------------------------------------------------------------------
    # Image Assets
    # ------------------------------------------------------------------

    def save_asset(self, raw_bytes: bytes, filename: str = "upload.png") -> dict[str, Any]:
        saved = save_wardrobe_asset(self.settings, raw_bytes, filename=filename)
        asset_id = str(saved.get("asset_id") or "")
        etag = saved.get("etag")
        url = saved.get("url") or build_wardrobe_asset_url(asset_id, etag)
        return {
            **saved,
            "asset_id": asset_id,
            "etag": etag,
            "url": url,
            "image_url": url,
        }

    def resolve_asset(self, asset_id: str) -> tuple[Path, str, str] | None:
        return resolve_wardrobe_asset(self.settings, asset_id)

    def load_asset(self, asset_id: str) -> tuple[bytes, str, str]:
        resolved = resolve_wardrobe_asset(self.settings, asset_id)
        if resolved is None:
            raise AppError(
                "ERR_ASSET_NOT_FOUND",
                f"衣橱图片资产不存在：{asset_id}",
                status_code=404,
                detail={"asset_id": asset_id},
            )
        path, media_type, etag = resolved
        try:
            raw = path.read_bytes()
        except OSError as exc:
            logger.error("Failed reading wardrobe asset %s: %s", asset_id, exc)
            raise AppError(
                "ERR_IMAGE_READ_FAILED",
                f"读取衣橱图片失败：{asset_id}",
                status_code=500,
            ) from exc
        clean = normalize_etag(etag).strip('"')
        http_etag = f'"{clean}"' if clean else '""'
        return raw, media_type, http_etag

    @staticmethod
    def etag_matches(if_none_match: str | None, etag: str) -> bool:
        return etag_matches(if_none_match, etag)

    # ------------------------------------------------------------------
    # AI: Vision Recognition, Starter Wardrobe & Chat Turn Processor
    # ------------------------------------------------------------------

    async def recognize_image(
        self,
        *,
        raw_bytes: bytes | None = None,
        mime: str | None = None,
        asset_id: str | None = None,
        hint_text: str = "",
        character_id: str | None = None,
        character_name: str = "",
    ) -> dict[str, Any]:
        resolved_char_name = (character_name or "").strip()
        if not resolved_char_name and character_id and character_id.strip():
            row = await self.db.fetchone(
                "SELECT name FROM characters WHERE id = ?",
                (character_id.strip(),),
            )
            if row is not None and row["name"]:
                resolved_char_name = str(row["name"])

        return await recognize_outfit_from_image(
            self.db,
            self.llm_client,
            self.settings,
            raw_bytes=raw_bytes,
            mime=mime,
            asset_id=asset_id,
            hint_text=hint_text,
            character_name=resolved_char_name,
        )

    async def generate_starter(self, character_id: str) -> list[dict[str, Any]]:
        return await generate_starter_wardrobe(self.db, self.llm_client, character_id)

    async def _resolve_clothing_english_tags(
        self,
        *,
        name: str,
        description: str,
        category: str,
        visual_tags: str,
        accessories_text: str = "",
        character_id: str | None = None,
    ) -> str:
        """Return clean English clothing tags; converts Chinese name/description when visual_tags is empty."""
        cleaned_vtags = normalize_prompt((visual_tags or "").replace("，", ", ").replace("、", ", "))
        if cleaned_vtags and _ASCII_LETTER_RE.search(cleaned_vtags):
            if accessories_text and accessories_text.strip():
                acc_hint = _fallback_clothing_tags_from_zh("", "", category, accessories_text)
                if acc_hint and acc_hint != _CATEGORY_FALLBACK_TAGS.get(category or "outdoor", ""):
                    return normalize_prompt(f"{cleaned_vtags}, {acc_hint}")
            return cleaned_vtags

        if self.llm_client is not None:
            sys_prompt = (
                "Convert the Chinese clothing item description into 6-14 concise English comma-separated "
                "garment visual tags (colors, fabric, cut, sleeves, skirt/pants, shoes, garment accessories).\n"
                "STRICT RULES: Output ONLY one clean English tag line. NO humans, NO face, NO hair, NO body, "
                "NO markdown, NO Chinese text."
            )
            user_text = f"服饰名：{name}\n分类：{category}\n描述：{description}"
            if accessories_text and accessories_text.strip():
                user_text += f"\n配饰：{accessories_text.strip()}"
            for purpose in ("schedule_revisor", "chat_main"):
                try:
                    res = await self.llm_client.complete(
                        purpose=purpose,
                        system_prompt=sys_prompt,
                        messages=[{"role": "user", "content": user_text}],
                        manifest={"task": "wardrobe_visual_tags_translate", "purpose": purpose, "character_id": character_id},
                        character_id=character_id,
                    )
                    raw = _THOUGHT_BLOCK_RE.sub("", str(getattr(res, "content", "") or "")).strip()
                    fence = _CODE_FENCE_RE.match(raw)
                    if fence:
                        raw = fence.group(1).strip()
                    raw = raw.replace("\n", ", ").replace("，", ", ").replace("、", ", ")
                    ascii_parts = [
                        p.strip(" .;:-\"'`")
                        for p in raw.split(",")
                        if p.strip() and _ASCII_LETTER_RE.search(p) and not any("\u4e00" <= c <= "\u9fff" for c in p)
                    ]
                    if ascii_parts:
                        return normalize_prompt(", ".join(ascii_parts))
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Wardrobe English tag translation via %s failed (%s); falling back",
                        purpose,
                        exc,
                    )

        return _fallback_clothing_tags_from_zh(name, description, category, accessories_text)

    async def generate_item_reference_image(
        self,
        item_id: str,
        *,
        backend_override: str | None = None,
        style: str = "item_display",
        image_gen_service: Any = None,
    ) -> dict[str, Any]:
        """Generate a reference image for a wardrobe item (default 5A pure item display) and save to wardrobe-assets/."""
        clean_style = (style or "item_display").strip() or "item_display"
        if clean_style not in WARDROBE_REF_STYLES:
            raise AppError(
                "ERR_INVALID_INPUT",
                f"不支持的服饰参考图风格：{clean_style}（可选：item_display / character_tryon）",
                status_code=400,
                detail={"style": clean_style, "allowed": list(WARDROBE_REF_STYLES)},
            )

        clean_backend = _validate_backend_override(backend_override)
        item = await get_wardrobe_item(self.db, item_id)
        if item is None:
            raise AppError("ERR_WARDROBE_ITEM_NOT_FOUND", f"衣橱服饰不存在：{item_id}", status_code=404)

        img_svc = image_gen_service or self.image_gen_service
        effective_backend, raw_cfg = await _resolve_and_check_backend(img_svc, clean_backend)

        char_id = str(item["character_id"])
        garment_tags = await self._resolve_clothing_english_tags(
            name=str(item.get("name") or ""),
            description=str(item.get("description") or ""),
            category=str(item.get("category") or "outdoor"),
            visual_tags=str(item.get("visual_tags") or ""),
            character_id=char_id,
        )

        reference_images: list[tuple[bytes, str]] | None = None
        negative_prompt: str | None = None

        if clean_style == "item_display":
            if effective_backend == "gpt_image":
                prompt_text = (
                    f"{_ITEM_DISPLAY_PREFIX}, {garment_tags}, "
                    "product photography of neatly laid-out clothing only, no model, no mannequin"
                )
            else:
                prompt_text = normalize_prompt(f"{_ITEM_DISPLAY_PREFIX}, {garment_tags}")
            base_neg = str(raw_cfg.get("negative_prompt") or "") if isinstance(raw_cfg, dict) else None
            negative_prompt = _merge_negative_prompt(base_neg, _ITEM_DISPLAY_NEGATIVE_EXTRA)
        else:
            char_row = await self.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
            row_keys = char_row.keys() if (char_row is not None and hasattr(char_row, "keys")) else ()
            appearance_tags = str(char_row["appearance_tags"] or "").strip() if "appearance_tags" in row_keys else ""
            ref_aid = str(char_row["ref_image_asset_id"] or "").strip() if "ref_image_asset_id" in row_keys else ""
            if ref_aid:
                resolved_ref = resolve_character_asset(self.settings, ref_aid)
                if resolved_ref is not None:
                    try:
                        reference_images = [(resolved_ref[0].read_bytes(), resolved_ref[1])]
                    except OSError as exc:
                        logger.warning("Failed reading character reference %s for tryon: %s", ref_aid, exc)
            parts = [
                "1girl, solo, standing, full body outfit showcase, clean neutral studio background, soft natural lighting, looking at viewer",
            ]
            if appearance_tags:
                parts.append(appearance_tags)
            parts.append(garment_tags)
            prompt_text = normalize_prompt(", ".join(parts))

        gen_res = await img_svc.generate_image(
            prompt_text,
            backend_override=clean_backend,
            negative_prompt=negative_prompt,
            character_id=char_id,
            kind="wardrobe_ref",
            reference_images=reference_images,
            allow_when_disabled=True,
        )
        generated_image_id, backend_used, prompt_used, inline_bytes, inline_mime = _extract_gen_result(
            gen_res,
            fallback_prompt=prompt_text,
            fallback_backend=effective_backend,
        )

        if inline_bytes:
            raw_bytes, mime = inline_bytes, (inline_mime or "image/png")
        else:
            raw_bytes, mime = await _read_generated_image_bytes(img_svc, self.settings, generated_image_id)

        ext = "jpg" if "jpeg" in mime else ("webp" if "webp" in mime else "png")
        saved = save_wardrobe_asset(self.settings, raw_bytes, filename=f"{generated_image_id or item_id}.{ext}")

        try:
            updated_item = await self.update_item(
                item_id,
                {"image_asset_id": saved["asset_id"], "image_etag": saved["etag"]},
            )
        except Exception:
            await gc_wardrobe_asset_if_unreferenced(self.db, self.settings, saved["asset_id"])
            raise

        return {
            "item": updated_item,
            "generated_image_id": generated_image_id,
            "backend_used": backend_used,
            "prompt_used": prompt_used,
        }

    async def generate_outfit_preview(
        self,
        character_id: str,
        *,
        backend_override: str | None = None,
        local_date: str | None = None,
        image_gen_service: Any = None,
    ) -> dict[str, Any]:
        """Generate a daily outfit preview portrait (with NAI character reference when available) and bind to current_outfit."""
        char_id = (character_id or "").strip()
        if not char_id:
            raise AppError("ERR_INVALID_INPUT", "character_id 不能为空", status_code=400)

        char_row = await self.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
        if char_row is None:
            raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)

        clean_backend = _validate_backend_override(backend_override)
        img_svc = image_gen_service or self.image_gen_service
        effective_backend, _raw_cfg = await _resolve_and_check_backend(img_svc, clean_backend)

        resolved_date = await self._resolve_local_date(local_date)
        cur_outfit = await get_current_outfit(self.db, char_id, local_date=resolved_date)
        if cur_outfit is None:
            cur_outfit = await get_current_outfit(self.db, char_id)
        if cur_outfit is None:
            raise AppError(
                "ERR_OUTFIT_NOT_FOUND",
                "当前角色暂无今日穿搭记录，请先选择或换上一套穿搭后再生成预览图",
                status_code=404,
                detail={"character_id": char_id, "local_date": resolved_date},
            )

        weather_text = await get_town_weather(self.db, local_date=cur_outfit.get("local_date") or resolved_date)
        row_keys = char_row.keys() if hasattr(char_row, "keys") else ()
        appearance_tags = str(char_row["appearance_tags"] or "").strip() if "appearance_tags" in row_keys else ""
        ref_aid = str(char_row["ref_image_asset_id"] or "").strip() if "ref_image_asset_id" in row_keys else ""

        reference_images: list[tuple[bytes, str]] | None = None
        if ref_aid:
            resolved_ref = resolve_character_asset(self.settings, ref_aid)
            if resolved_ref is not None:
                try:
                    reference_images = [(resolved_ref[0].read_bytes(), resolved_ref[1])]
                except OSError as exc:
                    logger.warning("Failed reading character reference %s for daily_outfit preview: %s", ref_aid, exc)
            else:
                logger.warning("Character %s ref_image_asset_id=%s missing on disk; proceeding without reference_images", char_id, ref_aid)

        garment_tags = await self._resolve_clothing_english_tags(
            name=str(cur_outfit.get("name") or ""),
            description=str(cur_outfit.get("description") or ""),
            category=str(cur_outfit.get("category") or "outdoor"),
            visual_tags=str(cur_outfit.get("visual_tags") or ""),
            accessories_text=str(cur_outfit.get("accessories_text") or ""),
            character_id=char_id,
        )
        weather_mood = _weather_to_english_mood(weather_text)

        parts = [
            "1girl, solo, standing, full body portrait, daily outfit lookbook, clean bright lifestyle backdrop, looking at viewer, gentle smile",
        ]
        if appearance_tags:
            parts.append(appearance_tags)
        if garment_tags:
            parts.append(garment_tags)
        parts.append(weather_mood)
        prompt_text = normalize_prompt(", ".join(parts))

        gen_res = await img_svc.generate_image(
            prompt_text,
            backend_override=clean_backend,
            character_id=char_id,
            kind="daily_outfit",
            reference_images=reference_images,
            allow_when_disabled=True,
        )
        generated_image_id, backend_used, prompt_used, inline_bytes, inline_mime = _extract_gen_result(
            gen_res,
            fallback_prompt=prompt_text,
            fallback_backend=effective_backend,
        )

        if inline_bytes:
            raw_bytes, mime = inline_bytes, (inline_mime or "image/png")
        else:
            raw_bytes, mime = await _read_generated_image_bytes(img_svc, self.settings, generated_image_id)

        ext = "jpg" if "jpeg" in mime else ("webp" if "webp" in mime else "png")
        saved = save_wardrobe_asset(self.settings, raw_bytes, filename=f"{generated_image_id or char_id}.{ext}")
        new_asset_id = str(saved["asset_id"])
        new_etag = str(saved["etag"])
        now_iso = utc_now_iso()
        old_asset_id: str | None = None

        try:
            async with self.db.write_transaction() as conn:
                async with conn.execute(
                    "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
                    (char_id,),
                ) as cur:
                    st_row = await cur.fetchone()
                base_outfit = parse_current_outfit_json(st_row["current_outfit_json"]) if st_row else None
                if base_outfit is None:
                    base_outfit = dict(cur_outfit)
                old_asset_id = str(base_outfit.get("image_asset_id") or "").strip() or None

                updated_outfit = {
                    "local_date": str(base_outfit.get("local_date") or resolved_date),
                    "wardrobe_item_id": base_outfit.get("wardrobe_item_id"),
                    "name": str(base_outfit.get("name") or ""),
                    "category": str(base_outfit.get("category") or "outdoor"),
                    "description": str(base_outfit.get("description") or ""),
                    "visual_tags": str(base_outfit.get("visual_tags") or ""),
                    "accessories_text": str(base_outfit.get("accessories_text") or ""),
                    "state_note": str(base_outfit.get("state_note") or ""),
                    "image_asset_id": new_asset_id,
                    "image_etag": new_etag,
                    "image_url": build_wardrobe_asset_url(new_asset_id, new_etag),
                    "source": str(base_outfit.get("source") or "daily_gen"),
                    "locked_by_user": bool(base_outfit.get("locked_by_user", False)),
                    "updated_at": now_iso,
                }
                payload_json = json.dumps(updated_outfit, ensure_ascii=False)
                upd = await conn.execute(
                    "UPDATE character_states SET current_outfit_json = ?, updated_at = ? WHERE character_id = ?",
                    (payload_json, now_iso, char_id),
                )
                if upd.rowcount == 0:
                    await conn.execute(
                        "INSERT INTO character_states (character_id, mood_updated_at, current_outfit_json, updated_at) VALUES (?, ?, ?, ?)",
                        (char_id, now_iso, payload_json, now_iso),
                    )
        except Exception:
            await gc_wardrobe_asset_if_unreferenced(self.db, self.settings, new_asset_id)
            raise

        if old_asset_id and old_asset_id != new_asset_id:
            await gc_wardrobe_asset_if_unreferenced(self.db, self.settings, old_asset_id)

        await self._emit(
            "outfit.updated",
            {
                "action": "preview_generated",
                "character_id": char_id,
                "local_date": updated_outfit["local_date"],
                "current_outfit": updated_outfit,
            },
        )
        return {
            "current_outfit": updated_outfit,
            "generated_image_id": generated_image_id,
            "backend_used": backend_used,
            "prompt_used": prompt_used,
        }

    async def process_chat_turn(
        self,
        *,
        room_key: str,
        room_char_ids: list[str],
        trigger_message_id: int | None,
        user_text: str,
        user_attachments: list[Any] | None = None,
        reply_items: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return await process_chat_outfit_turn(
            self.db,
            self.llm_client,
            self.settings,
            self.ws_hub,
            room_key=room_key,
            room_char_ids=room_char_ids,
            trigger_message_id=trigger_message_id,
            user_text=user_text,
            user_attachments=user_attachments,
            reply_items=reply_items,
        )

    # ------------------------------------------------------------------
    # Current Outfit, Wear, Lock, Logs & Weather
    # ------------------------------------------------------------------

    async def get_current_outfit(
        self,
        character_id: str,
        local_date: str | None = None,
    ) -> dict[str, Any] | None:
        resolved_date = await self._resolve_local_date(local_date)
        return await get_current_outfit(self.db, character_id, local_date=resolved_date)

    async def get_current_outfit_bundle(
        self,
        character_id: str,
        *,
        local_date: str | None = None,
        log_limit: int = 20,
    ) -> dict[str, Any]:
        resolved_date = await self._resolve_local_date(local_date)
        current_outfit = await get_current_outfit(self.db, character_id, local_date=resolved_date)
        weather = await get_town_weather(self.db, local_date=resolved_date)
        logs = await list_outfit_logs(self.db, character_id, limit=log_limit)
        return {
            "current_outfit": current_outfit,
            "weather": weather,
            "local_date": resolved_date,
            "logs": logs,
        }

    async def wear_outfit(
        self,
        character_id: str,
        *,
        wardrobe_item_id: str | None = None,
        name: str = "",
        description: str = "",
        category: str = "outdoor",
        visual_tags: str = "",
        accessories_text: str = "",
        state_note: str = "",
        image_asset_id: str | None = None,
        image_etag: str | None = None,
        source: str = "manual",
        locked_by_user: bool | None = None,
        trigger_message_id: int | None = None,
        local_date: str | None = None,
        hour: int | None = None,
    ) -> dict[str, Any]:
        resolved_date = await self._resolve_local_date(local_date)
        raw_res = await wear_outfit(
            self.db,
            character_id,
            wardrobe_item_id=wardrobe_item_id,
            name=name,
            description=description,
            category=category,
            visual_tags=visual_tags,
            accessories_text=accessories_text,
            state_note=state_note,
            image_asset_id=image_asset_id,
            image_etag=image_etag,
            source=source,
            locked_by_user=locked_by_user,
            trigger_message_id=trigger_message_id,
            local_date=resolved_date,
            hour=hour,
        )
        current_outfit, log = _unpack_wear_result(raw_res)
        weather = await get_town_weather(self.db, local_date=resolved_date)

        await self._emit(
            "outfit.updated",
            {
                "action": "worn",
                "character_id": character_id,
                "local_date": resolved_date,
                "source": source,
                "current_outfit": current_outfit,
            },
        )
        await self._emit(
            "schedule.updated",
            {
                "action": "outfit_updated",
                "character_id": character_id,
                "local_date": resolved_date,
                "daily_outfit": format_outfit_one_line(current_outfit),
            },
        )
        return {
            "current_outfit": current_outfit,
            "log": log,
            "weather": weather,
        }

    async def set_outfit_lock(
        self,
        character_id: str,
        locked: bool,
        local_date: str | None = None,
    ) -> dict[str, Any]:
        resolved_date = await self._resolve_local_date(local_date)
        raw_res = await set_outfit_lock(self.db, character_id, locked, local_date=resolved_date)
        if isinstance(raw_res, dict) and "current_outfit" in raw_res:
            current_outfit = raw_res.get("current_outfit")
        else:
            current_outfit = raw_res if isinstance(raw_res, dict) else None

        await self._emit(
            "outfit.updated",
            {
                "action": "lock_updated",
                "character_id": character_id,
                "local_date": resolved_date,
                "locked_by_user": bool(locked),
                "current_outfit": current_outfit,
            },
        )
        return {
            "current_outfit": current_outfit,
            "locked_by_user": bool(
                current_outfit.get("locked_by_user", locked) if isinstance(current_outfit, dict) else locked
            ),
        }

    async def list_outfit_logs(self, character_id: str, limit: int = 20) -> list[dict[str, Any]]:
        return await list_outfit_logs(self.db, character_id, limit=limit)

    async def get_town_weather(self, local_date: str | None = None) -> str:
        resolved_date = await self._resolve_local_date(local_date)
        return await get_town_weather(self.db, local_date=resolved_date)

    async def update_town_weather(
        self,
        weather: str,
        local_date: str | None = None,
    ) -> dict[str, Any]:
        resolved_date = await self._resolve_local_date(local_date)
        result = await update_town_weather(self.db, weather, local_date=resolved_date)
        saved_date = str(result.get("local_date") or resolved_date)
        saved_weather = str(result.get("weather") or weather)

        await self._emit(
            "schedule.updated",
            {
                "action": "weather_updated",
                "local_date": saved_date,
                "town_weather": saved_weather,
                "weather": saved_weather,
            },
        )
        await self._emit(
            "outfit.updated",
            {
                "action": "weather_updated",
                "local_date": saved_date,
                "weather": saved_weather,
            },
        )
        return {
            "local_date": saved_date,
            "weather": saved_weather,
        }

    # ------------------------------------------------------------------
    # Plan B Pending Gifts
    # ------------------------------------------------------------------

    async def list_pending_gifts(self, room_key: str | None = None) -> list[dict[str, Any]]:
        clean_room_key = room_key.strip() if isinstance(room_key, str) and room_key.strip() else None
        return await list_pending_gifts(self.db, room_key=clean_room_key)

    async def claim_pending_gift(
        self,
        pending_id: str,
        character_ids: list[str],
        *,
        wear_now: bool = False,
    ) -> dict[str, Any]:
        result = await claim_pending_gift(
            self.db,
            self.settings,
            pending_id,
            character_ids,
            wear_now=wear_now,
        )
        items = result.get("items") if isinstance(result, dict) and isinstance(result.get("items"), list) else []
        worn_ids = (
            result.get("worn_character_ids")
            if isinstance(result, dict) and isinstance(result.get("worn_character_ids"), list)
            else (list(character_ids) if wear_now else [])
        )
        room_key = str(result.get("room_key") or "") if isinstance(result, dict) else ""

        await self._emit(
            "wardrobe.updated",
            {
                "action": "pending_gift_claimed",
                "pending_id": pending_id,
                "room_key": room_key,
                "character_ids": [str(it.get("character_id")) for it in items if isinstance(it, dict) and it.get("character_id")]
                or list(character_ids),
                "worn_character_ids": worn_ids,
                "items": items,
            },
        )
        for cid in worn_ids:
            cur_outfit = await get_current_outfit(self.db, str(cid))
            await self._emit(
                "outfit.updated",
                {
                    "action": "pending_gift_worn",
                    "character_id": str(cid),
                    "room_key": room_key,
                    "source": "chat_gift",
                    "current_outfit": cur_outfit,
                },
            )
        return {
            "ok": True,
            "pending_id": pending_id,
            "items": items,
            "worn_character_ids": worn_ids,
        }

    async def dismiss_pending_gift(self, pending_id: str) -> dict[str, Any]:
        result = await dismiss_pending_gift(self.db, self.settings, pending_id)
        room_key = str(result.get("room_key") or "") if isinstance(result, dict) else ""
        await self._emit(
            "wardrobe.updated",
            {
                "action": "pending_gift_dismissed",
                "pending_id": pending_id,
                "room_key": room_key,
            },
        )
        return {
            "ok": True,
            "pending_id": pending_id,
            "status": str(result.get("status") or "dismissed") if isinstance(result, dict) else "dismissed",
        }

    # ------------------------------------------------------------------
    # Prompt & Schedule Integration Pass-Throughs (for Wave 2)
    # ------------------------------------------------------------------

    @staticmethod
    def format_outfit_one_line(outfit: dict[str, Any] | None, max_chars: int = 80) -> str:
        return format_outfit_one_line(outfit, max_chars=max_chars)

    @staticmethod
    def needs_wardrobe_prompt_context(user_text: str) -> bool:
        return needs_wardrobe_prompt_context(user_text)

    async def build_compact_wardrobe_catalog(self, character_id: str, limit: int = 12) -> str:
        return await build_compact_wardrobe_catalog(self.db, character_id, limit=limit)

    async def build_planner_wardrobe_brief(
        self,
        character_id: str,
        local_date: str | None = None,
        limit: int = 16,
    ) -> tuple[str, list[dict[str, Any]]]:
        resolved_date = await self._resolve_local_date(local_date)
        return await build_planner_wardrobe_brief(self.db, character_id, resolved_date, limit=limit)


__all__ = [
    "WARDROBE_ASSET_MAX_BYTES",
    "WardrobeService",
]
