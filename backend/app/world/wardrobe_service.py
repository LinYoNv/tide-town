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

from app.chat.timeline_service import detect_image_magic
from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.image_gen.types import (
    DEFAULT_MOSS_SIZE,
    DEFAULT_NEGATIVE_PROMPT,
    IMAGE_GEN_BACKENDS,
    MOSS_MAX_NEGATIVE_CHARS,
    ReferenceImageSpec,
    is_moss_4k_size,
    normalize_prompt,
)
from app.world.character_assets import resolve_character_asset
from app.world import free_dressing, wardrobe_store, weather_service
from app.world import wardrobe_ai as _wardrobe_ai_mod
from app.world.map_service import get_active_world_id
from app.world.wardrobe_ai import (
    _broadcast_ws,
    _unpack_wear_result,
)
from app.world.wardrobe_store import (
    WARDROBE_ASSET_MAX_BYTES,
    WARDROBE_CATEGORIES,
    WARDROBE_IMAGE_STYLES,
    batch_create_wardrobe_items,
    build_compact_wardrobe_catalog,
    build_planner_wardrobe_brief,
    build_wardrobe_asset_url,
    claim_pending_gift,
    compute_outfit_fingerprint,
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
    match_wardrobe_item_by_text,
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
_CHARACTER_TRYON_PREFIX_TEMPLATE = (
    "{subject}, solo, standing, full body, facing viewer, arms at sides, neutral expression, "
    "simple background, white background, clean studio background, soft even lighting"
)
_CHARACTER_TRYON_NEGATIVE_EXTRA = (
    "multiple views, character sheet, reference sheet, split screen, cluttered background, "
    "detailed background, scenery, sitting, kneeling, lying, crouching, dynamic pose, "
    "back view, from behind, profile, dramatic lighting, harsh shadows, cropped, cut off, "
    "upper body, portrait, close-up, holding object, prop"
)
_PERSONA_FEMALE_CUE_RE = re.compile(
    r"女孩|少女|女生|女性|女子|御姐|(?<![a-z0-9])(?:1girl|female|woman|girl)(?![a-z0-9])",
    re.IGNORECASE,
)
_PERSONA_MALE_CUE_RE = re.compile(
    r"男孩|少年|男生|男性|男子|大叔|青年男|(?<![a-z0-9])(?:1boy|male|man|boy)(?![a-z0-9])",
    re.IGNORECASE,
)
_TRYON_SUBJECT_BOILERPLATE_TAGS: frozenset[str] = frozenset(
    {
        "1girl",
        "1boy",
        "solo",
        "standing",
        "full body",
        "facing viewer",
        "looking at viewer",
        "simple background",
        "white background",
    }
)
_CLOTHING_TOKEN_RE = re.compile(
    r"\b(?:"
    r"dress|sundress|gown|lolita|maid|skirt|miniskirt|blouse|shirt|t-shirt|tee|hoodie|"
    r"sweater|cardigan|jacket|coat|trench|blazer|vest|suit|uniform|sailor|pajamas?|"
    r"nightgown|loungewear|hanfu|cheongsam|kimono|swimsuit|bikini|apron|pants|trousers|"
    r"jeans|shorts|leggings|tights|pantyhose|stockings|socks|shoes|boots|heels|loafers|"
    r"sneakers|slippers|sandals|scarf|cape|cloak|outfit|clothing|attire|costume|garment|"
    r"necktie|bowtie|gloves|corset|bodysuit|romper|overalls|tracksuit|camisole|pullover|"
    r"knitwear|sleeves?|collar|frills?|lace|ribbon|choker|hat|beret|cap|bag|handbag|backpack"
    r")\b",
    re.IGNORECASE,
)
_CLOTHING_OVERLAP_NOUNS: tuple[str, ...] = (
    "dress",
    "sundress",
    "gown",
    "lolita",
    "maid",
    "skirt",
    "blouse",
    "shirt",
    "hoodie",
    "sweater",
    "cardigan",
    "jacket",
    "coat",
    "trench",
    "blazer",
    "vest",
    "suit",
    "uniform",
    "sailor",
    "pajamas",
    "nightgown",
    "hanfu",
    "cheongsam",
    "kimono",
    "swimsuit",
    "bikini",
    "apron",
    "pants",
    "trousers",
    "jeans",
    "shorts",
    "leggings",
    "tights",
    "pantyhose",
    "stockings",
    "socks",
    "shoes",
    "boots",
    "heels",
    "loafers",
    "sneakers",
    "slippers",
    "scarf",
    "cape",
    "cloak",
    "gloves",
    "hat",
    "beret",
    "lace",
    "frills",
    "ribbon",
)
_PERSONA_DEFAULT_CLOTHING_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("哥特洛丽塔", ("gothic lolita dress", "lolita dress")),
    ("洛丽塔", ("lolita dress",)),
    ("女仆装", ("maid outfit", "maid apron")),
    ("女仆裙", ("maid dress", "maid apron")),
    ("水手服", ("sailor uniform",)),
    ("校服", ("school uniform",)),
    ("制服", ("school uniform",)),
    ("连帽卫衣", ("hoodie",)),
    ("卫衣", ("hoodie",)),
    ("毛衣", ("sweater",)),
    ("针织开衫", ("cardigan",)),
    ("开衫", ("cardigan",)),
    ("风衣", ("trench coat",)),
    ("大衣", ("coat",)),
    ("外套", ("jacket",)),
    ("西装", ("blazer", "suit")),
    ("连衣裙", ("dress",)),
    ("晚礼服", ("evening gown", "dress")),
    ("礼服", ("formal dress",)),
    ("百褶裙", ("pleated skirt",)),
    ("半身裙", ("skirt",)),
    ("短裙", ("mini skirt",)),
    ("长裙", ("long skirt",)),
    ("衬衫", ("collared shirt",)),
    ("衬衣", ("blouse",)),
    ("牛仔裤", ("denim jeans",)),
    ("长裤", ("trousers",)),
    ("短裤", ("shorts",)),
    ("睡衣", ("pajamas",)),
    ("睡裙", ("nightgown",)),
    ("家居服", ("loungewear",)),
    ("汉服", ("hanfu",)),
    ("旗袍", ("cheongsam",)),
    ("和服", ("kimono",)),
    ("黑丝", ("black pantyhose", "tights")),
    ("白丝", ("white tights", "pantyhose")),
    ("丝袜", ("pantyhose", "tights")),
    ("过膝袜", ("thigh-high socks",)),
    ("靴子", ("boots",)),
    ("短靴", ("ankle boots",)),
    ("乐福鞋", ("loafers",)),
    ("运动鞋", ("sneakers",)),
    ("高跟鞋", ("high heels",)),
    ("围巾", ("scarf",)),
    ("披风", ("cape",)),
    ("斗篷", ("cloak",)),
)
_BACKEND_UNCONFIGURED_MSG: dict[str, str] = {
    "gpt_image": "GPT Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
    "nai_native": "官方 / 中转 NAI 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
    "sta1n": "sta1n 渠道尚未配置 Token，请先在「模型与设置 → 生图引擎」配置后再试",
    "moss_image": "MOSS Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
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
            f"不支持的生图渠道：{cleaned}（可选：nai_native / sta1n / gpt_image / moss_image）",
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
        if effective == "moss_image":
            moss_cfg = raw_cfg.get("moss_image") or {}
            if not moss_cfg.get("api_key_enc"):
                raise AppError(
                    "ERR_IMAGE_GEN_NOT_CONFIGURED",
                    _BACKEND_UNCONFIGURED_MSG["moss_image"],
                    status_code=400,
                    detail={"backend": effective},
                )
            if not str(moss_cfg.get("base_url") or "").strip():
                raise AppError(
                    "ERR_IMAGE_GEN_NOT_CONFIGURED",
                    "请先在生图设置中填写 MOSS Image 接口地址 (Base URL)",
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


def _merge_negative_prompt_for_backend(
    effective_backend: str,
    raw_cfg: dict[str, Any] | None,
    extra_negative: str,
) -> str:
    """Merge backend-appropriate negative prompt without leaking NAI defaults into MOSS Image."""
    if effective_backend == "moss_image":
        moss_cfg = (
            raw_cfg.get("moss_image")
            if isinstance(raw_cfg, dict) and isinstance(raw_cfg.get("moss_image"), dict)
            else {}
        )
        base_moss_neg = str(moss_cfg.get("negative_prompt") or "").strip()
        combined = f"{base_moss_neg}, {extra_negative}" if base_moss_neg else extra_negative
        seen: set[str] = set()
        tokens: list[str] = []
        current_len = 0
        for part in combined.replace("，", ",").split(","):
            tok = part.strip()
            if not tok:
                continue
            low = tok.lower()
            if low in seen:
                continue
            addition = f", {tok}" if tokens else tok
            if current_len + len(addition) > MOSS_MAX_NEGATIVE_CHARS:
                logger.info(
                    "Bounded MOSS wardrobe negative_prompt to <=%d chars (skipped %r)",
                    MOSS_MAX_NEGATIVE_CHARS,
                    tok,
                )
                break
            seen.add(low)
            tokens.append(tok)
            current_len += len(addition)
        return ", ".join(tokens)

    base_neg = str(raw_cfg.get("negative_prompt") or "") if isinstance(raw_cfg, dict) else None
    return _merge_negative_prompt(base_neg, extra_negative)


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


def translate_outfit_to_visual_tags(
    *,
    name: str = "",
    description: str = "",
    category: str = "outdoor",
    accessories_text: str = "",
) -> str:
    """Fast 0ms Chinese-to-English clothing visual tag helper (returns empty string if no garment cue matches)."""
    combined = f"{name} {description} {accessories_text}".strip()
    if not combined:
        return ""
    matched: list[str] = []
    seen: set[str] = set()
    for zh, en in _ZH_CLOTHING_HINTS:
        if zh in combined and en not in seen:
            seen.add(en)
            matched.append(en)
        if len(matched) >= 12:
            break
    return ", ".join(matched)


def _infer_character_subject_tag(persona_text: str, appearance_tags: str) -> str:
    """Infer ``1boy`` vs ``1girl`` from appearance tags and persona text (defaults to ``1girl``)."""
    app_low = (appearance_tags or "").lower()
    if re.search(r"(?<![a-z0-9])1boy(?![a-z0-9])", app_low):
        return "1boy"
    if re.search(r"(?<![a-z0-9])1girl(?![a-z0-9])", app_low):
        return "1girl"
    combined = f"{appearance_tags or ''}\n{persona_text or ''}"
    has_female = bool(_PERSONA_FEMALE_CUE_RE.search(combined))
    has_male = bool(_PERSONA_MALE_CUE_RE.search(combined))
    if has_male and not has_female:
        return "1boy"
    return "1girl"


def _strip_clothing_from_appearance_tags(appearance_tags: str) -> tuple[str, list[str]]:
    """Split ``appearance_tags`` into ``(clean_permanent_body_tags, stripped_clothing_tags)``."""
    raw = (appearance_tags or "").replace("，", ", ").replace("、", ", ")
    if not raw.strip():
        return "", []
    body_tags: list[str] = []
    clothing_tags: list[str] = []
    seen_body: set[str] = set()
    seen_cloth: set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in _TRYON_SUBJECT_BOILERPLATE_TAGS:
            continue
        if _CLOTHING_TOKEN_RE.search(tok):
            if low not in seen_cloth:
                seen_cloth.add(low)
                clothing_tags.append(tok)
        else:
            if low not in seen_body:
                seen_body.add(low)
                body_tags.append(tok)
    return normalize_prompt(", ".join(body_tags)), clothing_tags


def _extract_default_clothing_negative_tags(
    persona_text: str,
    appearance_tags: str,
    new_garment_tags: str,
    *,
    stripped_appearance_clothing: list[str] | None = None,
) -> list[str]:
    """Collect default outfit suppression tags while safely excluding anything overlapping ``new_garment_tags``."""
    candidates: list[str] = []
    if stripped_appearance_clothing:
        candidates.extend(stripped_appearance_clothing)
    else:
        _, stripped = _strip_clothing_from_appearance_tags(appearance_tags)
        candidates.extend(stripped)

    persona_src = persona_text or ""
    for zh_cue, en_tags in _PERSONA_DEFAULT_CLOTHING_HINTS:
        if zh_cue in persona_src:
            candidates.extend(en_tags)

    new_low = (new_garment_tags or "").lower()
    protected_nouns: set[str] = {
        noun for noun in _CLOTHING_OVERLAP_NOUNS if re.search(rf"\b{re.escape(noun)}s?\b", new_low)
    }
    new_token_set: set[str] = {
        tok.strip().lower() for tok in new_low.split(",") if tok.strip()
    }

    safe_neg: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        cleaned = cand.strip()
        if not cleaned:
            continue
        low = cleaned.lower()
        if low in seen or low in new_token_set or low in new_low:
            continue
        if any(
            re.search(rf"\b{re.escape(noun)}s?\b", low)
            for noun in protected_nouns
        ):
            continue
        seen.add(low)
        safe_neg.append(cleaned)
        if len(safe_neg) >= 12:
            break
    return safe_neg


def _build_tryon_prompts(
    char_row: Any,
    garment_tags: str,
    base_negative: str | None,
    *,
    effective_backend: str = "nai_native",
    raw_cfg: dict[str, Any] | None = None,
    has_char_ref: bool = False,
    has_costume_ref: bool = False,
) -> tuple[str, str]:
    """Compose clean white-background full-body standing try-on positive & negative prompts."""
    row_keys = set(char_row.keys()) if (char_row is not None and hasattr(char_row, "keys")) else set()
    appearance_tags = str(char_row["appearance_tags"] or "").strip() if "appearance_tags" in row_keys else ""
    persona_text = str(char_row["persona_text"] or "") if "persona_text" in row_keys else ""

    subject_tag = _infer_character_subject_tag(persona_text, appearance_tags)
    clean_body_tags, stripped_clothing = _strip_clothing_from_appearance_tags(appearance_tags)
    default_cloth_neg = _extract_default_clothing_negative_tags(
        persona_text,
        appearance_tags,
        garment_tags,
        stripped_appearance_clothing=stripped_clothing,
    )

    extra_neg_parts = [_CHARACTER_TRYON_NEGATIVE_EXTRA]
    if default_cloth_neg:
        extra_neg_parts.extend(default_cloth_neg)

    if effective_backend == "moss_image":
        subject_desc = "a young man" if subject_tag == "1boy" else "a young woman"
        if has_char_ref and has_costume_ref:
            clauses = [
                "Full-body standing studio portrait of the character from image 1 wearing the exact outfit from image 2",
            ]
            if garment_tags:
                clauses.append(f"outfit details: {garment_tags}")
            if clean_body_tags:
                clauses.append(f"keeping the character's exact face, hair, and permanent traits ({clean_body_tags})")
        elif has_char_ref:
            clauses = [
                "Full-body standing studio portrait of the character from the reference image",
            ]
            if clean_body_tags:
                clauses.append(f"keeping the character's exact face, hair, and permanent traits ({clean_body_tags})")
            if garment_tags:
                clauses.append(f"wearing {garment_tags}")
        else:
            clauses = [f"Full-body standing studio portrait of {subject_desc}"]
            if clean_body_tags:
                clauses.append(f"permanent physical traits: {clean_body_tags}")
            if garment_tags:
                clauses.append(f"wearing {garment_tags}")
        clauses.append(
            "facing the viewer with arms naturally at sides and a calm neutral expression, "
            "clean plain white studio background, soft even studio lighting, single view, no props, no text, no watermark"
        )
        prompt_text = ", ".join(clauses)
        negative_prompt = _merge_negative_prompt_for_backend(
            "moss_image",
            raw_cfg,
            ", ".join(extra_neg_parts),
        )
        return prompt_text, negative_prompt

    parts: list[str] = [_CHARACTER_TRYON_PREFIX_TEMPLATE.format(subject=subject_tag)]
    if clean_body_tags:
        parts.append(clean_body_tags)
    if garment_tags:
        parts.append(garment_tags)
    prompt_text = normalize_prompt(", ".join(parts))

    negative_prompt = _merge_negative_prompt(base_negative, ", ".join(extra_neg_parts))
    return prompt_text, negative_prompt


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _inspect_moss_ref_policy(raw_cfg: dict[str, Any] | None) -> tuple[bool, dict[str, Any] | None]:
    """Inspect ``raw_cfg["moss_image"]`` to determine ``(enable_char_ref, single_ref_edit_lora)``.

    Returns:
        - ``enable_char_ref``: ``False`` when ``moss_image.enable_char_reference`` is disabled.
        - ``single_ref_edit_lora``: Active ``kind == "edit"`` LoRA requiring a single reference
          image (``max_references == 1`` or ``edit_format == "ai-toolkit"``), or ``None``.
          Always ``None`` at 4K output sizes (``> 2048x2048``) because ``MossImageProvider``
          automatically strips all edit LoRAs at 4K.
    """
    moss_cfg = (
        raw_cfg.get("moss_image")
        if isinstance(raw_cfg, dict) and isinstance(raw_cfg.get("moss_image"), dict)
        else {}
    )
    enable_char_ref = bool(moss_cfg.get("enable_char_reference", True))
    size_str = str(moss_cfg.get("size") or DEFAULT_MOSS_SIZE).strip() or DEFAULT_MOSS_SIZE
    is_4k = is_moss_4k_size(size_str)

    single_ref_edit_lora: dict[str, Any] | None = None
    raw_loras = moss_cfg.get("loras")
    if isinstance(raw_loras, list):
        for item in raw_loras:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "standard").strip().lower()
            if kind != "edit":
                continue
            if is_4k:
                logger.info(
                    "MOSS size=%s is 4K (>2048x2048); edit LoRA #%s will be filtered by provider so "
                    "multi-reference wardrobe tryon remains available",
                    size_str,
                    item.get("slot"),
                )
                break
            edit_fmt = str(item.get("edit_format") or "").strip().lower()
            raw_max_refs = item.get("max_references")
            max_refs: int | None = None
            if raw_max_refs is not None and not isinstance(raw_max_refs, bool):
                try:
                    max_refs = int(raw_max_refs)
                except (TypeError, ValueError):
                    max_refs = None
            if edit_fmt == "ai-toolkit" or max_refs == 1:
                single_ref_edit_lora = item
            # MossImageProvider activates at most the first configured edit LoRA.
            break
    return enable_char_ref, single_ref_edit_lora


def _is_effective_nai_v5(effective_backend: str, raw_cfg: dict[str, Any] | None) -> bool:
    """Return True when the effective image generation target is NovelAI native V5."""
    if effective_backend != "nai_native" or not isinstance(raw_cfg, dict):
        return False
    nai_sec = raw_cfg.get("nai_native")
    model_name = str(nai_sec.get("model") or "").strip() if isinstance(nai_sec, dict) else ""
    if bool(raw_cfg.get("enable_artist_slots", False)):
        active_slot_id = str(raw_cfg.get("active_artist_slot") or "").strip()
        slots = raw_cfg.get("artist_slots")
        if isinstance(slots, list) and active_slot_id:
            for slot in slots:
                if isinstance(slot, dict) and str(slot.get("id") or "").strip() == active_slot_id:
                    slot_model = str(slot.get("model") or "").strip()
                    if slot_model:
                        model_name = slot_model
                    break
    return "nai-diffusion-5" in model_name.lower()


def _extract_tryon_ref_meta(
    gen_res: Any,
    *,
    used_costume_reference: bool,
    requested_specs: list[ReferenceImageSpec],
) -> dict[str, Any]:
    src = gen_res if isinstance(gen_res, dict) else {}
    nested_meta = src.get("meta") if isinstance(src.get("meta"), dict) else {}

    def _pick(key: str, default: Any = None) -> Any:
        if key in src and src[key] is not None:
            return src[key]
        if key in nested_meta and nested_meta[key] is not None:
            return nested_meta[key]
        if hasattr(gen_res, key):
            val = getattr(gen_res, key)
            if val is not None:
                return val
        return default

    return {
        "used_costume_reference": bool(used_costume_reference),
        "requested_roles": [spec.role for spec in requested_specs],
        "requested_sources": [spec.source_tag for spec in requested_specs if spec.source_tag],
        "char_reference_used": _pick("char_reference_used"),
        "char_reference_mode": _pick("char_reference_mode"),
        "char_reference_degraded": bool(_pick("char_reference_degraded", False)),
        "char_reference_degrade_reason": _pick("char_reference_degrade_reason"),
        "char_ref_roles": _pick("char_ref_roles", []),
        "char_ref_sources": _pick("char_ref_sources", []),
        "v5_caption_degraded": bool(_pick("v5_caption_degraded", False)),
    }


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
        image_style: str = "",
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
            image_style=image_style,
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

        return await _wardrobe_ai_mod.recognize_outfit_from_image(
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
        return await _wardrobe_ai_mod.generate_starter_wardrobe(self.db, self.llm_client, character_id)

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
        style: str | None = None,
        image_gen_service: Any = None,
    ) -> dict[str, Any]:
        """Generate a reference image for a wardrobe item and save to wardrobe-assets/.

        Defaults to ``character_tryon`` (clean white-background full-body standing portrait)
        for all non-accessory outfits, and ``item_display`` for ``accessory`` items.
        """
        clean_backend = _validate_backend_override(backend_override)
        item = await get_wardrobe_item(self.db, item_id)
        if item is None:
            raise AppError("ERR_WARDROBE_ITEM_NOT_FOUND", f"衣橱服饰不存在：{item_id}", status_code=404)

        item_category = str(item.get("category") or "outdoor")
        if style is None or not str(style).strip():
            clean_style = "item_display" if item_category == "accessory" else "character_tryon"
        else:
            clean_style = str(style).strip()
        if clean_style not in WARDROBE_REF_STYLES:
            raise AppError(
                "ERR_INVALID_INPUT",
                f"不支持的服饰参考图风格：{clean_style}（可选：item_display / character_tryon）",
                status_code=400,
                detail={"style": clean_style, "allowed": list(WARDROBE_REF_STYLES)},
            )

        img_svc = image_gen_service or self.image_gen_service
        effective_backend, raw_cfg = await _resolve_and_check_backend(img_svc, clean_backend)

        char_id = str(item["character_id"])
        garment_tags = await self._resolve_clothing_english_tags(
            name=str(item.get("name") or ""),
            description=str(item.get("description") or ""),
            category=item_category,
            visual_tags=str(item.get("visual_tags") or ""),
            character_id=char_id,
        )

        reference_images: list[tuple[bytes, str]] | None = None
        reference_specs: list[ReferenceImageSpec] | None = None
        negative_prompt: str | None = None
        base_neg = str(raw_cfg.get("negative_prompt") or "") if isinstance(raw_cfg, dict) else None

        if clean_style == "item_display":
            if effective_backend == "moss_image":
                prompt_text = (
                    f"Product photography of neatly laid-out clothing only ({garment_tags}), "
                    "flat lay outfit display on a clean warm off-white studio background, "
                    "soft natural even lighting, high fabric detail, centered composition, "
                    "no model, no mannequin, no people, no humans, no text, no watermark"
                )
            elif effective_backend == "gpt_image":
                prompt_text = (
                    f"{_ITEM_DISPLAY_PREFIX}, {garment_tags}, "
                    "product photography of neatly laid-out clothing only, no model, no mannequin"
                )
            else:
                prompt_text = normalize_prompt(f"{_ITEM_DISPLAY_PREFIX}, {garment_tags}")
            negative_prompt = _merge_negative_prompt_for_backend(
                effective_backend,
                raw_cfg,
                _ITEM_DISPLAY_NEGATIVE_EXTRA,
            )
        else:
            char_row = await self.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
            row_keys = set(char_row.keys()) if (char_row is not None and hasattr(char_row, "keys")) else set()
            ref_aid = str(char_row["ref_image_asset_id"] or "").strip() if "ref_image_asset_id" in row_keys else ""
            moss_char_ref_enabled = True
            if effective_backend == "moss_image":
                moss_char_ref_enabled, _ = _inspect_moss_ref_policy(raw_cfg)
            if effective_backend == "moss_image" and not moss_char_ref_enabled:
                logger.info(
                    "MOSS enable_char_reference=False for char=%s; using text-only item character_tryon prompt",
                    char_id,
                )
            elif ref_aid:
                resolved_ref = resolve_character_asset(self.settings, ref_aid)
                if resolved_ref is not None:
                    try:
                        ref_bytes = resolved_ref[0].read_bytes()
                        ref_mime = resolved_ref[1]
                        reference_images = [(ref_bytes, ref_mime)]
                        reference_specs = [
                            ReferenceImageSpec(
                                image_bytes=ref_bytes,
                                role="character",
                                strength=0.80,
                                fidelity=0.58,
                                source_tag="character_default",
                                mime=ref_mime,
                            )
                        ]
                    except OSError as exc:
                        logger.warning("Failed reading character reference %s for tryon: %s", ref_aid, exc)
                else:
                    logger.warning(
                        "Character %s ref_image_asset_id=%s missing on disk; degrading wardrobe tryon to text-to-image",
                        char_id,
                        ref_aid,
                    )
            elif effective_backend == "moss_image":
                logger.info(
                    "Character %s has no ref_image_asset_id; gracefully degrading MOSS item character_tryon to text-to-image",
                    char_id,
                )
            prompt_text, negative_prompt = _build_tryon_prompts(
                char_row,
                garment_tags,
                base_neg,
                effective_backend=effective_backend,
                raw_cfg=raw_cfg,
                has_char_ref=bool(reference_images),
                has_costume_ref=False,
            )

        gen_kwargs: dict[str, Any] = {
            "backend_override": clean_backend,
            "negative_prompt": negative_prompt,
            "character_id": char_id,
            "kind": "wardrobe_ref",
            "reference_images": reference_images,
            "allow_when_disabled": True,
        }
        if reference_specs is not None and _accepts_kwarg(img_svc.generate_image, "reference_specs"):
            gen_kwargs["reference_specs"] = reference_specs

        gen_res = await img_svc.generate_image(prompt_text, **gen_kwargs)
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
                {
                    "image_asset_id": saved["asset_id"],
                    "image_etag": saved["etag"],
                    "image_style": clean_style,
                },
            )
        except Exception:
            await gc_wardrobe_asset_if_unreferenced(self.db, self.settings, saved["asset_id"])
            raise

        return {
            "item": updated_item,
            "image_style": clean_style,
            "generated_image_id": generated_image_id,
            "backend_used": backend_used,
            "prompt_used": prompt_used,
        }

    async def generate_tryon(
        self,
        character_id: str,
        *,
        source_image_asset_id: str | None = None,
        source_image_bytes: bytes | None = None,
        source_image_mime: str | None = None,
        item_id: str | None = None,
        name: str = "",
        description: str = "",
        visual_tags: str = "",
        category: str | None = None,
        auto_recognize: bool = True,
        backend_override: str | None = None,
        image_gen_service: Any = None,
    ) -> dict[str, Any]:
        """Generate a clean white-background full-body standing try-on portrait (``character_tryon``).

        Supports both modal preview mode (``item_id is None``) and direct item update mode
        (``item_id`` provided). When an uploaded garment reference image is supplied, optionally
        auto-recognizes empty form metadata and uses NAI V5 ``[character, costume]`` dual specs.
        """
        char_id = (character_id or "").strip()
        if not char_id:
            raise AppError("ERR_INVALID_INPUT", "character_id 不能为空", status_code=400)

        char_row = await self.db.fetchone("SELECT * FROM characters WHERE id = ?", (char_id,))
        if char_row is None:
            raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{char_id}", status_code=404)

        clean_item_id = item_id.strip() if isinstance(item_id, str) and item_id.strip() else None
        existing_item: dict[str, Any] | None = None
        if clean_item_id:
            existing_item = await get_wardrobe_item(self.db, clean_item_id)
            if existing_item is None:
                raise AppError("ERR_WARDROBE_ITEM_NOT_FOUND", f"衣橱服饰不存在：{clean_item_id}", status_code=404)
            if str(existing_item.get("character_id") or "") != char_id:
                raise AppError(
                    "ERR_WARDROBE_ITEM_FORBIDDEN",
                    "禁止跨角色为其他角色的服饰生成上身定妆照",
                    status_code=400,
                    detail={"item_id": clean_item_id, "character_id": char_id},
                )

        explicit_category = category.strip() if isinstance(category, str) and category.strip() else None
        eff_category = explicit_category or (
            str(existing_item.get("category") or "outdoor") if existing_item is not None else "outdoor"
        )
        if eff_category not in WARDROBE_CATEGORIES:
            raise AppError(
                "ERR_INVALID_CATEGORY",
                f"非法服饰分类：{eff_category!r}",
                status_code=400,
                detail={"category": eff_category, "allowed": list(WARDROBE_CATEGORIES)},
            )
        if eff_category == "accessory":
            raise AppError(
                "ERR_INVALID_INPUT",
                "配饰分类不支持生成角色上身定妆照，请改用单品参考图生成",
                status_code=400,
                detail={"category": eff_category},
            )

        clean_backend = _validate_backend_override(backend_override)
        img_svc = image_gen_service or self.image_gen_service
        effective_backend, raw_cfg = await _resolve_and_check_backend(img_svc, clean_backend)

        # Require character main reference image BEFORE spending any vision/image-gen tokens
        # (MOSS Image gracefully degrades to pure text-to-image when character ref is absent)
        row_keys = set(char_row.keys()) if hasattr(char_row, "keys") else set()
        ref_aid = str(char_row["ref_image_asset_id"] or "").strip() if "ref_image_asset_id" in row_keys else ""
        resolved_char_ref = resolve_character_asset(self.settings, ref_aid) if ref_aid else None
        char_ref_bytes: bytes | None = None
        char_ref_mime = "image/png"
        if resolved_char_ref is None:
            if effective_backend == "moss_image":
                logger.info(
                    "Character %s has no ref_image_asset_id; gracefully degrading MOSS character_tryon to pure text-to-image",
                    char_id,
                )
            else:
                raise AppError(
                    "ERR_CHARACTER_REF_REQUIRED",
                    "请先在角色页上传或生成角色主立绘参考图",
                    status_code=400,
                    detail={"character_id": char_id},
                )
        else:
            try:
                char_ref_bytes = resolved_char_ref[0].read_bytes()
                char_ref_mime = resolved_char_ref[1]
            except OSError as exc:
                logger.error("Failed reading character reference %s for tryon: %s", ref_aid, exc)
                raise AppError(
                    "ERR_IMAGE_READ_FAILED",
                    "读取角色主立绘参考图失败，请重新上传角色参考图后再试",
                    status_code=500,
                ) from exc

        # Resolve optional uploaded garment reference image bytes
        clean_source_asset_id = (
            source_image_asset_id.strip()
            if isinstance(source_image_asset_id, str) and source_image_asset_id.strip()
            else None
        )
        source_bytes: bytes | None = None
        source_mime = "image/png"
        effective_source_asset_id: str | None = None
        if source_image_bytes is not None:
            if not source_image_bytes:
                raise AppError("ERR_INVALID_IMAGE", "上传的服饰参考图为空", status_code=400)
            if len(source_image_bytes) > WARDROBE_ASSET_MAX_BYTES:
                raise AppError(
                    "ERR_INVALID_IMAGE",
                    f"图片体积超过上限（最大 {WARDROBE_ASSET_MAX_BYTES // (1024 * 1024)} MB）",
                    status_code=400,
                )
            detected = detect_image_magic(source_image_bytes)
            if detected is None:
                raise AppError(
                    "ERR_INVALID_IMAGE",
                    "不支持的图片格式或文件已损坏（仅支持 PNG/JPEG/WEBP/GIF）",
                    status_code=400,
                )
            source_bytes = bytes(source_image_bytes)
            # Always trust magic-byte MIME truth over client-declared Content-Type
            # (e.g. generic application/octet-stream or spoofed headers).
            source_mime = detected[0]
            if source_image_mime and source_image_mime.strip().lower() != source_mime:
                logger.debug(
                    "Overrode client-declared tryon source MIME %r with magic-detected %r",
                    source_image_mime,
                    source_mime,
                )
        elif clean_source_asset_id:
            owner_rows = await self.db.fetchall(
                "SELECT DISTINCT character_id FROM wardrobe_items WHERE image_asset_id = ?",
                (clean_source_asset_id,),
            )
            owner_char_ids = {
                str(r["character_id"]).strip()
                for r in owner_rows
                if r["character_id"] is not None and str(r["character_id"]).strip()
            }
            if owner_char_ids and char_id not in owner_char_ids:
                logger.warning(
                    "Blocked cross-character wardrobe source_image_asset_id=%s access by char=%s (owners=%s)",
                    clean_source_asset_id,
                    char_id,
                    sorted(owner_char_ids),
                )
                raise AppError(
                    code="ERR_WARDROBE_ITEM_FORBIDDEN",
                    message="无权引用其他角色的衣橱素材",
                    status_code=403,
                    detail={"source_image_asset_id": clean_source_asset_id, "character_id": char_id},
                )
            resolved_src = resolve_wardrobe_asset(self.settings, clean_source_asset_id)
            if resolved_src is None:
                raise AppError(
                    "ERR_ASSET_NOT_FOUND",
                    f"上传的服饰参考图资产不存在：{clean_source_asset_id}",
                    status_code=404,
                    detail={"source_image_asset_id": clean_source_asset_id},
                )
            try:
                source_bytes = resolved_src[0].read_bytes()
                detected_src = detect_image_magic(source_bytes)
                source_mime = detected_src[0] if detected_src is not None else resolved_src[1]
            except OSError as exc:
                logger.error("Failed reading source wardrobe asset %s: %s", clean_source_asset_id, exc)
                raise AppError("ERR_IMAGE_READ_FAILED", "读取上传的服饰参考图失败", status_code=500) from exc
            effective_source_asset_id = clean_source_asset_id

        eff_name = (name or "").strip() or (
            str(existing_item.get("name") or "").strip() if existing_item is not None else ""
        )
        eff_desc = (description or "").strip() or (
            str(existing_item.get("description") or "").strip() if existing_item is not None else ""
        )
        eff_vtags = (visual_tags or "").strip() or (
            str(existing_item.get("visual_tags") or "").strip() if existing_item is not None else ""
        )

        # Auto-recognize uploaded garment photo when metadata fields are missing
        recognized: dict[str, Any] | None = None
        needs_auto_rec = bool(
            source_bytes is not None
            and auto_recognize
            and (not eff_vtags or not eff_name or not eff_desc)
        )
        if needs_auto_rec:
            has_user_text = bool(eff_name or eff_desc or eff_vtags)
            try:
                rec = await self.recognize_image(
                    raw_bytes=source_bytes,
                    mime=source_mime,
                    asset_id=effective_source_asset_id,
                    hint_text=eff_name or eff_desc,
                    character_id=char_id,
                    character_name=str(char_row["name"] or ""),
                )
                recognized = {
                    "is_clothing": bool(rec.get("is_clothing", True)),
                    "name": str(rec.get("name") or ""),
                    "category": str(rec.get("category") or "outdoor"),
                    "description": str(rec.get("description") or ""),
                    "visual_tags": str(rec.get("visual_tags") or ""),
                    "seasons": list(rec.get("seasons") or []),
                    "weather_tags": list(rec.get("weather_tags") or []),
                }
                if recognized["is_clothing"]:
                    if not eff_name and recognized["name"]:
                        eff_name = recognized["name"]
                    if not eff_desc and recognized["description"]:
                        eff_desc = recognized["description"]
                    if not eff_vtags and recognized["visual_tags"]:
                        eff_vtags = recognized["visual_tags"]
                    if (
                        explicit_category is None
                        and existing_item is None
                        and recognized["category"] in WARDROBE_CATEGORIES
                        and recognized["category"] != "accessory"
                    ):
                        eff_category = recognized["category"]
                elif not has_user_text:
                    raise AppError(
                        "ERR_NOT_CLOTHING_IMAGE",
                        "识图判断上传图片似乎不是服饰，请补充服饰描述或更换服饰参考图后再试",
                        status_code=400,
                        detail={"recognized": recognized},
                    )
            except AppError:
                if not has_user_text:
                    raise
                logger.warning(
                    "generate_tryon auto_recognize failed for char=%s; continuing with user-supplied outfit text",
                    char_id,
                )
            except Exception as exc:  # noqa: BLE001
                if not has_user_text:
                    raise AppError(
                        "ERR_VISION_FAILED",
                        f"服饰参考图自动识别失败：{exc}",
                        status_code=502,
                    ) from exc
                logger.warning(
                    "generate_tryon auto_recognize raised %s for char=%s; continuing with user-supplied outfit text",
                    exc,
                    char_id,
                )

        if source_bytes is None and not (eff_name or eff_desc or eff_vtags):
            raise AppError(
                "ERR_INVALID_INPUT",
                "请先上传服饰参考图，或填写服饰名称、中文描述或英文标签后再生成上身图",
                status_code=400,
            )

        garment_tags = await self._resolve_clothing_english_tags(
            name=eff_name,
            description=eff_desc,
            category=eff_category,
            visual_tags=eff_vtags,
            character_id=char_id,
        )
        # Build model-aware ReferenceImageSpec list strictly aligned with what will actually be uploaded:
        # - MOSS with enable_char_reference=False -> text-only tryon (0 refs, no image 1/2 wording)
        # - MOSS with single-ref edit LoRA (max_references==1 or edit_format=="ai-toolkit") ->
        #   primary character ref only (1 ref, outfit described in text, no "image 2" wording)
        # - NAI V5 or MOSS (multi-ref allowed) + char ref + uploaded garment image -> [character, costume]
        # - Character ref only -> [character]
        # - MOSS without character ref -> graceful text-to-image fallback
        moss_enable_char_ref = True
        moss_single_ref_edit_lora: dict[str, Any] | None = None
        if effective_backend == "moss_image":
            moss_enable_char_ref, moss_single_ref_edit_lora = _inspect_moss_ref_policy(raw_cfg)

        effective_char_ref_bytes = char_ref_bytes
        if effective_backend == "moss_image" and not moss_enable_char_ref:
            logger.info(
                "MOSS enable_char_reference=False for char=%s; using text-only tryon prompt without reference images",
                char_id,
            )
            effective_char_ref_bytes = None

        allow_moss_costume_ref = (
            effective_backend == "moss_image"
            and moss_enable_char_ref
            and moss_single_ref_edit_lora is None
        )
        if (
            effective_backend == "moss_image"
            and effective_char_ref_bytes is not None
            and source_bytes is not None
            and moss_single_ref_edit_lora is not None
        ):
            logger.info(
                "MOSS single-reference edit LoRA #%s (edit_format=%r, max_references=%r) active for char=%s; "
                "sending primary character reference only and describing outfit in text",
                moss_single_ref_edit_lora.get("slot"),
                moss_single_ref_edit_lora.get("edit_format"),
                moss_single_ref_edit_lora.get("max_references"),
                char_id,
            )

        use_costume_pair = bool(
            effective_char_ref_bytes is not None
            and source_bytes is not None
            and (_is_effective_nai_v5(effective_backend, raw_cfg) or allow_moss_costume_ref)
        )
        base_neg = str(raw_cfg.get("negative_prompt") or "") if isinstance(raw_cfg, dict) else None
        prompt_text, negative_prompt = _build_tryon_prompts(
            char_row,
            garment_tags,
            base_neg,
            effective_backend=effective_backend,
            raw_cfg=raw_cfg,
            has_char_ref=effective_char_ref_bytes is not None,
            has_costume_ref=use_costume_pair,
        )

        reference_specs: list[ReferenceImageSpec]
        reference_images: list[tuple[bytes, str]] | None
        if effective_char_ref_bytes is None:
            reference_specs = []
            reference_images = None
        elif use_costume_pair and source_bytes is not None:
            reference_specs = [
                ReferenceImageSpec(
                    image_bytes=effective_char_ref_bytes,
                    role="character",
                    strength=0.88,
                    fidelity=0.58,
                    source_tag="character_default",
                    mime=char_ref_mime,
                ),
                ReferenceImageSpec(
                    image_bytes=source_bytes,
                    role="costume",
                    strength=0.55,
                    fidelity=None,
                    source_tag="uploaded_costume",
                    mime=source_mime,
                ),
            ]
            reference_images = [(effective_char_ref_bytes, char_ref_mime), (source_bytes, source_mime)]
        else:
            reference_specs = [
                ReferenceImageSpec(
                    image_bytes=effective_char_ref_bytes,
                    role="character",
                    strength=0.80,
                    fidelity=0.58,
                    source_tag="character_default",
                    mime=char_ref_mime,
                )
            ]
            reference_images = [(effective_char_ref_bytes, char_ref_mime)]

        gen_kwargs: dict[str, Any] = {
            "backend_override": clean_backend,
            "negative_prompt": negative_prompt,
            "character_id": char_id,
            "kind": "wardrobe_ref",
            "reference_images": reference_images,
            "allow_when_disabled": True,
        }
        if reference_specs and _accepts_kwarg(img_svc.generate_image, "reference_specs"):
            gen_kwargs["reference_specs"] = reference_specs

        gen_res = await img_svc.generate_image(prompt_text, **gen_kwargs)
        generated_image_id, backend_used, prompt_used, inline_bytes, inline_mime = _extract_gen_result(
            gen_res,
            fallback_prompt=prompt_text,
            fallback_backend=effective_backend,
        )

        if inline_bytes:
            out_bytes, out_mime = inline_bytes, (inline_mime or "image/png")
        else:
            out_bytes, out_mime = await _read_generated_image_bytes(img_svc, self.settings, generated_image_id)

        ext = "jpg" if "jpeg" in out_mime else ("webp" if "webp" in out_mime else "png")
        saved = save_wardrobe_asset(
            self.settings,
            out_bytes,
            filename=f"{generated_image_id or clean_item_id or char_id}_tryon.{ext}",
        )
        new_asset_id = str(saved["asset_id"])
        new_etag = str(saved["etag"])
        new_url = str(saved.get("url") or build_wardrobe_asset_url(new_asset_id, new_etag) or "")
        ref_meta = _extract_tryon_ref_meta(
            gen_res,
            used_costume_reference=use_costume_pair,
            requested_specs=reference_specs,
        )

        updated_item: dict[str, Any] | None = None
        if clean_item_id:
            try:
                updated_item = await self.update_item(
                    clean_item_id,
                    {
                        "image_asset_id": new_asset_id,
                        "image_etag": new_etag,
                        "image_style": "character_tryon",
                    },
                )
            except Exception:
                await gc_wardrobe_asset_if_unreferenced(self.db, self.settings, new_asset_id)
                raise

        return {
            "item": updated_item,
            "image_asset_id": new_asset_id,
            "image_etag": new_etag,
            "image_url": new_url,
            "image_style": "character_tryon",
            "generated_image_id": generated_image_id,
            "backend_used": backend_used,
            "prompt_used": prompt_used,
            "recognized": recognized,
            "ref_meta": ref_meta,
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

        weather = await weather_service.get_effective_weather_view(self.db)
        weather_text = weather.get("text") or await get_town_weather(self.db, local_date=resolved_date)
        row_keys = char_row.keys() if hasattr(char_row, "keys") else ()
        appearance_tags = str(char_row["appearance_tags"] or "").strip() if "appearance_tags" in row_keys else ""
        ref_aid = str(char_row["ref_image_asset_id"] or "").strip() if "ref_image_asset_id" in row_keys else ""

        reference_images: list[tuple[bytes, str]] | None = None
        reference_specs: list[ReferenceImageSpec] | None = None
        moss_preview_char_ref_enabled = True
        if effective_backend == "moss_image":
            moss_preview_char_ref_enabled, _ = _inspect_moss_ref_policy(_raw_cfg)
        if effective_backend == "moss_image" and not moss_preview_char_ref_enabled:
            logger.info(
                "MOSS enable_char_reference=False for char=%s; generating daily_outfit preview without reference image",
                char_id,
            )
        elif ref_aid:
            resolved_ref = resolve_character_asset(self.settings, ref_aid)
            if resolved_ref is not None:
                try:
                    ref_bytes = resolved_ref[0].read_bytes()
                    ref_mime = resolved_ref[1]
                    reference_images = [(ref_bytes, ref_mime)]
                    reference_specs = [
                        ReferenceImageSpec(
                            image_bytes=ref_bytes,
                            role="character",
                            source_tag="character_default",
                            mime=ref_mime,
                        )
                    ]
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
        weather_mood = (
            "nighttime, soft ambient lighting, no sunlight"
            if weather.get("is_day") is False else _weather_to_english_mood(weather_text)
        )

        if effective_backend == "moss_image":
            persona_text = str(char_row["persona_text"] or "") if "persona_text" in row_keys else ""
            subject_tag = _infer_character_subject_tag(persona_text, appearance_tags)
            subject_desc = "a young man" if subject_tag == "1boy" else "a young woman"
            clean_body_tags, _ = _strip_clothing_from_appearance_tags(appearance_tags)
            lead = (
                "Full-body standing daily outfit lookbook portrait of the character from the reference image"
                if reference_images
                else f"Full-body standing daily outfit lookbook portrait of {subject_desc}"
            )
            clauses = [lead]
            if clean_body_tags:
                clauses.append(f"keeping permanent physical traits ({clean_body_tags})")
            if garment_tags:
                clauses.append(f"wearing {garment_tags}")
            clauses.append(
                f"looking at the viewer with a gentle natural smile, clean bright lifestyle backdrop, "
                f"{weather_mood}, no text, no watermark"
            )
            prompt_text = ", ".join(clauses)
        else:
            parts = [
                "1girl, solo, standing, full body portrait, daily outfit lookbook, clean bright lifestyle backdrop, looking at viewer, gentle smile",
            ]
            if appearance_tags:
                parts.append(appearance_tags)
            if garment_tags:
                parts.append(garment_tags)
            parts.append(weather_mood)
            prompt_text = normalize_prompt(", ".join(parts))

        preview_kwargs: dict[str, Any] = {
            "backend_override": clean_backend,
            "character_id": char_id,
            "kind": "daily_outfit",
            "reference_images": reference_images,
            "allow_when_disabled": True,
        }
        if reference_specs and _accepts_kwarg(img_svc.generate_image, "reference_specs"):
            preview_kwargs["reference_specs"] = reference_specs

        gen_res = await img_svc.generate_image(prompt_text, **preview_kwargs)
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
                if (cur_outfit.get("free_layers") or (base_outfit or {}).get("free_layers")) and (
                    compute_outfit_fingerprint(base_outfit) != compute_outfit_fingerprint(cur_outfit)
                ):
                    raise AppError("ERR_OUTFIT_CHANGED", "穿搭已变化，请重新生成预览", status_code=409)
                if base_outfit is None:
                    base_outfit = dict(cur_outfit)
                old_asset_id = str(base_outfit.get("image_asset_id") or "").strip() or None

                updated_outfit = {
                    **base_outfit,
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
                    "image_style": "",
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
        pre_decision: Any = None,
        decision_client: Any = None,
        allow_standalone_decision: bool = True,
        pre_turn_outfit_snapshots: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await _wardrobe_ai_mod.process_chat_outfit_turn(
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
            pre_decision=pre_decision,
            decision_client=decision_client,
            allow_standalone_decision=allow_standalone_decision,
            pre_turn_outfit_snapshots=pre_turn_outfit_snapshots,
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
        image_style: str | None = None,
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
            image_style=image_style,
            source=source,
            locked_by_user=locked_by_user,
            trigger_message_id=trigger_message_id,
            local_date=resolved_date,
            hour=hour,
        )
        current_outfit, log = _unpack_wear_result(raw_res)
        weather = await get_town_weather(self.db, local_date=resolved_date)

        await self._notify_worn(character_id, resolved_date, source, current_outfit)
        return {
            "current_outfit": current_outfit,
            "log": log,
            "weather": weather,
        }

    async def wear_free_dressing(
        self,
        character_id: str,
        change: free_dressing.ApplyDraft | free_dressing.ChangeSlot,
        *,
        expected_world_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_date = await self._resolve_local_date()
        # Resolve the world up front so a world switch mid-request cannot land
        # this manual free outfit into the wrong world's state.
        world_id = (
            expected_world_id
            if isinstance(expected_world_id, str) and expected_world_id.strip()
            else await get_active_world_id(self.db)
        )
        current = await free_dressing.apply(
            self.db, character_id, change, resolved_date, expected_world_id=world_id,
        )
        await self._notify_worn(character_id, resolved_date, "manual", current)
        return free_dressing.snapshot(current)

    async def apply_weather_layer_adjustment(
        self, character_id: str, *, expected_fingerprint: str,
        expected_world_id: str | None = None,
        next_layers: free_dressing.Layers | dict[str, Any] | None = None,
        state_note: str = "", category: str | None = None,
        weather_dressing_update: dict[str, Any] | None = None,
        free_layers: dict[str, Any] | None = None, **_composed_fields: Any,
    ) -> dict[str, Any]:
        # The scheduler may supply serialized layers. Always derive display fields from active pieces.
        layers = free_dressing.Layers.model_validate(next_layers or free_layers)
        fields = free_dressing.compose_fields(layers.active())
        if not fields:
            return {"status": "skipped_empty"}
        world_id = expected_world_id or await get_active_world_id(self.db)
        current = await wardrobe_store.get_current_outfit_raw_for_cas(self.db, character_id) or {}
        result = await wardrobe_store.wear_outfit_if_unchanged(
            self.db, character_id, source="weather_adjust", expected_fingerprint=expected_fingerprint,
            expected_world_id=world_id, forbid_override_if_locked=True, respect_ai_dressing_guard=True,
            free_layers=layers.model_dump(), name="自由穿搭", state_note=state_note,
            weather_dressing_update=weather_dressing_update,
            increment_wear_count=False,
            category=category or current.get("category") or "outdoor",
            accessories_text=current.get("accessories_text") or "", **fields,
        )
        if result["status"] == "applied":
            outfit = result["current_outfit"]
            await self._notify_worn(character_id, outfit["local_date"], "weather_adjust", outfit)
        return result

    async def _notify_worn(
        self, character_id: str, resolved_date: str, source: str, current_outfit: dict[str, Any],
    ) -> None:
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

    async def build_compact_wardrobe_catalog(self, character_id: str, limit: int = 24) -> str:
        return await build_compact_wardrobe_catalog(self.db, character_id, limit=limit)

    async def build_planner_wardrobe_brief(
        self,
        character_id: str,
        local_date: str | None = None,
        limit: int = 32,
    ) -> tuple[str, list[dict[str, Any]]]:
        resolved_date = await self._resolve_local_date(local_date)
        return await build_planner_wardrobe_brief(self.db, character_id, resolved_date, limit=limit)


    async def match_wardrobe_item_by_text(
        self,
        character_id: str,
        outfit_text: str,
        current_outfit: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        return await match_wardrobe_item_by_text(
            self.db,
            character_id,
            outfit_text,
            current_outfit=current_outfit,
        )


__all__ = [
    "WARDROBE_ASSET_MAX_BYTES",
    "WARDROBE_IMAGE_STYLES",
    "WARDROBE_REF_STYLES",
    "WardrobeService",
    "translate_outfit_to_visual_tags",
]
