"""AI world planner and serial batch map-asset generation queue.

Responsibilities:
- Build map-safe generation overrides across ``nai_native`` / ``sta1n`` / ``gpt_image`` / ``moss_image``:
  strictly landscape aspect ratios, explicit ``artist_tags`` override suppressing
  character ``artist_slots`` / portrait tags, and deduplicated map negative prompts.
- ``ai_plan_world``: generate a validated ``tide-town-world-pack`` (``schema_version: 1``)
  draft via ``LLMClient`` (``utility_default`` -> ``chat_main`` fallback) with tolerant
  JSON extraction, 1-shot self-correction retry, guaranteed home/bedroom roles, and
  anti-overlap coordinate layout clamped to ``[12, 88]``.
- ``generate_single_world_asset``: generate a single map image via ``ImageGenService``,
  immediately persist it into world-isolated ``map-assets/{world_id}/`` via
  ``MapService.save_map_asset`` (immune to gallery LRU eviction), and sync the prompt.
- ``WorldAssetJobManager`` (singleton ``world_asset_job_manager``): thread/asyncio-safe
  in-memory queue tracking the most recent 20 batch jobs with serial execution, per-item
  fault isolation, immediate cancellation, 0.5s inter-item pacing, and best-effort
  ``world.asset_job_update`` WebSocket broadcasts.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import math
import re
import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from app.config import AppError
from app.db.database import utc_now_iso
from app.image_gen.types import IMAGE_GEN_BACKENDS, MOSS_MAX_NEGATIVE_CHARS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public Constants & Enumerations
# ---------------------------------------------------------------------------

DEFAULT_MAP_NEGATIVE_PROMPT: str = (
    "no humans, nobody, 1girl, 1boy, people, character, text, watermark, signature, "
    "logo, ui, interface, border, frame, speech bubble, blurry, lowres, worst quality, bad quality"
)

GPT_IMAGE_NO_PEOPLE_SUFFIX: str = (
    "No people, no characters, no text, no watermark, no UI overlay."
)

ALLOWED_THEME_KEYS: tuple[str, ...] = (
    "warm_paper",
    "cyber_neon",
    "ink_wash",
    "starry_academy",
    "gothic_crimson",
)

ALLOWED_ROOM_ROLES: tuple[str, ...] = (
    "general",
    "living",
    "kitchen",
    "bath",
    "user_bedroom",
    "char_bedroom",
    "public",
    "private_excluded",
)

ALLOWED_PLACE_CATEGORIES: tuple[str, ...] = (
    "residential",
    "commercial",
    "outdoor",
    "public",
    "academy",
    "fantasy",
    "scifi",
    "landmark",
    "secret",
    "custom",
)

WIDE_MAP_ASSET_ROLES: frozenset[str] = frozenset(
    {"town_bg", "town_bg_night", "place_floorplan"}
)
ROOM_MAP_ASSET_ROLES: frozenset[str] = frozenset({"room_bg", "place_cover"})
ALL_MAP_ASSET_ROLES: frozenset[str] = WIDE_MAP_ASSET_ROLES | ROOM_MAP_ASSET_ROLES

_ROLE_TO_IMAGE_GEN_KIND: dict[str, str] = {
    "town_bg": "map_overview",
    "town_bg_night": "map_overview",
    "place_cover": "map_overview",
    "place_floorplan": "map_floorplan",
    "room_bg": "map_room",
}

_THEME_DEFAULT_VISUAL_STYLE: dict[str, str] = {
    "warm_paper": (
        "watercolor (medium), storybook illustration, colored pencil, soft sunlit lighting, "
        "pastel warm cream and sage palette, hand-painted anime background art"
    ),
    "cyber_neon": (
        "cyberpunk anime background art, rain-slick reflections, glowing neon lights without text, "
        "cyan and magenta atmospheric lighting, detailed futuristic cityscape illustration"
    ),
    "ink_wash": (
        "chinese ink wash painting, traditional guofeng watercolor illustration, misty atmosphere, "
        "elegant brushwork, soft rice paper texture, poetic serene lighting"
    ),
    "starry_academy": (
        "fantasy magic academy anime background art, starry indigo night sky aesthetic, "
        "warm golden lantern light, stone arches and stained glass, painterly illustration"
    ),
    "gothic_crimson": (
        "gothic dark fantasy anime background art, baroque stone architecture, warm candlelight "
        "and moonlight, deep crimson and obsidian palette, painterly dramatic lighting"
    ),
}

_CATEGORY_DEFAULT_ICON: dict[str, str] = {
    "residential": "Home",
    "commercial": "Coffee",
    "outdoor": "Trees",
    "public": "Landmark",
    "academy": "BookOpen",
    "fantasy": "Sparkles",
    "scifi": "Cpu",
    "landmark": "Compass",
    "secret": "KeyRound",
    "custom": "MapPin",
}

_ROOM_ROLE_DEFAULT_ICON: dict[str, str] = {
    "living": "Sofa",
    "kitchen": "UtensilsCrossed",
    "bath": "Bath",
    "user_bedroom": "BedDouble",
    "char_bedroom": "BedSingle",
    "public": "Sparkles",
    "private_excluded": "Lock",
    "general": "DoorOpen",
}

_WORLD_CONCEPT_MAX_CHARS = 2000
_PLACE_COUNT_MIN = 2
_PLACE_COUNT_MAX = 8
_WORLD_PROMPT_MAX_CHARS = 1200
# Retained for backward-compatible imports; omitted from default LLM params so
# thinking models use their native output ceiling unless configured on the route.
_WORLD_PLAN_MAX_TOKENS = 3500
_WORLD_PLAN_TEMPERATURE = 0.7
_MAX_NEGATIVE_PROMPT_CHARS = 7900
_BATCH_INTER_ITEM_DELAY_S = 0.5
_MAX_JOB_HISTORY = 20

_SAFE_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_{2,}")
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_WS_COLLAPSE_RE = re.compile(r"\s+")
_NON_ASCII_RE = re.compile(r"[^\x20-\x7E]")
_VALID_WORLDBOOK_TRIGGER_MODES = frozenset({"constant", "keyword", "regex"})

_IMAGE_GEN_NOT_CONFIGURED_MSG = (
    "IMAGE_GEN_NOT_CONFIGURED: 尚未配置生图引擎，可先使用通用简图或复制英文提示词手动出图"
)


# ---------------------------------------------------------------------------
# Map Generation Overrides & Backend Prompt Helpers
# ---------------------------------------------------------------------------


def _split_top_level_tags(raw: str) -> list[str]:
    """Split comma/newline-separated tags while preserving NAI ``::...::`` and bracket weights."""
    if not raw or not isinstance(raw, str):
        return []
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    tokens: list[str] = []
    buf: list[str] = []
    in_double_colon = False
    paren = bracket = brace = 0
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch == ":" and i + 1 < n and text[i + 1] == ":":
            if in_double_colon:
                buf.append("::")
                in_double_colon = False
                i += 2
                continue
            if text.find("::", i + 2) != -1:
                buf.append("::")
                in_double_colon = True
                i += 2
                continue
        if not in_double_colon:
            if ch == "(":
                paren += 1
            elif ch == ")" and paren > 0:
                paren -= 1
            elif ch == "[":
                bracket += 1
            elif ch == "]" and bracket > 0:
                bracket -= 1
            elif ch == "{":
                brace += 1
            elif ch == "}" and brace > 0:
                brace -= 1

        at_top = not in_double_colon and paren == 0 and bracket == 0 and brace == 0
        if at_top and ch in (",", "\n"):
            tok = _WS_COLLAPSE_RE.sub(" ", "".join(buf)).strip().strip(",").strip()
            if tok:
                tokens.append(tok)
            buf.clear()
            i += 1
            continue
        buf.append(", " if ch == "\n" else ch)
        i += 1

    if buf:
        tok = _WS_COLLAPSE_RE.sub(" ", "".join(buf)).strip().strip(",").strip()
        if tok:
            tokens.append(tok)
    return tokens


def _merge_negative_prompts(
    base_neg: str,
    extra_neg: str,
    *,
    max_chars: int = _MAX_NEGATIVE_PROMPT_CHARS,
) -> str:
    """Deduplicate and merge map base negative prompt with optional world negative prompt."""
    merged: list[str] = []
    seen: set[str] = set()
    for source in (base_neg, extra_neg):
        for tok in _split_top_level_tags(source):
            norm_key = _WS_COLLAPSE_RE.sub(" ", tok.strip().lower())
            if not norm_key or norm_key in seen:
                continue
            seen.add(norm_key)
            merged.append(tok)
    result = ", ".join(merged)
    if len(result) > max_chars:
        prefix = result[:max_chars]
        last_comma = prefix.rfind(",")
        result = (prefix[:last_comma] if last_comma > 0 else prefix).rstrip(" ,")
    return result


def build_map_generation_overrides(
    role: str,
    *,
    world_visual_style: str = "",
    world_negative_prompt: str = "",
    backend: str = "",
) -> dict[str, Any]:
    """Build landscape, character-slot-free ``ImageGenService`` overrides for map assets.

    - ``town_bg`` / ``town_bg_night`` / ``place_floorplan`` -> NAI/MOSS ``1344x768`` (16-aligned, <=2K),
      ``sta1n`` ``size_tier="横图"``, ``gpt_image`` ``size="1536x1024"``.
    - ``room_bg`` / ``place_cover`` -> NAI/MOSS ``1216x832`` (16-aligned, <=2K),
      ``sta1n`` ``size_tier="横图"``, ``gpt_image`` ``size="1536x1024"``.
    - For ``moss_image`` (and generic overrides), sets ``moss_image={"size": ..., "enable_char_reference": False}``
      and ``moss_disable_edit_loras=True`` to guarantee zero character references or edit LoRAs on map assets.
    - Always sets explicit ``artist_tags`` (empty string when ``world_visual_style`` is blank)
      and ``enable_artist_slots=False`` to completely prevent portrait artist-slot leakage.
    - Deduplicates ``DEFAULT_MAP_NEGATIVE_PROMPT`` with ``world_negative_prompt``.
    """
    clean_role = (role or "").strip()
    if clean_role not in ALL_MAP_ASSET_ROLES:
        raise ValueError(
            f"Unsupported map asset role: {role!r} (expected one of {sorted(ALL_MAP_ASSET_ROLES)})"
        )

    if clean_role in WIDE_MAP_ASSET_ROLES:
        width, height = 1344, 768
    else:
        width, height = 1216, 832

    clean_style = (world_visual_style or "").strip() if isinstance(world_visual_style, str) else ""
    clean_extra_neg = (
        (world_negative_prompt or "").strip() if isinstance(world_negative_prompt, str) else ""
    )
    clean_backend = (backend or "").strip().lower() if isinstance(backend, str) else ""
    neg_limit = MOSS_MAX_NEGATIVE_CHARS if clean_backend == "moss_image" else _MAX_NEGATIVE_PROMPT_CHARS
    merged_negative = _merge_negative_prompts(
        DEFAULT_MAP_NEGATIVE_PROMPT,
        clean_extra_neg,
        max_chars=neg_limit,
    )

    overrides: dict[str, Any] = {
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "artist_tags": clean_style,
        "enable_artist_slots": False,
        "negative_prompt": merged_negative,
    }

    if clean_backend == "sta1n":
        overrides["backend"] = "sta1n"
        overrides["size_tier"] = "横图"
        overrides["sta1n"] = {"size_tier": "横图"}
    elif clean_backend == "gpt_image":
        overrides["backend"] = "gpt_image"
        overrides["size"] = "1536x1024"
        overrides["gpt_image"] = {"size": "1536x1024"}
    elif clean_backend == "moss_image":
        overrides["backend"] = "moss_image"
        overrides["size"] = f"{width}x{height}"
        overrides["moss_image"] = {
            "size": f"{width}x{height}",
            "enable_char_reference": False,
        }
        overrides["moss_disable_edit_loras"] = True
    elif clean_backend == "nai_native":
        overrides["backend"] = "nai_native"
    else:
        overrides["size_tier"] = "横图"
        overrides["size"] = "1536x1024"
        overrides["sta1n"] = {"size_tier": "横图"}
        overrides["gpt_image"] = {"size": "1536x1024"}
        overrides["moss_image"] = {
            "size": f"{width}x{height}",
            "enable_char_reference": False,
        }
        overrides["moss_disable_edit_loras"] = True

    return overrides


def augment_prompt_for_backend(prompt: str, backend: str, role: str = "") -> str:
    """Adapt positive prompt for target image backend (``gpt_image`` ignores negative_prompt;
    ``moss_image`` default ``medium`` tier runs at ``cfg=1`` where negative_prompt is inactive)."""
    cleaned = (prompt or "").strip()
    if not cleaned:
        return ""
    clean_backend = (backend or "").strip().lower()
    if clean_backend not in ("gpt_image", "moss_image"):
        return cleaned

    if "no people, no characters, no text, no watermark, no ui overlay" in cleaned.lower():
        return cleaned

    base = cleaned.rstrip(" ,")
    if base.endswith((".", "!", "?")):
        return f"{base} {GPT_IMAGE_NO_PEOPLE_SUFFIX}"
    return f"{base}. {GPT_IMAGE_NO_PEOPLE_SUFFIX}"


# ---------------------------------------------------------------------------
# Tolerant JSON Extraction, Slug & Anti-Overlap Layout Helpers
# ---------------------------------------------------------------------------


def _extract_json_object_tolerant(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from LLM text, reusing ``wardrobe_ai._extract_json_object`` with trailing-comma repair."""
    try:
        from app.world.wardrobe_ai import _extract_json_object as _wardrobe_extract_json
    except ImportError:
        _wardrobe_extract_json = None

    if _wardrobe_extract_json is not None:
        try:
            return _wardrobe_extract_json(raw_text)
        except ValueError:
            pass

    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    repaired = _TRAILING_COMMA_RE.sub(r"\1", text)
    try:
        parsed = json.loads(repaired)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = repaired.find("{")
    if start != -1:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(repaired)):
            ch = repaired[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = _TRAILING_COMMA_RE.sub(r"\1", repaired[start : idx + 1])
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break

    raise ValueError("Failed to parse valid JSON object from LLM response")


def _sanitize_slug(raw: Any, *, fallback: str, max_len: int = 48) -> str:
    """Convert arbitrary text into a safe ASCII slug ``^[a-z0-9_-]{1,max_len}$`` without ``__``."""
    text = str(raw or "").strip().lower()
    text = text.replace(" ", "_").replace(".", "_")
    cleaned = _SAFE_SLUG_RE.sub("_", text)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_-")
    if cleaned and not cleaned[0].isalnum():
        cleaned = cleaned.lstrip("_-")
    safe_fallback = _MULTI_UNDERSCORE_RE.sub("_", fallback).strip("_-") or "item"
    if not cleaned:
        cleaned = safe_fallback
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_-") or safe_fallback[:max_len]
    return cleaned


def _dedupe_slug(base: str, used: set[str], *, max_len: int = 48) -> str:
    cand = base[:max_len].rstrip("_-") or "item"
    if cand not in used:
        used.add(cand)
        return cand
    idx = 2
    while True:
        suffix = f"_{idx}"
        trimmed = cand[: max(1, max_len - len(suffix))].rstrip("_-") or "item"
        next_cand = f"{trimmed}{suffix}"
        if next_cand not in used:
            used.add(next_cand)
            return next_cand
        idx += 1


def _clean_single_line(value: Any, *, max_len: int, default: str = "") -> str:
    if value is None:
        return default
    cleaned = _WS_COLLAPSE_RE.sub(" ", str(value)).strip()
    if not cleaned:
        return default
    if max_len > 0 and len(cleaned) > max_len:
        return cleaned[:max_len].rstrip()
    return cleaned


def _clean_multiline(value: Any, *, max_len: int, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return default
    if max_len > 0 and len(text) > max_len:
        return text[:max_len].rstrip()
    return text


def _parse_optional_coord(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _deoverlap_coordinates(
    raw_points: list[tuple[float | None, float | None]],
    *,
    min_coord: float = 12.0,
    max_coord: float = 88.0,
    min_dist: float = 16.0,
) -> list[tuple[float, float]]:
    """Clamp coordinates into ``[min_coord, max_coord]`` and repel overlapping points deterministically."""
    count = len(raw_points)
    if count == 0:
        return []

    # Generate balanced fallback grid positions inside [20, 80] for missing coordinates.
    cols = max(1, int(math.ceil(math.sqrt(count))))
    rows = max(1, int(math.ceil(count / cols)))
    coords: list[list[float]] = []
    for idx, (rx, ry) in enumerate(raw_points):
        if rx is None or ry is None:
            r = idx // cols
            c = idx % cols
            fx = 22.0 + (56.0 * c / max(1, cols - 1)) if cols > 1 else 50.0
            fy = 24.0 + (52.0 * r / max(1, rows - 1)) if rows > 1 else 50.0
            x = fx if rx is None else rx
            y = fy if ry is None else ry
        else:
            x, y = rx, ry
        coords.append(
            [
                max(min_coord, min(max_coord, float(x))),
                max(min_coord, min(max_coord, float(y))),
            ]
        )

    # Pairwise repulsion to ensure visual pins never overlap.
    for _ in range(48):
        moved = False
        for i in range(count):
            for j in range(i + 1, count):
                dx = coords[j][0] - coords[i][0]
                dy = coords[j][1] - coords[i][1]
                dist = math.hypot(dx, dy)
                if dist < min_dist:
                    moved = True
                    if dist < 1e-4:
                        angle = (i * 2.399963229728653) + (j * 0.7853981633974483)
                        ux, uy = math.cos(angle), math.sin(angle)
                    else:
                        ux, uy = dx / dist, dy / dist
                    push = (min_dist - dist) * 0.55 + 0.25
                    coords[i][0] = max(min_coord, min(max_coord, coords[i][0] - ux * push))
                    coords[i][1] = max(min_coord, min(max_coord, coords[i][1] - uy * push))
                    coords[j][0] = max(min_coord, min(max_coord, coords[j][0] + ux * push))
                    coords[j][1] = max(min_coord, min(max_coord, coords[j][1] + uy * push))
        if not moved:
            break

    return [(round(pt[0], 1), round(pt[1], 1)) for pt in coords]


def _quadrant_hint(x: float, y: float) -> str:
    horiz = "west/left" if x < 38 else ("east/right" if x > 62 else "central")
    vert = "north/upper" if y < 38 else ("south/lower" if y > 62 else "middle")
    if horiz == "central" and vert == "middle":
        return "center"
    return f"{vert}-{horiz}"


def _ensure_english_no_people_floorplan(prompt: str, fallback: str) -> str:
    cleaned = _clean_single_line(prompt, max_len=1400)
    if not cleaned:
        return fallback
    low = cleaned.lower()
    additions: list[str] = []
    if "floorplan" not in low and "floor plan" not in low and "top-down" not in low:
        additions.append("2D top-down architectural cutaway floorplan")
    if "no humans" not in low and "no people" not in low:
        additions.append("no humans")
    if "no text" not in low and "no labels" not in low:
        additions.append("no text, no labels")
    if additions:
        return f"{cleaned}, {', '.join(additions)}"
    return cleaned


def _ensure_english_no_people_scene(prompt: str, fallback: str) -> str:
    cleaned = _clean_single_line(prompt, max_len=1400)
    if not cleaned:
        return fallback
    low = cleaned.lower()
    additions: list[str] = []
    if "no humans" not in low and "no people" not in low:
        additions.append("no humans")
    if "no text" not in low and "no watermark" not in low:
        additions.append("no text, no watermark")
    if additions:
        return f"{cleaned}, {', '.join(additions)}"
    return cleaned


# ---------------------------------------------------------------------------
# AI World Planner (ai_plan_world)
# ---------------------------------------------------------------------------


def _build_world_planner_system_prompt(
    *,
    place_count: int,
    theme_key: str | None,
    visual_style_hint: str | None,
    language: str,
) -> str:
    lang_rule = (
        "世界名称、副标题、world_prompt、场所/楼层/房间名称与描述、世界书词条均使用简体中文；"
        "所有生图提示词字段（visual_style_prompt、map_negative_prompt、overview.day_prompt、"
        "overview.night_prompt、cover_prompt、floorplan_prompt、bg_prompt）必须严格使用纯英文。"
        if language == "zh"
        else "Write all world/place/floor/room names, descriptions, world_prompt, and worldbook entries in English. "
        "All image generation prompt fields MUST be in pure English."
    )
    theme_rule = (
        f"theme_key 必须严格设为 \"{theme_key}\"。"
        if theme_key
        else f"theme_key 必须从以下 5 个枚举中选最契合的 1 个：{' | '.join(ALLOWED_THEME_KEYS)}。"
    )
    style_rule = (
        f"visual_style_prompt 必须充分融合用户指定画风偏好：{visual_style_hint}（转为纯英文生图画风标签，禁止包含人物/眼睛/角色画师词）。"
        if visual_style_hint
        else "visual_style_prompt 请给出统一全世界的纯英文场景画风标签（禁止包含 1girl/luminous eyes 等人物画师词）。"
    )

    return f"""你是「潮汐小镇 · Tide Town」的首席世界观与空间架构师。
你的任务是根据用户提供的世界观创意，设计一整套可直接导入使用的标准世界地图包 JSON（format="tide-town-world-pack", schema_version=1）。

## 严格输出规则
1. **仅输出合法纯 JSON 对象**，禁止输出任何解释文字、前缀、后缀或 Markdown 代码块包裹。
2. {lang_rule}
3. {theme_rule}
4. {style_rule}
5. `world.id` 为 2~32 位小写英文/数字/单下划线 slug（严禁包含连续双下划线 `__`，严禁使用 `tide_town`）。
6. `world.badge_char` 必须是恰好 **1 个汉字或单个大写字母**。
7. `world.world_prompt` 长度控制在 **300~900 字**（绝不超过 1100 字），凝练交代世界背景、氛围、日常节奏、地标关系与角色生活法则。
8. `places` 数组必须恰好包含 **{place_count} 个场所**：
   - 第 1 个场所必须是**主居所**（`category: "residential"`, `id` 与 `world.home_place_id` 一致），至少包含：
     - 1 间 `room_role: "living"`（`id` 填进 `world.default_spawn_room_id`）
     - 1 间 `room_role: "user_bedroom"`（`id` 填进 `world.user_bedroom_room_id`）
     - 至少 1 间（推荐 2 间）`room_role: "char_bedroom"` 供同居伙伴分配独立卧室
     - 可按需搭配 `kitchen`、`bath` 等房间（可设 `1f`、`2f` 两层）。
   - 其余 {place_count - 1} 个场所必须风格各异、充满探索感，每个场所至少 1 个楼层与 2 个特色房间（公共区用 `room_role: "public"`；若有隐秘空间可设 `room_role: "private_excluded"` 且 `auto_schedule_excluded: true`）。
9. **防重叠坐标**：
   - 所有场所 `(map_x, map_y)` 在 `16..84` 内均匀分散，彼此距离尽量 ≥ 20，并与 `overview.day_prompt` 里的方位描述一致。
   - 同一楼层的房间 `(room_x, room_y)` 在 `18..82` 内均匀分散，避免重叠。
10. **生图提示词铁律（全部纯英文）**：
    - `overview.day_prompt` / `overview.night_prompt`：鸟瞰俯视立体地图（bird's-eye view, top-down diorama map），描述各地标方位与道路/地形，明确包含 `no humans, no text, no watermark`。
    - 每个楼层的 `floorplan_prompt`：必须明确包含 `2D top-down architectural cutaway floorplan, no humans, no text, no labels`，描述该层各房间相对布局与家具特征。
    - 每个房间的 `bg_prompt`：第一视角室内/户外氛围横图，描绘光线、陈设与氛围，明确包含 `no humans, no text`。
    - 每个场所的 `cover_prompt`：建筑/地标外观横图，明确包含 `no humans, no text`。
11. `worldbook_entries` 提供 **2~4 条**该世界观的核心设定词条（`name`、`content`、`trigger_mode` 取 `"constant"` 或 `"keyword"`、`keywords`、`priority`、`enabled`）。

## JSON 结构模板
{{
  "format": "tide-town-world-pack",
  "schema_version": 1,
  "world": {{
    "id": "english_slug",
    "name": "世界名称",
    "badge_char": "星",
    "subtitle": "一句副标题",
    "genre_style": "starry_academy",
    "theme_key": "starry_academy",
    "world_prompt": "300~900字世界观设定...",
    "visual_style_prompt": "english art style tags...",
    "map_negative_prompt": "extra negative tags to avoid...",
    "home_place_id": "dorm_tower",
    "default_spawn_room_id": "dorm_lounge",
    "user_bedroom_room_id": "dorm_my_room"
  }},
  "overview": {{
    "day_prompt": "bird's-eye view, top-down diorama map..., no humans, no text, no watermark",
    "night_prompt": "bird's-eye view, top-down diorama map at night..., no humans, no text, no watermark"
  }},
  "places": [
    {{
      "id": "dorm_tower",
      "name": "场所名称",
      "description": "场所描述",
      "category": "residential",
      "map_x": 26,
      "map_y": 30,
      "icon": "Home",
      "sort_order": 1,
      "enabled": true,
      "cover_prompt": "exterior architectural illustration..., no humans, no text",
      "floors": [
        {{
          "id": "1f",
          "name": "一楼",
          "sort_order": 1,
          "floorplan_prompt": "2D top-down architectural cutaway floorplan..., no humans, no text, no labels"
        }}
      ],
      "rooms": [
        {{
          "id": "dorm_lounge",
          "floor_id": "1f",
          "name": "公共休息厅",
          "description": "房间细节描述",
          "room_role": "living",
          "auto_schedule_excluded": false,
          "room_x": 32,
          "room_y": 54,
          "icon": "Sofa",
          "sort_order": 1,
          "enabled": true,
          "bg_prompt": "cozy sunlit interior..., no humans, no text"
        }}
      ]
    }}
  ],
  "worldbook_entries": [
    {{
      "name": "词条名称",
      "content": "设定正文",
      "trigger_mode": "constant",
      "keywords": ["关键词1", "关键词2"],
      "priority": 100,
      "enabled": true
    }}
  ]
}}"""


def _validate_raw_world_pack_draft(
    raw: Any,
    *,
    expected_place_count: int,
) -> list[str]:
    """Check structural completeness of parsed LLM world-pack JSON; return list of error strings."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return ["顶层必须是 JSON 对象"]

    world = raw.get("world")
    if not isinstance(world, dict):
        errors.append("缺少 world 对象")
    else:
        if not str(world.get("name") or "").strip():
            errors.append("world.name 不能为空")
        if not str(world.get("world_prompt") or "").strip():
            errors.append("world.world_prompt 不能为空")

    places = raw.get("places")
    if not isinstance(places, list) or not places:
        errors.append(f"places 必须为非空数组（需要 {expected_place_count} 个场所）")
    else:
        valid_places = 0
        for idx, place in enumerate(places):
            if not isinstance(place, dict):
                errors.append(f"places[{idx}] 必须为对象")
                continue
            if not str(place.get("name") or "").strip():
                errors.append(f"places[{idx}].name 不能为空")
                continue
            rooms = place.get("rooms")
            if not isinstance(rooms, list) or not any(
                isinstance(r, dict) and str(r.get("name") or "").strip() for r in rooms
            ):
                errors.append(f"places[{idx}] 至少需要 1 个有效房间")
                continue
            valid_places += 1
        if valid_places < min(2, expected_place_count):
            errors.append(
                f"有效场所数量不足（收到 {valid_places}，期望 {expected_place_count}）"
            )

    return errors


def _english_label_or_slug(name: str, slug_fallback: str, default: str) -> str:
    """Return an English-safe label for synthesized image prompts (avoids leaking CJK into NAI tags)."""
    cleaned = _clean_single_line(name, max_len=80)
    if cleaned and not _NON_ASCII_RE.search(cleaned):
        return cleaned
    slug_text = _clean_single_line(str(slug_fallback or "").replace("_", " ").replace("-", " "), max_len=64)
    if slug_text and not _NON_ASCII_RE.search(slug_text):
        return slug_text
    return default


def _synthesize_fallback_overview_prompt(
    *,
    world_name: str,
    visual_style: str,
    places: list[dict[str, Any]],
    is_night: bool,
    world_id: str = "",
) -> str:
    landmark_phrases: list[str] = []
    for p in places[:8]:
        if not isinstance(p, dict):
            continue
        mx = _parse_optional_coord(p.get("map_x"))
        my = _parse_optional_coord(p.get("map_y"))
        quad = _quadrant_hint(mx if mx is not None else 50.0, my if my is not None else 50.0)
        cat = str(p.get("category") or "landmark").replace("_", " ")
        plabel = _english_label_or_slug(str(p.get("name") or ""), str(p.get("id") or ""), cat)
        landmark_phrases.append(f"a distinctive {cat} landmark ({plabel}) in the {quad}")
    landmarks_str = ", ".join(landmark_phrases) if landmark_phrases else "several scenic buildings"
    lighting = (
        "quiet starry night atmosphere, warm glowing windows, moonlit pathways, soft lanterns"
        if is_night
        else "bright pleasant daylight, soft warm shadows, clear atmospheric depth"
    )
    world_label = _english_label_or_slug(world_name, world_id, "scenic fantasy town")
    style_prefix = f"{visual_style}, " if visual_style else ""
    return (
        f"no humans, masterpiece, best quality, {style_prefix}"
        f"bird's-eye view, slightly tilted top-down diorama map of {world_label}, "
        f"clean open composition with breathing room around landmarks, winding paths connecting "
        f"{landmarks_str}, {lighting}, no text, no labels, no watermark, no ui"
    )


def _synthesize_fallback_floorplan_prompt(
    *,
    place_name: str,
    place_category: str,
    floor_name: str,
    rooms_on_floor: list[dict[str, Any]],
    visual_style: str,
    place_id: str = "",
    floor_id: str = "",
) -> str:
    room_bits: list[str] = []
    for r in rooms_on_floor[:8]:
        if not isinstance(r, dict):
            continue
        role = str(r.get("room_role") or "general").replace("_", " ")
        rlabel = _english_label_or_slug(str(r.get("name") or ""), str(r.get("id") or ""), role)
        room_bits.append(f"{rlabel} ({role})")
    layout_desc = ", ".join(room_bits) if room_bits else "connected interior chambers"
    plabel = _english_label_or_slug(place_name, place_id, place_category or "building")
    flabel = _english_label_or_slug(floor_name, floor_id, "ground floor")
    style_prefix = f"{visual_style}, " if visual_style else ""
    return (
        f"no humans, masterpiece, best quality, {style_prefix}"
        f"2D top-down architectural cutaway floorplan of {plabel} ({place_category}, {flabel}), "
        f"clean interior layout showing {layout_desc}, neat furniture arrangement and clear doorways, "
        f"consistent warm interior lighting, no text, no labels, no watermark"
    )


def _synthesize_fallback_room_prompt(
    *,
    place_name: str,
    room_name: str,
    room_role: str,
    room_desc: str,
    visual_style: str,
    place_id: str = "",
    room_id: str = "",
) -> str:
    style_prefix = f"{visual_style}, " if visual_style else ""
    plabel = _english_label_or_slug(place_name, place_id, "building")
    role_clean = str(room_role or "general").replace("_", " ")
    rlabel = _english_label_or_slug(room_name, room_id, role_clean)
    desc_hint = _clean_single_line(room_desc, max_len=160)
    extra = f", {desc_hint}" if (desc_hint and not _NON_ASCII_RE.search(desc_hint)) else ""
    return (
        f"no humans, masterpiece, best quality, {style_prefix}"
        f"detailed interior scene of {rlabel} ({role_clean}) inside {plabel}, "
        f"wide landscape composition, rich props and architectural details, soft natural lighting"
        f"{extra}, no text, no watermark"
    )


def _synthesize_fallback_cover_prompt(
    *,
    place_name: str,
    place_category: str,
    place_desc: str,
    visual_style: str,
    place_id: str = "",
) -> str:
    style_prefix = f"{visual_style}, " if visual_style else ""
    plabel = _english_label_or_slug(place_name, place_id, place_category or "landmark")
    desc_hint = _clean_single_line(place_desc, max_len=160)
    extra = f", {desc_hint}" if (desc_hint and not _NON_ASCII_RE.search(desc_hint)) else ""
    return (
        f"no humans, masterpiece, best quality, {style_prefix}"
        f"scenic exterior architectural illustration of {plabel} ({place_category}), "
        f"wide landscape establishing shot, inviting entrance and surrounding environment"
        f"{extra}, no text, no watermark"
    )


def _normalize_and_harden_world_pack(
    raw: dict[str, Any],
    *,
    concept: str,
    theme_key: str | None,
    visual_style_hint: str | None,
    place_count: int,
    language: str,
) -> dict[str, Any]:
    """Normalize LLM draft into a 100% schema-compliant ``tide-town-world-pack`` v1 dict."""
    raw_world = raw.get("world") if isinstance(raw.get("world"), dict) else {}
    raw_overview = raw.get("overview") if isinstance(raw.get("overview"), dict) else {}
    raw_places = raw.get("places") if isinstance(raw.get("places"), list) else []
    raw_wb = raw.get("worldbook_entries") if isinstance(raw.get("worldbook_entries"), list) else []

    # 1. World metadata
    world_name = _clean_single_line(
        raw_world.get("name"),
        max_len=64,
        default=_clean_single_line(concept, max_len=16, default="新世界"),
    )
    raw_world_id = _sanitize_slug(
        raw_world.get("id"),
        fallback=f"world_{secrets.token_hex(4)}",
        max_len=40,
    )
    raw_world_id = _MULTI_UNDERSCORE_RE.sub("_", raw_world_id).strip("_-") or f"world_{secrets.token_hex(4)}"
    if raw_world_id == "tide_town":
        raw_world_id = f"custom_{secrets.token_hex(4)}"

    raw_badge = _clean_single_line(raw_world.get("badge_char"), max_len=4)
    badge_char = raw_badge[0] if raw_badge else (world_name[0] if world_name else "世")

    subtitle = _clean_single_line(
        raw_world.get("subtitle"),
        max_len=120,
        default=_clean_single_line(concept, max_len=40, default=world_name),
    )

    if theme_key and theme_key in ALLOWED_THEME_KEYS:
        eff_theme_key = theme_key
    else:
        cand_theme = str(raw_world.get("theme_key") or "").strip().lower()
        eff_theme_key = cand_theme if cand_theme in ALLOWED_THEME_KEYS else "warm_paper"

    genre_style = _sanitize_slug(
        raw_world.get("genre_style"),
        fallback=eff_theme_key,
        max_len=32,
    )

    world_prompt = _clean_multiline(
        raw_world.get("world_prompt"),
        max_len=_WORLD_PROMPT_MAX_CHARS,
        default=_clean_multiline(concept, max_len=_WORLD_PROMPT_MAX_CHARS, default=world_name),
    )

    visual_style_prompt = _clean_single_line(raw_world.get("visual_style_prompt"), max_len=600)
    if not visual_style_prompt:
        if visual_style_hint:
            visual_style_prompt = _clean_single_line(
                f"{visual_style_hint}, {_THEME_DEFAULT_VISUAL_STYLE[eff_theme_key]}",
                max_len=600,
            )
        else:
            visual_style_prompt = _THEME_DEFAULT_VISUAL_STYLE[eff_theme_key]

    map_negative_prompt = _clean_single_line(
        raw_world.get("map_negative_prompt"),
        max_len=1000,
    )

    # 2. Places, floors, rooms (global unique room IDs, unique place IDs, valid floor IDs)
    used_place_ids: set[str] = set()
    used_room_ids: set[str] = set()
    place_id_map: dict[str, str] = {}
    room_id_map: dict[str, str] = {}

    normalized_places: list[dict[str, Any]] = []
    raw_place_coords: list[tuple[float | None, float | None]] = []

    for p_idx, raw_place in enumerate(raw_places):
        if not isinstance(raw_place, dict):
            continue
        p_name = _clean_single_line(raw_place.get("name"), max_len=64)
        if not p_name:
            continue

        orig_pid = str(raw_place.get("id") or "").strip()
        base_pid = _sanitize_slug(orig_pid, fallback=f"place_{p_idx + 1}", max_len=44)
        pid = _dedupe_slug(base_pid, used_place_ids, max_len=48)
        if orig_pid:
            place_id_map[orig_pid] = pid
        place_id_map[pid] = pid

        raw_cat = _sanitize_slug(raw_place.get("category"), fallback="public", max_len=32)
        category = raw_cat if raw_cat in ALLOWED_PLACE_CATEGORIES else (
            "residential" if p_idx == 0 else "public"
        )
        p_desc = _clean_multiline(raw_place.get("description"), max_len=4000, default=p_name)
        p_icon = _clean_single_line(
            raw_place.get("icon"),
            max_len=64,
            default=_CATEGORY_DEFAULT_ICON.get(category, "MapPin"),
        )

        # Normalize floors
        raw_floors = raw_place.get("floors") if isinstance(raw_place.get("floors"), list) else []
        used_floor_ids: set[str] = set()
        floor_id_map: dict[str, str] = {}
        floors: list[dict[str, Any]] = []
        for f_idx, raw_floor in enumerate(raw_floors[:20]):
            if not isinstance(raw_floor, dict):
                continue
            orig_fid = str(raw_floor.get("id") or "").strip().lower()
            base_fid = _sanitize_slug(orig_fid, fallback=f"{f_idx + 1}f", max_len=24)
            fid = _dedupe_slug(base_fid, used_floor_ids, max_len=24)
            if orig_fid:
                floor_id_map[orig_fid] = fid
            floor_id_map[fid] = fid
            f_name = _clean_single_line(
                raw_floor.get("name"),
                max_len=32,
                default=(f"{f_idx + 1}F" if language == "en" else f"{f_idx + 1}楼"),
            )
            floors.append(
                {
                    "id": fid,
                    "name": f_name,
                    "sort_order": len(floors) + 1,
                    "floorplan_prompt": _clean_single_line(
                        raw_floor.get("floorplan_prompt"), max_len=1400
                    ),
                }
            )
        if not floors:
            floors.append(
                {
                    "id": "1f",
                    "name": "1F" if language == "en" else "一楼",
                    "sort_order": 1,
                    "floorplan_prompt": "",
                }
            )
            used_floor_ids.add("1f")
            floor_id_map["1f"] = "1f"
        default_fid = floors[0]["id"]

        # Normalize rooms
        raw_rooms = raw_place.get("rooms") if isinstance(raw_place.get("rooms"), list) else []
        rooms: list[dict[str, Any]] = []
        for r_idx, raw_room in enumerate(raw_rooms):
            if not isinstance(raw_room, dict):
                continue
            r_name = _clean_single_line(raw_room.get("name"), max_len=64)
            if not r_name:
                continue
            orig_rid = str(raw_room.get("id") or "").strip()
            base_rid = _sanitize_slug(orig_rid, fallback=f"{pid}_room_{r_idx + 1}", max_len=44)
            rid = _dedupe_slug(base_rid, used_room_ids, max_len=48)
            if orig_rid:
                room_id_map[orig_rid] = rid
            room_id_map[rid] = rid

            raw_rfid = str(raw_room.get("floor_id") or "").strip().lower()
            rfid = floor_id_map.get(raw_rfid) or (
                raw_rfid if raw_rfid in used_floor_ids else default_fid
            )

            raw_role = str(raw_room.get("room_role") or "").strip().lower()
            room_role = (
                raw_role
                if raw_role in ALLOWED_ROOM_ROLES
                else ("general" if category == "residential" else "public")
            )
            excluded = True if room_role == "private_excluded" else bool(
                raw_room.get("auto_schedule_excluded", False)
            )
            r_desc = _clean_multiline(raw_room.get("description"), max_len=4000, default=r_name)
            r_icon = _clean_single_line(
                raw_room.get("icon"),
                max_len=64,
                default=_ROOM_ROLE_DEFAULT_ICON.get(room_role, "DoorOpen"),
            )
            fallback_bg = _synthesize_fallback_room_prompt(
                place_name=p_name,
                room_name=r_name,
                room_role=room_role,
                room_desc=r_desc,
                visual_style=visual_style_prompt,
                place_id=pid,
                room_id=rid,
            )
            bg_prompt = _ensure_english_no_people_scene(
                str(raw_room.get("bg_prompt") or ""), fallback_bg
            )
            rooms.append(
                {
                    "id": rid,
                    "floor_id": rfid,
                    "name": r_name,
                    "description": r_desc,
                    "room_role": room_role,
                    "auto_schedule_excluded": excluded,
                    "room_x": _parse_optional_coord(raw_room.get("room_x")),
                    "room_y": _parse_optional_coord(raw_room.get("room_y")),
                    "icon": r_icon,
                    "sort_order": len(rooms) + 1,
                    "enabled": True,
                    "bg_prompt": bg_prompt,
                }
            )

        if not rooms:
            rid = _dedupe_slug(f"{pid}_main", used_room_ids, max_len=48)
            room_role = "living" if category == "residential" else "public"
            r_name = "Main Hall" if language == "en" else f"{p_name}主区"
            rooms.append(
                {
                    "id": rid,
                    "floor_id": default_fid,
                    "name": r_name,
                    "description": p_desc,
                    "room_role": room_role,
                    "auto_schedule_excluded": False,
                    "room_x": 50.0,
                    "room_y": 50.0,
                    "icon": _ROOM_ROLE_DEFAULT_ICON.get(room_role, "DoorOpen"),
                    "sort_order": 1,
                    "enabled": True,
                    "bg_prompt": _synthesize_fallback_room_prompt(
                        place_name=p_name,
                        room_name=r_name,
                        room_role=room_role,
                        room_desc=p_desc,
                        visual_style=visual_style_prompt,
                        place_id=pid,
                        room_id=rid,
                    ),
                }
            )

        cover_fallback = _synthesize_fallback_cover_prompt(
            place_name=p_name,
            place_category=category,
            place_desc=p_desc,
            visual_style=visual_style_prompt,
            place_id=pid,
        )
        cover_prompt = _ensure_english_no_people_scene(
            str(raw_place.get("cover_prompt") or ""), cover_fallback
        )

        normalized_places.append(
            {
                "id": pid,
                "name": p_name,
                "description": p_desc,
                "category": category,
                "map_x": 50.0,
                "map_y": 50.0,
                "icon": p_icon,
                "sort_order": len(normalized_places) + 1,
                "enabled": True,
                "cover_prompt": cover_prompt,
                "floors": floors,
                "rooms": rooms,
            }
        )
        raw_place_coords.append(
            (
                _parse_optional_coord(raw_place.get("map_x")),
                _parse_optional_coord(raw_place.get("map_y")),
            )
        )

    if not normalized_places:
        raise AppError(
            "ERR_WORLD_AI_PLAN_FAILED",
            "AI 未生成有效的场所数据，请稍后重试",
            status_code=502,
        )

    # Identify home place before trimming to place_count so home is never dropped.
    raw_home_pid = str(raw_world.get("home_place_id") or "").strip()
    mapped_home_pid = place_id_map.get(raw_home_pid)
    home_idx = next(
        (i for i, p in enumerate(normalized_places) if p["id"] == mapped_home_pid),
        None,
    )
    if home_idx is None:
        home_idx = next(
            (i for i, p in enumerate(normalized_places) if p["category"] == "residential"),
            0,
        )
    if home_idx != 0:
        normalized_places.insert(0, normalized_places.pop(home_idx))
        raw_place_coords.insert(0, raw_place_coords.pop(home_idx))

    # Clamp to requested place_count if LLM returned extra places.
    if len(normalized_places) > place_count:
        normalized_places = normalized_places[:place_count]
        raw_place_coords = raw_place_coords[:place_count]

    home_place = normalized_places[0]
    home_place["category"] = "residential"
    home_place_id = home_place["id"]

    # Ensure home place has living, user_bedroom, and at least one char_bedroom.
    all_room_ids: set[str] = {
        r["id"] for p in normalized_places for r in p["rooms"]
    }
    home_rooms = home_place["rooms"]
    home_default_fid = home_place["floors"][0]["id"]
    home_bedroom_fid = home_place["floors"][-1]["id"]

    raw_spawn = room_id_map.get(str(raw_world.get("default_spawn_room_id") or "").strip())
    if raw_spawn and raw_spawn in all_room_ids:
        default_spawn_room_id = raw_spawn
    else:
        living_room = next((r for r in home_rooms if r["room_role"] == "living"), None)
        if living_room is None:
            living_room = home_rooms[0]
            living_room["room_role"] = "living"
            living_room["auto_schedule_excluded"] = False
        default_spawn_room_id = living_room["id"]

    raw_user_bed = room_id_map.get(str(raw_world.get("user_bedroom_room_id") or "").strip())
    if raw_user_bed and raw_user_bed in all_room_ids:
        user_bedroom_room_id = raw_user_bed
    else:
        existing_user_bed = next(
            (r for r in home_rooms if r["room_role"] == "user_bedroom"), None
        )
        if existing_user_bed is not None:
            user_bedroom_room_id = existing_user_bed["id"]
        else:
            ub_id = _dedupe_slug(f"{home_place_id}_user_bedroom", used_room_ids, max_len=48)
            ub_name = "My Bedroom" if language == "en" else "我的卧室"
            ub_desc = (
                "A private, cozy personal bedroom."
                if language == "en"
                else "属于你的私密卧室，布置舒适安静，窗外能望见世界的风景。"
            )
            home_rooms.append(
                {
                    "id": ub_id,
                    "floor_id": home_bedroom_fid,
                    "name": ub_name,
                    "description": ub_desc,
                    "room_role": "user_bedroom",
                    "auto_schedule_excluded": False,
                    "room_x": None,
                    "room_y": None,
                    "icon": "BedDouble",
                    "sort_order": len(home_rooms) + 1,
                    "enabled": True,
                    "bg_prompt": _synthesize_fallback_room_prompt(
                        place_name=home_place["name"],
                        room_name=ub_name,
                        room_role="user_bedroom",
                        room_desc=ub_desc,
                        visual_style=visual_style_prompt,
                        place_id=home_place_id,
                        room_id=ub_id,
                    ),
                }
            )
            all_room_ids.add(ub_id)
            user_bedroom_room_id = ub_id

    has_char_bedroom = any(
        r["room_role"] == "char_bedroom" for p in normalized_places for r in p["rooms"]
    )
    if not has_char_bedroom:
        cb_id = _dedupe_slug(f"{home_place_id}_char_bedroom", used_room_ids, max_len=48)
        cb_name = "Companion Bedroom" if language == "en" else "伙伴卧室"
        cb_desc = (
            "A warm independent bedroom prepared for a resident companion."
            if language == "en"
            else "为同居伙伴准备的独立卧室，采光柔和，留有自由布置的角落。"
        )
        home_rooms.append(
            {
                "id": cb_id,
                "floor_id": home_bedroom_fid,
                "name": cb_name,
                "description": cb_desc,
                "room_role": "char_bedroom",
                "auto_schedule_excluded": False,
                "room_x": None,
                "room_y": None,
                "icon": "BedSingle",
                "sort_order": len(home_rooms) + 1,
                "enabled": True,
                "bg_prompt": _synthesize_fallback_room_prompt(
                    place_name=home_place["name"],
                    room_name=cb_name,
                    room_role="char_bedroom",
                    room_desc=cb_desc,
                    visual_style=visual_style_prompt,
                    place_id=home_place_id,
                    room_id=cb_id,
                ),
            }
        )
        all_room_ids.add(cb_id)

    # 3. Anti-overlap coordinate clamping [12, 88] for places and per-floor rooms
    adjusted_place_coords = _deoverlap_coordinates(
        raw_place_coords, min_coord=12.0, max_coord=88.0, min_dist=18.0
    )
    for idx, (place, (mx, my)) in enumerate(zip(normalized_places, adjusted_place_coords), start=1):
        place["map_x"] = mx
        place["map_y"] = my
        place["sort_order"] = idx

        # De-overlap rooms per floor and finalize floorplan_prompt
        for floor in place["floors"]:
            fid = floor["id"]
            floor_rooms = [r for r in place["rooms"] if r["floor_id"] == fid]
            if floor_rooms:
                raw_rcoords = [(r["room_x"], r["room_y"]) for r in floor_rooms]
                fixed_rcoords = _deoverlap_coordinates(
                    raw_rcoords, min_coord=12.0, max_coord=88.0, min_dist=15.0
                )
                for room, (rx, ry) in zip(floor_rooms, fixed_rcoords):
                    room["room_x"] = rx
                    room["room_y"] = ry
            fallback_fp = _synthesize_fallback_floorplan_prompt(
                place_name=place["name"],
                place_category=place["category"],
                floor_name=floor["name"],
                rooms_on_floor=floor_rooms,
                visual_style=visual_style_prompt,
                place_id=place["id"],
                floor_id=fid,
            )
            floor["floorplan_prompt"] = _ensure_english_no_people_floorplan(
                floor.get("floorplan_prompt", ""), fallback_fp
            )

        for r_idx, room in enumerate(place["rooms"], start=1):
            room["sort_order"] = r_idx
            if room["room_x"] is None or room["room_y"] is None:
                room["room_x"] = 50.0
                room["room_y"] = 50.0
            if not room["floor_id"]:
                room["floor_id"] = home_default_fid

    # 4. Overview prompts
    fallback_day = _synthesize_fallback_overview_prompt(
        world_name=world_name,
        visual_style=visual_style_prompt,
        places=normalized_places,
        is_night=False,
        world_id=raw_world_id,
    )
    fallback_night = _synthesize_fallback_overview_prompt(
        world_name=world_name,
        visual_style=visual_style_prompt,
        places=normalized_places,
        is_night=True,
        world_id=raw_world_id,
    )
    overview = {
        "day_prompt": _ensure_english_no_people_scene(
            str(raw_overview.get("day_prompt") or ""), fallback_day
        ),
        "night_prompt": _ensure_english_no_people_scene(
            str(raw_overview.get("night_prompt") or ""), fallback_night
        ),
    }

    # 5. Worldbook entries (2..4 entries, valid scopes & trigger modes)
    valid_place_id_set = {p["id"] for p in normalized_places}
    worldbook_entries: list[dict[str, Any]] = []
    for entry in raw_wb[:6]:
        if not isinstance(entry, dict):
            continue
        wb_name = _clean_single_line(entry.get("name") or entry.get("title"), max_len=120)
        wb_content = _clean_multiline(entry.get("content"), max_len=4000)
        if not wb_name or not wb_content:
            continue
        raw_mode = str(entry.get("trigger_mode") or "keyword").strip().lower()
        if raw_mode == "always":
            raw_mode = "constant"
        trigger_mode = raw_mode if raw_mode in _VALID_WORLDBOOK_TRIGGER_MODES else "keyword"

        raw_kws = entry.get("keywords")
        if isinstance(raw_kws, list):
            keywords = [
                _clean_single_line(k, max_len=40)
                for k in raw_kws
                if _clean_single_line(k, max_len=40)
            ][:12]
        elif isinstance(raw_kws, str) and raw_kws.strip():
            keywords = [
                _clean_single_line(k, max_len=40)
                for k in re.split(r"[,，、;；\n]+", raw_kws)
                if _clean_single_line(k, max_len=40)
            ][:12]
        else:
            keywords = []
        if trigger_mode == "keyword" and not keywords:
            keywords = [wb_name]

        raw_prio = entry.get("priority", 100)
        try:
            priority = max(1, min(1000, int(raw_prio))) if not isinstance(raw_prio, bool) else 100
        except (TypeError, ValueError):
            priority = 100

        raw_sp = str(entry.get("scope_place_id") or "").strip()
        scope_place_id = place_id_map.get(raw_sp) if raw_sp else None
        if scope_place_id not in valid_place_id_set:
            scope_place_id = None

        raw_sr = str(entry.get("scope_room_id") or "").strip()
        scope_room_id = room_id_map.get(raw_sr) if raw_sr else None
        if scope_room_id not in all_room_ids:
            scope_room_id = None

        worldbook_entries.append(
            {
                "name": wb_name,
                "content": wb_content,
                "trigger_mode": trigger_mode,
                "keywords": keywords,
                "priority": priority,
                "enabled": bool(entry.get("enabled", True)),
                "scope_place_id": scope_place_id,
                "scope_room_id": scope_room_id,
            }
        )

    if len(worldbook_entries) < 2:
        default_entries = [
            {
                "name": f"{world_name} · 世界法则" if language == "zh" else f"{world_name} Lore",
                "content": world_prompt,
                "trigger_mode": "constant",
                "keywords": [world_name],
                "priority": 100,
                "enabled": True,
                "scope_place_id": None,
                "scope_room_id": None,
            },
            {
                "name": f"{world_name} · 地标导览" if language == "zh" else f"{world_name} Landmarks",
                "content": "；".join(
                    f"{p['name']}：{p['description'][:120]}" for p in normalized_places
                )[:1500],
                "trigger_mode": "keyword",
                "keywords": [p["name"] for p in normalized_places[:6]],
                "priority": 90,
                "enabled": True,
                "scope_place_id": None,
                "scope_room_id": None,
            },
        ]
        existing_names = {e["name"] for e in worldbook_entries}
        for item in default_entries:
            if len(worldbook_entries) >= 2:
                break
            if item["name"] not in existing_names:
                worldbook_entries.append(item)
                existing_names.add(item["name"])

    return {
        "format": "tide-town-world-pack",
        "schema_version": 1,
        "world": {
            "id": raw_world_id,
            "name": world_name,
            "badge_char": badge_char,
            "subtitle": subtitle,
            "genre_style": genre_style,
            "theme_key": eff_theme_key,
            "world_prompt": world_prompt,
            "visual_style_prompt": visual_style_prompt,
            "map_negative_prompt": map_negative_prompt,
            "home_place_id": home_place_id,
            "default_spawn_room_id": default_spawn_room_id,
            "user_bedroom_room_id": user_bedroom_room_id,
        },
        "overview": overview,
        "places": normalized_places,
        "worldbook_entries": worldbook_entries,
    }


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


async def _call_planner_llm(
    llm_client: Any,
    *,
    system_prompt: str,
    messages: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[Any, str]:
    """Call ``LLMClient.complete`` preferring ``utility_default`` with automatic fallback to ``chat_main``."""
    last_unconfigured: AppError | None = None
    for idx, purpose in enumerate(("utility_default", "chat_main")):
        call_manifest = {**manifest, "route_purpose": purpose}
        kwargs: dict[str, Any] = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": messages,
            "manifest": call_manifest,
        }
        if _accepts_kwarg(llm_client.complete, "params"):
            kwargs["params"] = {
                "temperature": _WORLD_PLAN_TEMPERATURE,
            }
        try:
            result = await llm_client.complete(**kwargs)
            return result, purpose
        except AppError as exc:
            if exc.code == "ERR_MODEL_ROUTE_UNCONFIGURED" and idx == 0:
                logger.info(
                    "World planner route 'utility_default' unconfigured; falling back to 'chat_main'"
                )
                last_unconfigured = exc
                continue
            raise
    assert last_unconfigured is not None
    raise last_unconfigured


async def ai_plan_world(
    concept: str,
    *,
    theme_key: str | None = None,
    visual_style_hint: str | None = None,
    place_count: int = 4,
    language: str = "zh",
    llm_client: Any = None,
    container: Any = None,
    db: Any = None,
) -> dict[str, Any]:
    """Plan a complete ``tide-town-world-pack`` (v1) draft from a natural-language world concept."""
    if not isinstance(concept, str) or not concept.strip():
        raise AppError(
            "ERR_INVALID_WORLD_CONCEPT",
            "世界观创意描述不能为空",
            status_code=400,
        )
    cleaned_concept = concept.strip()
    if len(cleaned_concept) > _WORLD_CONCEPT_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_WORLD_CONCEPT",
            f"世界观创意描述不能超过 {_WORLD_CONCEPT_MAX_CHARS} 字",
            status_code=400,
            detail={"max_chars": _WORLD_CONCEPT_MAX_CHARS, "length": len(cleaned_concept)},
        )

    if isinstance(place_count, bool):
        clamped_place_count = 4
    else:
        try:
            clamped_place_count = max(_PLACE_COUNT_MIN, min(_PLACE_COUNT_MAX, int(place_count)))
        except (TypeError, ValueError):
            clamped_place_count = 4

    cleaned_theme: str | None = None
    if theme_key is not None and str(theme_key).strip():
        cand = str(theme_key).strip().lower()
        if cand not in ALLOWED_THEME_KEYS:
            raise AppError(
                "ERR_INVALID_THEME_KEY",
                f"不支持的主题皮肤：{theme_key}",
                status_code=400,
                detail={"allowed": list(ALLOWED_THEME_KEYS)},
            )
        cleaned_theme = cand

    cleaned_style_hint = (
        visual_style_hint.strip()[:500]
        if isinstance(visual_style_hint, str) and visual_style_hint.strip()
        else None
    )
    eff_language = "en" if str(language or "zh").strip().lower().startswith("en") else "zh"

    client = llm_client or (getattr(container, "llm_client", None) if container is not None else None)
    if client is None:
        raise AppError(
            "ERR_LLM_NOT_CONFIGURED",
            "模型客户端尚未初始化，请先在「模型与路线」中配置可用模型",
            status_code=503,
        )

    system_prompt = _build_world_planner_system_prompt(
        place_count=clamped_place_count,
        theme_key=cleaned_theme,
        visual_style_hint=cleaned_style_hint,
        language=eff_language,
    )
    user_parts = [f"世界观创意描述：\n{cleaned_concept}"]
    user_parts.append(f"期望场所数量：{clamped_place_count}")
    if cleaned_theme:
        user_parts.append(f"指定界面主题：{cleaned_theme}")
    if cleaned_style_hint:
        user_parts.append(f"期望生图画风：{cleaned_style_hint}")
    user_parts.append("请直接输出完整、可解析的纯 JSON 对象。")
    initial_user_msg = "\n\n".join(user_parts)

    messages: list[dict[str, Any]] = [{"role": "user", "content": initial_user_msg}]
    last_error = ""
    parsed_draft: dict[str, Any] | None = None

    for attempt in range(1, 3):
        llm_res, used_purpose = await _call_planner_llm(
            client,
            system_prompt=system_prompt,
            messages=messages,
            manifest={
                "task": "world_ai_plan",
                "attempt": attempt,
                "place_count": clamped_place_count,
                "language": eff_language,
            },
        )
        raw_content = str(getattr(llm_res, "content", "") or "")
        try:
            candidate = _extract_json_object_tolerant(raw_content)
        except ValueError as exc:
            last_error = f"JSON 解析失败：{exc}"
            logger.warning(
                "ai_plan_world attempt %d (%s) JSON parse failed: %s (preview=%r)",
                attempt,
                used_purpose,
                exc,
                raw_content[:200],
            )
            if attempt == 1:
                messages = [
                    {"role": "user", "content": initial_user_msg},
                    {"role": "assistant", "content": raw_content[:4000] or "(empty)"},
                    {
                        "role": "user",
                        "content": (
                            f"你上一次的输出无法解析为合法 JSON（原因：{exc}）。\n"
                            "请严格修复格式问题，仅输出一个完整的纯 JSON 对象，不要包含任何 Markdown 代码块或额外解释。"
                        ),
                    },
                ]
                continue
            break

        val_errors = _validate_raw_world_pack_draft(
            candidate, expected_place_count=clamped_place_count
        )
        if val_errors:
            last_error = "；".join(val_errors)
            logger.warning(
                "ai_plan_world attempt %d (%s) structure validation failed: %s",
                attempt,
                used_purpose,
                last_error,
            )
            if attempt == 1:
                messages = [
                    {"role": "user", "content": initial_user_msg},
                    {"role": "assistant", "content": raw_content[:4000]},
                    {
                        "role": "user",
                        "content": (
                            "你上一次生成的 JSON 缺少必要字段或结构不完整：\n"
                            + "\n".join(f"- {err}" for err in val_errors)
                            + f"\n请补全所有必填字段（含 {clamped_place_count} 个场所、完整楼层与房间及英文生图提示词），仅输出修复后的纯 JSON 对象。"
                        ),
                    },
                ]
                continue
            break

        parsed_draft = candidate
        break

    if parsed_draft is None:
        raise AppError(
            "ERR_WORLD_AI_PLAN_FAILED",
            f"AI 世界规划生成失败（已自动纠错重试 1 次）：{last_error or '返回结构无效'}",
            status_code=502,
            detail={"reason": last_error},
        )

    return _normalize_and_harden_world_pack(
        parsed_draft,
        concept=cleaned_concept,
        theme_key=cleaned_theme,
        visual_style_hint=cleaned_style_hint,
        place_count=clamped_place_count,
        language=eff_language,
    )


# ---------------------------------------------------------------------------
# Internal Service Resolution & World / Asset Helpers (Lazy Imports)
# ---------------------------------------------------------------------------


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _call_with_supported_kwargs(fn: Any, /, *args: Any, **kwargs: Any) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _resolve_runtime_services(
    *,
    container: Any = None,
    db: Any = None,
    settings: Any = None,
    world_service: Any = None,
    map_service: Any = None,
    image_gen_service: Any = None,
    ws_hub: Any = None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Lazily resolve ``(db, settings, world_service, map_service, image_gen_service, ws_hub)``."""
    eff_ws_hub = ws_hub or (getattr(container, "ws_hub", None) if container is not None else None)
    eff_db = (
        db
        or (getattr(container, "db", None) if container is not None else None)
        or (getattr(world_service, "db", None) if world_service is not None else None)
        or (getattr(map_service, "db", None) if map_service is not None else None)
        or (getattr(image_gen_service, "db", None) if image_gen_service is not None else None)
    )
    eff_settings = (
        settings
        or (getattr(container, "settings", None) if container is not None else None)
        or (getattr(world_service, "settings", None) if world_service is not None else None)
        or (getattr(map_service, "settings", None) if map_service is not None else None)
        or (
            getattr(image_gen_service, "settings", None)
            if image_gen_service is not None
            else None
        )
    )
    eff_secrets = getattr(container, "secrets", None) if container is not None else None

    eff_img_svc = image_gen_service or (
        getattr(container, "image_gen_service", None) if container is not None else None
    )
    if eff_img_svc is None and eff_db is not None and eff_settings is not None:
        from app.image_gen.service import ImageGenService

        eff_img_svc = ImageGenService(db=eff_db, settings=eff_settings, secrets=eff_secrets)

    eff_map_svc = map_service or (
        getattr(container, "map_service", None) if container is not None else None
    )
    if eff_map_svc is None and eff_db is not None and eff_settings is not None:
        from app.world.map_service import MapService

        eff_map_svc = MapService(db=eff_db, settings=eff_settings, ws_hub=eff_ws_hub)

    eff_world_svc = world_service or (
        getattr(container, "world_service", None) if container is not None else None
    )
    if eff_world_svc is None and eff_db is not None and eff_settings is not None:
        try:
            from app.world.world_service import WorldService
        except ImportError:
            eff_world_svc = None
        else:
            eff_world_svc = _call_with_supported_kwargs(
                WorldService,
                db=eff_db,
                settings=eff_settings,
                map_service=eff_map_svc,
                ws_hub=eff_ws_hub,
                transit_service=getattr(container, "transit_service", None)
                if container is not None
                else None,
            )

    return eff_db, eff_settings, eff_world_svc, eff_map_svc, eff_img_svc, eff_ws_hub


async def _ensure_image_gen_configured(
    image_gen_service: Any,
    *,
    backend_override: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Verify image generation is enabled and target channel has credentials; return ``(backend, public_cfg)``."""
    if image_gen_service is None:
        raise ValueError(_IMAGE_GEN_NOT_CONFIGURED_MSG)

    pub_cfg = await _maybe_await(image_gen_service.get_public_config())
    if not isinstance(pub_cfg, dict):
        raise ValueError(_IMAGE_GEN_NOT_CONFIGURED_MSG)

    enabled = bool(pub_cfg.get("enabled", False))
    configured = pub_cfg.get("configured_backends")
    configured_map: dict[str, bool] = (
        {str(k): bool(v) for k, v in configured.items()}
        if isinstance(configured, dict)
        else {}
    )
    has_any_configured = any(configured_map.values())

    if not enabled or not has_any_configured:
        raise ValueError(_IMAGE_GEN_NOT_CONFIGURED_MSG)

    req_backend = (backend_override or "").strip().lower() if isinstance(backend_override, str) else ""
    active_backend = str(pub_cfg.get("active_backend") or "sta1n").strip().lower() or "sta1n"

    if req_backend:
        if req_backend not in IMAGE_GEN_BACKENDS:
            raise AppError(
                "ERR_IMAGE_GEN_UNSUPPORTED_BACKEND",
                f"不支持的生图渠道：{req_backend}",
                status_code=400,
                detail={"allowed": list(IMAGE_GEN_BACKENDS)},
            )
        if not configured_map.get(req_backend, False):
            raise ValueError(
                f"IMAGE_GEN_NOT_CONFIGURED: 指定的生图渠道 {req_backend} 尚未配置凭证，可先在生图设置中配置或切换渠道"
            )
        return req_backend, pub_cfg

    if configured_map.get(active_backend, False):
        return active_backend, pub_cfg

    raise ValueError(
        f"IMAGE_GEN_NOT_CONFIGURED: 当前生图渠道 {active_backend} 尚未配置凭证，可先在生图设置中配置或切换已配置渠道"
    )


async def _load_world_detail(
    world_service: Any,
    map_service: Any,
    world_id: str,
) -> dict[str, Any]:
    """Load world metadata + nested ``places[]`` (each with ``floors[]`` and ``rooms[]``)."""
    clean_world_id = (world_id or "").strip()
    if not clean_world_id:
        raise AppError("ERR_INVALID_WORLD_ID", "world_id 不能为空", status_code=400)

    world: dict[str, Any] | None = None
    if world_service is not None and callable(getattr(world_service, "get_world", None)):
        world = await _maybe_await(
            _call_with_supported_kwargs(
                world_service.get_world, clean_world_id, include_places=True
            )
        )
    if not isinstance(world, dict):
        raise AppError(
            "ERR_WORLD_NOT_FOUND",
            f"世界不存在：{clean_world_id}",
            status_code=404,
            detail={"world_id": clean_world_id},
        )

    result = dict(world)
    if not isinstance(result.get("places"), list):
        places: list[dict[str, Any]] = []
        if map_service is not None and callable(
            getattr(map_service, "list_places_with_rooms", None)
        ):
            listed = await _maybe_await(
                _call_with_supported_kwargs(
                    map_service.list_places_with_rooms,
                    world_id=clean_world_id,
                    include_disabled=True,
                )
            )
            if isinstance(listed, dict) and isinstance(listed.get("places"), list):
                places = listed["places"]
            elif isinstance(listed, list):
                places = listed
        result["places"] = places
    return result


async def _read_generated_image_bytes(
    image_gen_service: Any,
    gen_result: dict[str, Any],
) -> tuple[bytes, str, str]:
    """Extract ``(raw_bytes, mime, ext)`` from an ``ImageGenService.generate_image`` result."""
    inline_bytes = gen_result.get("image_bytes") or gen_result.get("raw_bytes")
    if isinstance(inline_bytes, (bytes, bytearray)) and inline_bytes:
        mime = str(gen_result.get("mime_type") or "image/png")
        ext = str(gen_result.get("file_ext") or _ext_from_mime(mime)).lstrip(".") or "png"
        return bytes(inline_bytes), mime, ext

    gen_asset_id = str(gen_result.get("asset_id") or "").strip()
    if not gen_asset_id:
        raise AppError(
            "ERR_IMAGE_GEN_EMPTY_RESULT",
            "生图引擎未返回有效的图片资产 ID",
            status_code=502,
        )

    raw_bytes: bytes | None = None
    mime = str(gen_result.get("mime_type") or "image/png")

    read_fn = getattr(image_gen_service, "read_asset_bytes", None)
    if callable(read_fn):
        loaded = await _maybe_await(read_fn(gen_asset_id))
        if isinstance(loaded, tuple) and len(loaded) >= 2 and loaded[0]:
            raw_bytes = bytes(loaded[0])
            mime = str(loaded[1] or mime)

    if not raw_bytes:
        load_fn = getattr(image_gen_service, "load_asset", None)
        if callable(load_fn):
            loaded = await _maybe_await(load_fn(gen_asset_id))
            if isinstance(loaded, tuple) and len(loaded) >= 2 and loaded[0]:
                raw_bytes = bytes(loaded[0])
                mime = str(loaded[1] or mime)

    if not raw_bytes:
        raise AppError(
            "ERR_IMAGE_GEN_EMPTY_RESULT",
            f"读取生成图片字节失败：{gen_asset_id}",
            status_code=502,
        )

    ext = str(gen_result.get("file_ext") or _ext_from_mime(mime)).lstrip(".") or "png"
    return raw_bytes, mime, ext


def _ext_from_mime(mime: str) -> str:
    low = (mime or "").lower()
    if "jpeg" in low or "jpg" in low:
        return "jpg"
    if "webp" in low:
        return "webp"
    if "gif" in low:
        return "gif"
    return "png"


async def _persist_asset_prompt(
    *,
    db: Any,
    map_service: Any,
    world_id: str,
    role: str,
    target_id: str | None,
    floor_id: str | None,
    prompt_text: str,
) -> None:
    """Sync the used prompt back to ``worlds.map_config_json`` / ``town_places`` / ``rooms``."""
    clean_prompt = (prompt_text or "").strip()
    if not clean_prompt:
        return

    try:
        if role in ("town_bg", "town_bg_night"):
            if db is None:
                return
            prompt_key = "day_prompt" if role == "town_bg" else "night_prompt"
            now = utc_now_iso()
            async with db.write_transaction() as conn:
                async with conn.execute(
                    "SELECT map_config_json FROM worlds WHERE id = ?",
                    (world_id,),
                ) as cur:
                    row = await cur.fetchone()
                if row is None:
                    return
                try:
                    cfg = json.loads(row["map_config_json"] or "{}")
                    if not isinstance(cfg, dict):
                        cfg = {}
                except (TypeError, ValueError):
                    cfg = {}
                cfg[prompt_key] = clean_prompt
                await conn.execute(
                    "UPDATE worlds SET map_config_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(cfg, ensure_ascii=False), now, world_id),
                )

                # Sync active world's mirrored system_config.town_map_config if active
                async with conn.execute(
                    "SELECT value_json FROM system_config WHERE key = 'active_world_id'"
                ) as cur:
                    active_row = await cur.fetchone()
                active_wid = None
                if active_row is not None:
                    try:
                        active_wid = json.loads(active_row["value_json"])
                    except (TypeError, ValueError):
                        active_wid = str(active_row["value_json"] or "").strip('"')
                if active_wid == world_id:
                    async with conn.execute(
                        "SELECT value_json FROM system_config WHERE key = 'town_map_config'"
                    ) as cur:
                        tmc_row = await cur.fetchone()
                    tmc: dict[str, Any] = {}
                    if tmc_row is not None:
                        try:
                            parsed = json.loads(tmc_row["value_json"] or "{}")
                            if isinstance(parsed, dict):
                                tmc = parsed
                        except (TypeError, ValueError):
                            tmc = {}
                    tmc[prompt_key] = clean_prompt
                    await conn.execute(
                        """
                        INSERT INTO system_config (key, value_json, updated_at)
                        VALUES ('town_map_config', ?, ?)
                        ON CONFLICT(key) DO UPDATE SET
                            value_json = excluded.value_json,
                            updated_at = excluded.updated_at
                        """,
                        (json.dumps(tmc, ensure_ascii=False), now),
                    )
            return

        if role == "place_cover" and target_id:
            if db is not None:
                await db.execute_write(
                    "UPDATE town_places SET cover_prompt = ? WHERE id = ?",
                    (clean_prompt, target_id),
                )
            elif map_service is not None and callable(getattr(map_service, "update_place", None)):
                await _maybe_await(
                    map_service.update_place(target_id, {"cover_prompt": clean_prompt})
                )
            return

        if role == "room_bg" and target_id:
            if db is not None:
                await db.execute_write(
                    "UPDATE rooms SET bg_prompt = ? WHERE id = ?",
                    (clean_prompt, target_id),
                )
            elif map_service is not None and callable(getattr(map_service, "update_room", None)):
                await _maybe_await(
                    map_service.update_room(target_id, {"bg_prompt": clean_prompt})
                )
            return

        if role == "place_floorplan" and target_id and floor_id:
            if db is None:
                return
            clean_fid = floor_id.strip().lower()
            async with db.write_transaction() as conn:
                async with conn.execute(
                    "SELECT floors_json FROM town_places WHERE id = ?",
                    (target_id,),
                ) as cur:
                    row = await cur.fetchone()
                if row is None:
                    return
                try:
                    floors = json.loads(row["floors_json"] or "[]")
                except (TypeError, ValueError):
                    return
                if not isinstance(floors, list):
                    return
                updated = False
                for entry in floors:
                    if (
                        isinstance(entry, dict)
                        and str(entry.get("id") or "").strip().lower() == clean_fid
                    ):
                        entry["floorplan_prompt"] = clean_prompt
                        updated = True
                        break
                if updated:
                    await conn.execute(
                        "UPDATE town_places SET floors_json = ? WHERE id = ?",
                        (json.dumps(floors, ensure_ascii=False), target_id),
                    )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to sync generated prompt for world=%s role=%s target=%s floor=%s: %s",
            world_id,
            role,
            target_id,
            floor_id,
            exc,
        )


def _resolve_target_and_base_prompt(
    world: dict[str, Any],
    *,
    role: str,
    target_id: str | None,
    floor_id: str | None,
    explicit_prompt: str | None,
) -> tuple[str | None, str | None, str]:
    """Validate target exists inside ``world`` and resolve ``(target_id, floor_id, base_prompt)``."""
    world_id = str(world.get("id") or "")
    world_name = str(world.get("name") or world_id or "World")
    theme_key = str(world.get("theme_key") or "warm_paper")
    visual_style = str(world.get("visual_style_prompt") or "").strip() or (
        _THEME_DEFAULT_VISUAL_STYLE.get(theme_key, "")
    )
    map_config = world.get("map_config") if isinstance(world.get("map_config"), dict) else {}
    places = world.get("places") if isinstance(world.get("places"), list) else []

    clean_explicit = explicit_prompt.strip() if isinstance(explicit_prompt, str) and explicit_prompt.strip() else ""

    if role in ("town_bg", "town_bg_night"):
        saved_key = "day_prompt" if role == "town_bg" else "night_prompt"
        saved_prompt = str(map_config.get(saved_key) or "").strip()
        base_prompt = (
            clean_explicit
            or saved_prompt
            or _synthesize_fallback_overview_prompt(
                world_name=world_name,
                visual_style=visual_style,
                places=places,
                is_night=(role == "town_bg_night"),
                world_id=world_id,
            )
        )
        return None, None, base_prompt

    if role == "place_cover":
        clean_tid = (target_id or "").strip()
        if not clean_tid:
            raise AppError(
                "ERR_INVALID_ASSET_TARGET",
                "生成地点封面时必须指定 target_id（地点 ID）",
                status_code=400,
            )
        place = next((p for p in places if str(p.get("id") or "") == clean_tid), None)
        if place is None:
            raise AppError(
                "ERR_PLACE_NOT_FOUND",
                f"地点不存在于世界 {world_id}：{clean_tid}",
                status_code=404,
                detail={"world_id": world_id, "target_id": clean_tid},
            )
        saved_prompt = str(place.get("cover_prompt") or "").strip()
        base_prompt = (
            clean_explicit
            or saved_prompt
            or _synthesize_fallback_cover_prompt(
                place_name=str(place.get("name") or clean_tid),
                place_category=str(place.get("category") or "public"),
                place_desc=str(place.get("description") or ""),
                visual_style=visual_style,
                place_id=clean_tid,
            )
        )
        return clean_tid, None, base_prompt

    if role == "place_floorplan":
        clean_tid = (target_id or "").strip()
        if not clean_tid:
            raise AppError(
                "ERR_INVALID_ASSET_TARGET",
                "生成楼层平面图时必须指定 target_id（地点 ID）",
                status_code=400,
            )
        place = next((p for p in places if str(p.get("id") or "") == clean_tid), None)
        if place is None:
            raise AppError(
                "ERR_PLACE_NOT_FOUND",
                f"地点不存在于世界 {world_id}：{clean_tid}",
                status_code=404,
                detail={"world_id": world_id, "target_id": clean_tid},
            )
        floors = place.get("floors") if isinstance(place.get("floors"), list) else []
        if not floors:
            floors = [{"id": "1f", "name": "一楼", "floorplan_prompt": ""}]
        req_fid = floor_id.strip().lower() if isinstance(floor_id, str) and floor_id.strip() else ""
        if req_fid:
            floor = next(
                (f for f in floors if str(f.get("id") or "").strip().lower() == req_fid),
                None,
            )
            if floor is None:
                raise AppError(
                    "ERR_FLOOR_NOT_FOUND",
                    f"目标楼层不存在于地点 {clean_tid}：{req_fid}",
                    status_code=404,
                    detail={"world_id": world_id, "target_id": clean_tid, "floor_id": req_fid},
                )
        else:
            floor = next(
                (f for f in floors if str(f.get("id") or "").strip().lower() == "1f"),
                floors[0],
            )
        eff_fid = str(floor.get("id") or "1f").strip().lower()
        place_rooms = place.get("rooms") if isinstance(place.get("rooms"), list) else []
        floor_rooms = [
            r for r in place_rooms if str(r.get("floor_id") or "").strip().lower() == eff_fid
        ]
        saved_prompt = str(floor.get("floorplan_prompt") or "").strip()
        base_prompt = (
            clean_explicit
            or saved_prompt
            or _synthesize_fallback_floorplan_prompt(
                place_name=str(place.get("name") or clean_tid),
                place_category=str(place.get("category") or "public"),
                floor_name=str(floor.get("name") or eff_fid.upper()),
                rooms_on_floor=floor_rooms,
                visual_style=visual_style,
                place_id=clean_tid,
                floor_id=eff_fid,
            )
        )
        return clean_tid, eff_fid, base_prompt

    # role == "room_bg"
    clean_tid = (target_id or "").strip()
    if not clean_tid:
        raise AppError(
            "ERR_INVALID_ASSET_TARGET",
            "生成房间背景时必须指定 target_id（房间 ID）",
            status_code=400,
        )
    found_place: dict[str, Any] | None = None
    found_room: dict[str, Any] | None = None
    for place in places:
        for room in place.get("rooms") or []:
            if str(room.get("id") or "") == clean_tid:
                found_place = place
                found_room = room
                break
        if found_room is not None:
            break
    if found_room is None or found_place is None:
        raise AppError(
            "ERR_ROOM_NOT_FOUND",
            f"房间不存在于世界 {world_id}：{clean_tid}",
            status_code=404,
            detail={"world_id": world_id, "target_id": clean_tid},
        )
    saved_prompt = str(found_room.get("bg_prompt") or "").strip()
    base_prompt = (
        clean_explicit
        or saved_prompt
        or _synthesize_fallback_room_prompt(
            place_name=str(found_place.get("name") or found_place.get("id") or ""),
            room_name=str(found_room.get("name") or clean_tid),
            room_role=str(found_room.get("room_role") or "general"),
            room_desc=str(found_room.get("description") or ""),
            visual_style=visual_style,
            place_id=str(found_place.get("id") or ""),
            room_id=clean_tid,
        )
    )
    return clean_tid, None, base_prompt


# ---------------------------------------------------------------------------
# Single World Asset Generation
# ---------------------------------------------------------------------------


async def generate_single_world_asset(
    world_id: str,
    *,
    role: str,
    target_id: str | None = None,
    floor_id: str | None = None,
    prompt: str | None = None,
    negative_prompt: str | None = None,
    backend_override: str | None = None,
    container: Any = None,
    db: Any = None,
    settings: Any = None,
    world_service: Any = None,
    map_service: Any = None,
    image_gen_service: Any = None,
    ws_hub: Any = None,
) -> dict[str, Any]:
    """Generate one map asset for ``world_id`` and persist it directly into world-isolated ``map-assets/``."""
    clean_world_id = (world_id or "").strip()
    if not clean_world_id:
        raise AppError("ERR_INVALID_WORLD_ID", "world_id 不能为空", status_code=400)
    clean_role = (role or "").strip()
    if clean_role not in ALL_MAP_ASSET_ROLES:
        raise AppError(
            "ERR_INVALID_ASSET_ROLE",
            f"不支持的地图资产类型：{role}",
            status_code=400,
            detail={"allowed": sorted(ALL_MAP_ASSET_ROLES)},
        )

    eff_db, _eff_settings, eff_world_svc, eff_map_svc, eff_img_svc, _eff_ws_hub = (
        _resolve_runtime_services(
            container=container,
            db=db,
            settings=settings,
            world_service=world_service,
            map_service=map_service,
            image_gen_service=image_gen_service,
            ws_hub=ws_hub,
        )
    )

    if eff_map_svc is None:
        raise AppError(
            "ERR_SERVICE_UNAVAILABLE",
            "地图服务尚未初始化，无法保存生成的地图资产",
            status_code=503,
        )

    # 1. Fail-fast check: image generation must be enabled & configured
    target_backend, _pub_cfg = await _ensure_image_gen_configured(
        eff_img_svc, backend_override=backend_override
    )

    # 2. Load world & resolve prompt
    world = await _load_world_detail(eff_world_svc, eff_map_svc, clean_world_id)
    eff_target_id, eff_floor_id, base_prompt = _resolve_target_and_base_prompt(
        world,
        role=clean_role,
        target_id=target_id,
        floor_id=floor_id,
        explicit_prompt=prompt,
    )

    world_visual_style = str(world.get("visual_style_prompt") or "").strip()
    world_neg = str(world.get("map_negative_prompt") or "").strip()
    extra_neg = ", ".join(
        part
        for part in (
            world_neg,
            negative_prompt.strip() if isinstance(negative_prompt, str) else "",
        )
        if part
    )

    overrides = build_map_generation_overrides(
        clean_role,
        world_visual_style=world_visual_style,
        world_negative_prompt=extra_neg,
        backend=target_backend,
    )
    final_prompt = augment_prompt_for_backend(base_prompt, target_backend, clean_role)
    gen_kind = _ROLE_TO_IMAGE_GEN_KIND[clean_role]

    # 3. Generate via ImageGenService with strict map overrides
    gen_result = await _maybe_await(
        _call_with_supported_kwargs(
            eff_img_svc.generate_image,
            final_prompt,
            backend_override=target_backend,
            negative_prompt=overrides["negative_prompt"],
            overrides=overrides,
            kind=gen_kind,
        )
    )
    if not isinstance(gen_result, dict):
        raise AppError(
            "ERR_IMAGE_GEN_EMPTY_RESULT",
            "生图引擎返回结构异常",
            status_code=502,
        )

    raw_bytes, _mime, ext = await _read_generated_image_bytes(eff_img_svc, gen_result)
    gen_asset_id = str(gen_result.get("asset_id") or f"world_{secrets.token_hex(6)}")
    filename = f"{gen_asset_id}.{ext}"

    # 4. Persist immediately into world-isolated map-assets/{world_id}/ (outside gallery LRU)
    saved = await _maybe_await(
        _call_with_supported_kwargs(
            eff_map_svc.save_map_asset,
            filename=filename,
            content_bytes=raw_bytes,
            role=clean_role,
            target_id=eff_target_id,
            floor_id=eff_floor_id,
            world_id=clean_world_id,
        )
    )
    if not isinstance(saved, dict):
        saved = {}

    # 5. Persist prompt back to world / place / floor / room
    await _persist_asset_prompt(
        db=eff_db,
        map_service=eff_map_svc,
        world_id=clean_world_id,
        role=clean_role,
        target_id=eff_target_id,
        floor_id=eff_floor_id,
        prompt_text=base_prompt,
    )

    asset_id = str(saved.get("asset_id") or "")
    asset_url = str(saved.get("url") or saved.get("image_url") or "")
    prompt_used = str(gen_result.get("final_prompt") or final_prompt)
    backend_used = str(gen_result.get("backend") or target_backend)

    return {
        "role": clean_role,
        "target_id": eff_target_id,
        "floor_id": eff_floor_id,
        "asset_id": asset_id,
        "asset_url": asset_url,
        "prompt_used": prompt_used,
        "backend_used": backend_used,
    }


# ---------------------------------------------------------------------------
# Best-Effort WebSocket Broadcast Helper
# ---------------------------------------------------------------------------


async def _broadcast_ws_best_effort(
    ws_hub: Any,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    """Broadcast a WS event safely, ignoring missing hub, dead clients, or event-loop errors."""
    if ws_hub is None:
        return
    broadcast_fn = getattr(ws_hub, "broadcast", None)
    if not callable(broadcast_fn):
        return

    safe_payload = copy.deepcopy(payload)
    try:
        use_single_dict = False
        try:
            sig = inspect.signature(broadcast_fn)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
            )
            if not has_varargs and len(positional) == 1:
                use_single_dict = True
        except (TypeError, ValueError):
            use_single_dict = False

        if use_single_dict:
            res = broadcast_fn({"type": event_type, "payload": safe_payload, **safe_payload})
        else:
            res = broadcast_fn(event_type, safe_payload)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:  # noqa: BLE001
        logger.warning("Best-effort WS broadcast(%s) failed: %s", event_type, exc)


# ---------------------------------------------------------------------------
# Batch Map Asset Generation Queue (WorldAssetJobManager)
# ---------------------------------------------------------------------------


def _item_already_has_asset(
    world: dict[str, Any],
    *,
    role: str,
    target_id: str | None,
    floor_id: str | None,
) -> bool:
    """Check whether a world asset slot already has a non-SVG image."""
    map_config = world.get("map_config") if isinstance(world.get("map_config"), dict) else {}
    places = world.get("places") if isinstance(world.get("places"), list) else []

    if role == "town_bg":
        return (
            str(map_config.get("bg_mode") or "svg") != "svg"
            and bool(map_config.get("bg_image_url"))
        )
    if role == "town_bg_night":
        return (
            str(map_config.get("bg_mode") or "svg") != "svg"
            and bool(map_config.get("bg_night_image_url"))
        )
    if role == "place_cover" and target_id:
        place = next((p for p in places if str(p.get("id") or "") == target_id), None)
        return bool(place and place.get("cover_image_url"))
    if role == "place_floorplan" and target_id:
        place = next((p for p in places if str(p.get("id") or "") == target_id), None)
        if place is None:
            return False
        floors = place.get("floors") if isinstance(place.get("floors"), list) else []
        req_fid = (floor_id or "1f").strip().lower()
        floor = next(
            (f for f in floors if str(f.get("id") or "").strip().lower() == req_fid),
            None,
        )
        return bool(
            floor
            and str(floor.get("bg_mode") or "svg") != "svg"
            and bool(floor.get("image_url"))
        )
    if role == "room_bg" and target_id:
        for place in places:
            for room in place.get("rooms") or []:
                if str(room.get("id") or "") == target_id:
                    return bool(room.get("bg_image_url"))
    return False


def _collect_batch_targets(
    world: dict[str, Any],
    *,
    include_overview: bool,
    include_floorplans: bool,
    include_rooms: bool,
    targets: list[dict[str, Any]] | None,
    overwrite_existing: bool,
) -> tuple[list[dict[str, Any]], int]:
    """Collect batch generation items and count skipped already-populated slots."""
    world_name = str(world.get("name") or world.get("id") or "世界")
    places = world.get("places") if isinstance(world.get("places"), list) else []

    candidates: list[dict[str, Any]] = []
    if targets is not None:
        if not isinstance(targets, list):
            raise AppError(
                "ERR_INVALID_BATCH_TARGETS",
                "targets 必须为数组",
                status_code=400,
            )
        for idx, raw_item in enumerate(targets):
            if not isinstance(raw_item, dict):
                raise AppError(
                    "ERR_INVALID_BATCH_TARGETS",
                    f"targets[{idx}] 必须为对象",
                    status_code=400,
                )
            item_role = str(raw_item.get("role") or "").strip()
            if item_role not in ALL_MAP_ASSET_ROLES:
                raise AppError(
                    "ERR_INVALID_ASSET_ROLE",
                    f"targets[{idx}] 包含不支持的资产类型：{item_role}",
                    status_code=400,
                    detail={"allowed": sorted(ALL_MAP_ASSET_ROLES)},
                )
            raw_tid = raw_item.get("target_id")
            raw_fid = raw_item.get("floor_id")
            eff_tid, eff_fid, _ = _resolve_target_and_base_prompt(
                world,
                role=item_role,
                target_id=str(raw_tid) if raw_tid is not None else None,
                floor_id=str(raw_fid) if raw_fid is not None else None,
                explicit_prompt=raw_item.get("prompt"),
            )
            label = str(raw_item.get("label") or "").strip() or _default_item_label(
                world, role=item_role, target_id=eff_tid, floor_id=eff_fid
            )
            candidates.append(
                {
                    "role": item_role,
                    "target_id": eff_tid,
                    "floor_id": eff_fid,
                    "label": label,
                    "prompt": raw_item.get("prompt"),
                    "negative_prompt": raw_item.get("negative_prompt"),
                }
            )
    else:
        if include_overview:
            candidates.append(
                {
                    "role": "town_bg",
                    "target_id": None,
                    "floor_id": None,
                    "label": f"{world_name} · 日间总览",
                    "prompt": None,
                    "negative_prompt": None,
                }
            )
            candidates.append(
                {
                    "role": "town_bg_night",
                    "target_id": None,
                    "floor_id": None,
                    "label": f"{world_name} · 夜间总览",
                    "prompt": None,
                    "negative_prompt": None,
                }
            )

        for place in places:
            if not place.get("enabled", True):
                continue
            pid = str(place.get("id") or "")
            pname = str(place.get("name") or pid)
            if include_floorplans:
                for floor in place.get("floors") or []:
                    fid = str(floor.get("id") or "").strip().lower()
                    fname = str(floor.get("name") or fid.upper())
                    if not fid:
                        continue
                    candidates.append(
                        {
                            "role": "place_floorplan",
                            "target_id": pid,
                            "floor_id": fid,
                            "label": f"{pname} · {fname}平面图",
                            "prompt": None,
                            "negative_prompt": None,
                        }
                    )
            if include_rooms:
                for room in place.get("rooms") or []:
                    if not room.get("enabled", True):
                        continue
                    rid = str(room.get("id") or "")
                    rname = str(room.get("name") or rid)
                    if not rid:
                        continue
                    candidates.append(
                        {
                            "role": "room_bg",
                            "target_id": rid,
                            "floor_id": None,
                            "label": f"{pname} · {rname}",
                            "prompt": None,
                            "negative_prompt": None,
                        }
                    )

    selected: list[dict[str, Any]] = []
    skipped = 0
    seen_keys: set[tuple[str, str | None, str | None]] = set()
    for cand in candidates:
        dedupe_key = (cand["role"], cand["target_id"], cand["floor_id"])
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        if not overwrite_existing and _item_already_has_asset(
            world,
            role=cand["role"],
            target_id=cand["target_id"],
            floor_id=cand["floor_id"],
        ):
            skipped += 1
            continue
        selected.append(cand)

    return selected, skipped


def _default_item_label(
    world: dict[str, Any],
    *,
    role: str,
    target_id: str | None,
    floor_id: str | None,
) -> str:
    world_name = str(world.get("name") or world.get("id") or "世界")
    if role == "town_bg":
        return f"{world_name} · 日间总览"
    if role == "town_bg_night":
        return f"{world_name} · 夜间总览"
    places = world.get("places") if isinstance(world.get("places"), list) else []
    if role == "place_cover":
        place = next((p for p in places if str(p.get("id") or "") == target_id), None)
        pname = str(place.get("name") or target_id) if place else str(target_id or "")
        return f"{pname} · 场所封面"
    if role == "place_floorplan":
        place = next((p for p in places if str(p.get("id") or "") == target_id), None)
        pname = str(place.get("name") or target_id) if place else str(target_id or "")
        fname = str(floor_id or "1f").upper()
        if place:
            floor = next(
                (
                    f
                    for f in place.get("floors") or []
                    if str(f.get("id") or "").strip().lower() == str(floor_id or "").strip().lower()
                ),
                None,
            )
            if floor and floor.get("name"):
                fname = str(floor["name"])
        return f"{pname} · {fname}平面图"
    if role == "room_bg":
        for place in places:
            for room in place.get("rooms") or []:
                if str(room.get("id") or "") == target_id:
                    return f"{place.get('name') or place.get('id')} · {room.get('name') or target_id}"
        return f"房间 · {target_id or ''}"
    return role


@dataclass
class _WorldAssetJobRecord:
    """Internal mutable job state with cancellation handle and background task reference."""

    state: dict[str, Any]
    specs: list[dict[str, Any]]
    loop: asyncio.AbstractEventLoop | None = None
    cancel_event: asyncio.Event | None = None
    task: asyncio.Task[None] | None = None
    ws_hub: Any = None


class WorldAssetJobManager:
    """Thread/asyncio-safe manager for serial background world-asset generation jobs (retains latest 20)."""

    def __init__(
        self,
        *,
        max_jobs: int = _MAX_JOB_HISTORY,
        inter_item_delay_s: float = _BATCH_INTER_ITEM_DELAY_S,
    ) -> None:
        self._lock = threading.RLock()
        self._jobs: OrderedDict[str, _WorldAssetJobRecord] = OrderedDict()
        self._max_jobs = max(1, int(max_jobs))
        self._inter_item_delay_s = max(0.0, float(inter_item_delay_s))

    def _evict_if_needed_locked(self) -> None:
        while len(self._jobs) > self._max_jobs:
            evict_id: str | None = None
            for jid, rec in self._jobs.items():
                if rec.state.get("status") not in ("pending", "running"):
                    evict_id = jid
                    break
            if evict_id is None:
                evict_id = next(iter(self._jobs))
            self._jobs.pop(evict_id, None)

    def _snapshot_locked(self, record: _WorldAssetJobRecord) -> dict[str, Any]:
        return copy.deepcopy(record.state)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a deep-copied snapshot of ``job_id``, or ``None`` if unknown."""
        clean_id = (job_id or "").strip()
        if not clean_id:
            return None
        with self._lock:
            rec = self._jobs.get(clean_id)
            return self._snapshot_locked(rec) if rec is not None else None

    def get_latest_job(self, world_id: str) -> dict[str, Any] | None:
        """Return the most recently created job snapshot for ``world_id``, or ``None``."""
        clean_wid = (world_id or "").strip()
        if not clean_wid:
            return None
        with self._lock:
            for rec in reversed(self._jobs.values()):
                if rec.state.get("world_id") == clean_wid:
                    return self._snapshot_locked(rec)
        return None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        """Request cancellation of ``job_id``; returns updated snapshot or ``None`` if not found."""
        clean_id = (job_id or "").strip()
        if not clean_id:
            return None

        snapshot: dict[str, Any] | None = None
        loop: asyncio.AbstractEventLoop | None = None
        cancel_event: asyncio.Event | None = None
        ws_hub: Any = None

        with self._lock:
            rec = self._jobs.get(clean_id)
            if rec is None:
                return None
            status = rec.state.get("status")
            if status in ("pending", "running"):
                now = utc_now_iso()
                rec.state["cancelled"] = True
                rec.state["status"] = "cancelled"
                rec.state["updated_at"] = now
                if status == "pending":
                    rec.state["finished_at"] = now
                    rec.state["current_item"] = None
                    for item in rec.state["items"]:
                        if item["status"] == "pending":
                            item["status"] = "cancelled"
                loop = rec.loop
                cancel_event = rec.cancel_event
                ws_hub = rec.ws_hub
            snapshot = self._snapshot_locked(rec)

        if loop is not None and cancel_event is not None:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(cancel_event.set)
                    if ws_hub is not None and snapshot is not None:
                        loop.call_soon_threadsafe(
                            lambda snap=snapshot, hub=ws_hub: asyncio.create_task(
                                _broadcast_ws_best_effort(hub, "world.asset_job_update", snap)
                            )
                        )
            except RuntimeError:
                pass

        return snapshot

    async def start_batch_job(
        self,
        world_id: str,
        *,
        include_overview: bool = True,
        include_floorplans: bool = True,
        include_rooms: bool = True,
        targets: list[dict[str, Any]] | None = None,
        backend_override: str | None = None,
        overwrite_existing: bool = False,
        container: Any = None,
        db: Any = None,
        settings: Any = None,
        world_service: Any = None,
        map_service: Any = None,
        image_gen_service: Any = None,
        ws_hub: Any = None,
    ) -> dict[str, Any]:
        """Validate config, collect targets, register job, and launch serial background execution."""
        clean_wid = (world_id or "").strip()
        if not clean_wid:
            raise AppError("ERR_INVALID_WORLD_ID", "world_id 不能为空", status_code=400)

        eff_db, eff_settings, eff_world_svc, eff_map_svc, eff_img_svc, eff_ws_hub = (
            _resolve_runtime_services(
                container=container,
                db=db,
                settings=settings,
                world_service=world_service,
                map_service=map_service,
                image_gen_service=image_gen_service,
                ws_hub=ws_hub,
            )
        )
        if eff_map_svc is None:
            raise AppError(
                "ERR_SERVICE_UNAVAILABLE",
                "地图服务尚未初始化，无法启动批量地图生图任务",
                status_code=503,
            )

        # 1. Fail-fast check: image generation must be configured before starting job
        target_backend, _pub_cfg = await _ensure_image_gen_configured(
            eff_img_svc, backend_override=backend_override
        )

        # 2. Prevent concurrent duplicate active batch jobs on the same world
        with self._lock:
            for rec in self._jobs.values():
                if (
                    rec.state.get("world_id") == clean_wid
                    and rec.state.get("status") in ("pending", "running")
                    and not rec.state.get("cancelled")
                ):
                    raise AppError(
                        "ERR_WORLD_ASSET_JOB_RUNNING",
                        "该世界已有进行中的批量生图任务，请等待完成或先取消当前任务",
                        status_code=409,
                        detail={"job_id": rec.state.get("job_id")},
                    )

        # 3. Load world & collect target list
        world = await _load_world_detail(eff_world_svc, eff_map_svc, clean_wid)
        specs, skipped_count = _collect_batch_targets(
            world,
            include_overview=bool(include_overview),
            include_floorplans=bool(include_floorplans),
            include_rooms=bool(include_rooms),
            targets=targets,
            overwrite_existing=bool(overwrite_existing),
        )

        now = utc_now_iso()
        job_id = f"waj_{secrets.token_hex(6)}"
        items_state = [
            {
                "index": idx,
                "role": spec["role"],
                "target_id": spec["target_id"],
                "floor_id": spec["floor_id"],
                "label": spec["label"],
                "status": "pending",
                "asset_id": None,
                "asset_url": None,
                "prompt_used": None,
                "backend_used": None,
                "error": None,
            }
            for idx, spec in enumerate(specs)
        ]

        is_immediately_done = len(items_state) == 0
        state: dict[str, Any] = {
            "job_id": job_id,
            "world_id": clean_wid,
            "status": "completed" if is_immediately_done else "pending",
            "backend": target_backend,
            "total": len(items_state),
            "completed": 0,
            "succeeded": 0,
            "failed": 0,
            "processed": 0,
            "skipped": skipped_count,
            "current_index": 0,
            "current_item": None,
            "cancelled": False,
            "created_at": now,
            "started_at": now if is_immediately_done else None,
            "finished_at": now if is_immediately_done else None,
            "updated_at": now,
            "items": items_state,
        }

        loop = asyncio.get_running_loop()
        cancel_event = asyncio.Event()
        record = _WorldAssetJobRecord(
            state=state,
            specs=specs,
            loop=loop,
            cancel_event=cancel_event,
            ws_hub=eff_ws_hub,
        )

        with self._lock:
            self._jobs[job_id] = record
            self._evict_if_needed_locked()
            initial_snapshot = self._snapshot_locked(record)

        if is_immediately_done:
            await _broadcast_ws_best_effort(eff_ws_hub, "world.asset_job_update", initial_snapshot)
            return initial_snapshot

        record.task = asyncio.create_task(
            self._run_job(
                record,
                backend_override=target_backend,
                db=eff_db,
                settings=eff_settings,
                world_service=eff_world_svc,
                map_service=eff_map_svc,
                image_gen_service=eff_img_svc,
                ws_hub=eff_ws_hub,
            ),
            name=f"world-asset-job-{job_id}",
        )
        return initial_snapshot

    async def _run_job(
        self,
        record: _WorldAssetJobRecord,
        *,
        backend_override: str,
        db: Any,
        settings: Any,
        world_service: Any,
        map_service: Any,
        image_gen_service: Any,
        ws_hub: Any,
    ) -> None:
        job_id = str(record.state["job_id"])
        world_id = str(record.state["world_id"])

        with self._lock:
            if record.state["cancelled"]:
                now = utc_now_iso()
                record.state["status"] = "cancelled"
                record.state["finished_at"] = now
                record.state["updated_at"] = now
                for item in record.state["items"]:
                    if item["status"] == "pending":
                        item["status"] = "cancelled"
                snap = self._snapshot_locked(record)
                already_cancelled = True
            else:
                now = utc_now_iso()
                record.state["status"] = "running"
                record.state["started_at"] = now
                record.state["updated_at"] = now
                snap = self._snapshot_locked(record)
                already_cancelled = False

        await _broadcast_ws_best_effort(ws_hub, "world.asset_job_update", snap)
        if already_cancelled:
            return

        total = len(record.specs)
        try:
            for idx, spec in enumerate(record.specs):
                # Check cancellation before starting next item
                with self._lock:
                    if record.state["cancelled"]:
                        self._finalize_cancelled_locked(record)
                        cancel_snap = self._snapshot_locked(record)
                        should_stop = True
                    else:
                        item_state = record.state["items"][idx]
                        item_state["status"] = "running"
                        record.state["current_index"] = idx
                        record.state["current_item"] = {
                            "index": idx,
                            "role": spec["role"],
                            "target_id": spec["target_id"],
                            "floor_id": spec["floor_id"],
                            "label": spec["label"],
                        }
                        record.state["updated_at"] = utc_now_iso()
                        running_snap = self._snapshot_locked(record)
                        should_stop = False

                if should_stop:
                    await _broadcast_ws_best_effort(ws_hub, "world.asset_job_update", cancel_snap)
                    return

                await _broadcast_ws_best_effort(ws_hub, "world.asset_job_update", running_snap)

                try:
                    res = await generate_single_world_asset(
                        world_id,
                        role=spec["role"],
                        target_id=spec["target_id"],
                        floor_id=spec["floor_id"],
                        prompt=spec.get("prompt"),
                        negative_prompt=spec.get("negative_prompt"),
                        backend_override=backend_override,
                        db=db,
                        settings=settings,
                        world_service=world_service,
                        map_service=map_service,
                        image_gen_service=image_gen_service,
                        ws_hub=ws_hub,
                    )
                except asyncio.CancelledError:
                    with self._lock:
                        record.state["cancelled"] = True
                        record.state["items"][idx]["status"] = "cancelled"
                        self._finalize_cancelled_locked(record)
                        cancel_snap = self._snapshot_locked(record)
                    await _broadcast_ws_best_effort(ws_hub, "world.asset_job_update", cancel_snap)
                    raise
                except Exception as exc:  # noqa: BLE001
                    err_text = str(exc) or type(exc).__name__
                    logger.warning(
                        "Batch world asset item failed (job=%s world=%s role=%s target=%s floor=%s): %s",
                        job_id,
                        world_id,
                        spec["role"],
                        spec["target_id"],
                        spec["floor_id"],
                        err_text,
                    )
                    with self._lock:
                        item_state = record.state["items"][idx]
                        item_state["status"] = "failed"
                        item_state["error"] = err_text
                        record.state["failed"] += 1
                        record.state["processed"] += 1
                        record.state["updated_at"] = utc_now_iso()
                        after_snap = self._snapshot_locked(record)
                else:
                    with self._lock:
                        item_state = record.state["items"][idx]
                        item_state["status"] = "succeeded"
                        item_state["asset_id"] = res.get("asset_id")
                        item_state["asset_url"] = res.get("asset_url")
                        item_state["prompt_used"] = res.get("prompt_used")
                        item_state["backend_used"] = res.get("backend_used")
                        item_state["error"] = None
                        record.state["succeeded"] += 1
                        record.state["completed"] += 1
                        record.state["processed"] += 1
                        record.state["updated_at"] = utc_now_iso()
                        after_snap = self._snapshot_locked(record)

                await _broadcast_ws_best_effort(ws_hub, "world.asset_job_update", after_snap)

                # Check cancellation immediately after item completes
                with self._lock:
                    if record.state["cancelled"]:
                        self._finalize_cancelled_locked(record)
                        cancel_snap = self._snapshot_locked(record)
                        stopped_after = True
                    else:
                        stopped_after = False

                if stopped_after:
                    await _broadcast_ws_best_effort(ws_hub, "world.asset_job_update", cancel_snap)
                    return

                # Rate-limit pacing between items (cancellable 0.5s sleep)
                if idx + 1 < total and self._inter_item_delay_s > 0:
                    if record.cancel_event is not None:
                        try:
                            await asyncio.wait_for(
                                record.cancel_event.wait(),
                                timeout=self._inter_item_delay_s,
                            )
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(self._inter_item_delay_s)

            # All items processed
            with self._lock:
                now = utc_now_iso()
                record.state["current_item"] = None
                record.state["finished_at"] = now
                record.state["updated_at"] = now
                if record.state["cancelled"]:
                    record.state["status"] = "cancelled"
                elif total > 0 and record.state["succeeded"] == 0 and record.state["failed"] > 0:
                    record.state["status"] = "failed"
                else:
                    record.state["status"] = "completed"
                final_snap = self._snapshot_locked(record)

            await _broadcast_ws_best_effort(ws_hub, "world.asset_job_update", final_snap)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected crash in WorldAssetJobManager job=%s: %s", job_id, exc)
            with self._lock:
                now = utc_now_iso()
                record.state["status"] = "failed"
                record.state["current_item"] = None
                record.state["finished_at"] = now
                record.state["updated_at"] = now
                crash_snap = self._snapshot_locked(record)
            await _broadcast_ws_best_effort(ws_hub, "world.asset_job_update", crash_snap)

    @staticmethod
    def _finalize_cancelled_locked(record: _WorldAssetJobRecord) -> None:
        now = utc_now_iso()
        record.state["status"] = "cancelled"
        record.state["current_item"] = None
        record.state["finished_at"] = now
        record.state["updated_at"] = now
        for item in record.state["items"]:
            if item["status"] == "pending":
                item["status"] = "cancelled"


world_asset_job_manager = WorldAssetJobManager()

__all__ = [
    "ALLOWED_PLACE_CATEGORIES",
    "ALLOWED_ROOM_ROLES",
    "ALLOWED_THEME_KEYS",
    "DEFAULT_MAP_NEGATIVE_PROMPT",
    "GPT_IMAGE_NO_PEOPLE_SUFFIX",
    "WorldAssetJobManager",
    "ai_plan_world",
    "augment_prompt_for_backend",
    "build_map_generation_overrides",
    "generate_single_world_asset",
    "world_asset_job_manager",
]
