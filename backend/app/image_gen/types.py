"""Core constants, data models, and pure utilities for image generation providers."""

from __future__ import annotations

import logging
import math
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)

IMAGE_GEN_BACKENDS: tuple[str, ...] = ("sta1n", "nai_native", "gpt_image", "moss_image")

DEFAULT_STA1N_BASE_URL: str = os.getenv("RP_TOWN_STA1N_BASE_URL", "").strip().rstrip("/")
DEFAULT_NAI_BASE_URL = "https://image.novelai.net"
DEFAULT_GPT_IMAGE_BASE_URL = "https://api.openai.com"
DEFAULT_MOSS_BASE_URL = "https://api.starbridge.zone"


def resolve_default_sta1n_base_url() -> str:
    """Return optional default sta1n relay Base URL from ``RP_TOWN_STA1N_BASE_URL`` (empty by default)."""
    env_val = os.getenv("RP_TOWN_STA1N_BASE_URL")
    if env_val is not None:
        return env_val.strip().rstrip("/")
    return DEFAULT_STA1N_BASE_URL.strip().rstrip("/")


# Six curated NAI artist/style presets.
DEFAULT_ARTIST_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "kr_fresh",
        "label": "韩漫小清新",
        "tags": (
            "best quality, amazing quality, very aesthetic, absurdres, year 2024, "
            "clean lineart, soft cel shading, fresh pastel colors, luminous eyes, "
            "airy soft lighting, korean manhwa style"
        ),
    },
    {
        "id": "comic_doujin",
        "label": "漫画同人",
        "tags": (
            "best quality, amazing quality, very aesthetic, absurdres, year 2024, "
            "crisp ink lineart, expressive anime illustration, vibrant cel shading, "
            "doujinshi cover aesthetic, dynamic highlights"
        ),
    },
    {
        "id": "aesthetic_25d",
        "label": "2.5D唯美",
        "tags": (
            "best quality, amazing quality, very aesthetic, absurdres, year 2024, "
            "semi-realistic anime, painterly rendering, volumetric lighting, "
            "delicate hair strands, glossy highlights, cinematic depth of field"
        ),
    },
    {
        "id": "aesthetic_25d_loli",
        "label": "2.5D 唯美厚涂",
        "tags": (
            "best quality, amazing quality, very aesthetic, absurdres, year 2024, "
            "soft painterly 2.5d, porcelain lighting, pastel watercolor glow, "
            "delicate fairy-tale aesthetic, fine lace details, gentle bokeh"
        ),
    },
    {
        "id": "anime_doujin",
        "label": "日系厚涂精绘",
        "tags": (
            "best quality, amazing quality, very aesthetic, absurdres, year 2024, "
            "modern anime key visual, sharp lineart, rich gradient shading, "
            "luminous rim light, high contrast anime coloring"
        ),
    },
    {
        "id": "galgame",
        "label": "GalGame",
        "tags": (
            "best quality, amazing quality, very aesthetic, absurdres, year 2024, "
            "visual novel cg, galgame illustration, bishoujo game art, "
            "soft bloom lighting, clean anime lineart, romantic atmosphere"
        ),
    },
)

ARTIST_PRESET_MAP: dict[str, dict[str, str]] = {
    preset["id"]: preset for preset in DEFAULT_ARTIST_PRESETS
}

DEFAULT_ARTIST_PRESET_SLOT_IDS: dict[str, str] = {
    preset["id"]: str(idx)
    for idx, preset in enumerate(DEFAULT_ARTIST_PRESETS, start=1)
}

ARTIST_SLOTS_MIN = 1
ARTIST_SLOTS_MAX = 30
ARTIST_SLOT_ID_MAX_LEN = 64
ARTIST_SLOT_NAME_MAX_LEN = 40
ARTIST_SLOT_MODEL_MAX_LEN = 80
ARTIST_SLOT_ARTISTS_MAX_LEN = 2000

DEFAULT_NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
    "fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, "
    "signature, watermark, username, blurry, artist name, bad feet, poorly drawn hands, "
    "poorly drawn face, mutation, deformed, extra limbs, extra fingers, fewer fingers, "
    "long neck, cross-eyed, polar lowres, bad body, bad proportions, gross proportions, "
    "missing arms, missing legs, extra arms, extra legs"
)

NAI_MODELS: tuple[str, ...] = (
    "nai-diffusion-4-5-full",
    "nai-diffusion-4-5-curated",
    "nai-diffusion-5-full",
    "nai-diffusion-5-curated",
    "nai-diffusion-4-full",
    "nai-diffusion-3",
)

STA1N_MODELS: tuple[str, ...] = (
    "nai-diffusion-4-5-full",
    "nai-diffusion-5-full",
)

STA1N_SIZE_TIERS: tuple[str, ...] = (
    "竖图",
    "横图",
    "方图",
    "2K竖图",
    "2K横图",
    "2K方图",
    "4K竖图",
    "4K横图",
    "4K方图",
)

NAI_RESOLUTION_PRESETS: tuple[str, ...] = (
    "832x1216",
    "1216x832",
    "1024x1024",
    "1024x1536",
    "1536x1024",
    "1472x1472",
    "1088x1920",
    "1920x1088",
)

NAI_SAMPLERS: tuple[str, ...] = (
    "k_dpmpp_2m_sde",
    "k_dpmpp_2m",
    "k_dpmpp_sde",
    "k_dpmpp_2s_ancestral",
    "k_euler_ancestral",
    "k_euler",
    "k_dpm_2",
    "k_dpm_2_ancestral",
    "k_lms",
)

NAI_NOISE_SCHEDULES: tuple[str, ...] = (
    "karras",
    "native",
    "exponential",
    "polyexponential",
)

NAI_PROTOCOL_MODES: tuple[str, ...] = (
    "native_ai",
    "legacy_openai",
)

NAI_QUICK_BASE_URLS: tuple[dict[str, str], ...] = (
    {"id": "official", "label": "官方 NAI", "url": "https://image.novelai.net"},
)

GPT_IMAGE_MODELS: tuple[str, ...] = (
    "gpt-image-1",
    "gpt-image-1-mini",
    "gpt-image-1.5",
)

GPT_IMAGE_SIZES: tuple[str, ...] = (
    "auto",
    "1024x1024",
    "1024x1536",
    "1536x1024",
)

GPT_IMAGE_QUALITIES: tuple[str, ...] = (
    "auto",
    "low",
    "medium",
    "high",
)

GPT_IMAGE_OUTPUT_FORMATS: tuple[str, ...] = (
    "png",
    "webp",
    "jpeg",
)

GPT_IMAGE_BACKGROUNDS: tuple[str, ...] = (
    "auto",
    "opaque",
    "transparent",
)

GPT_IMAGE_API_MODES: tuple[str, ...] = (
    "images_api",
    "chat_completions",
)

# ---------------------------------------------------------------------------
# Starbridge MOSS Image constants & limits (aligned with official docs & ImagePlayground)
# ---------------------------------------------------------------------------

DEFAULT_MOSS_MODEL = "moss-image"
DEFAULT_MOSS_SIZE = "768x1024"
DEFAULT_MOSS_QUALITY = "medium"

MOSS_QUICK_BASE_URLS: tuple[dict[str, str], ...] = (
    {"id": "starbridge_main", "label": "星桥主线路", "url": "https://aiapi.starbridge.zone"},
    {"id": "starbridge_cdn", "label": "星桥国际 CDN", "url": "https://ai-api.starbridge.zone"},
    {"id": "starbridge_default", "label": "星桥备用", "url": "https://api.starbridge.zone"},
)

MOSS_MODELS: tuple[str, ...] = ("moss-image",)

MOSS_SIZE_PRESETS: tuple[str, ...] = (
    "512x512",
    "768x1024",
    "1024x768",
    "1024x1024",
    "1024x1536",
    "1536x1024",
    "1920x1088",
    "1088x1920",
    "2048x2048",
    "3840x2160",
    "2160x3840",
)

MOSS_QUALITIES: tuple[str, ...] = ("medium", "high", "max")

MOSS_TIER_DEFAULTS: dict[str, dict[str, Any]] = {
    "medium": {
        "steps": 8,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "shift": 5.0,
        "budget": 12,
    },
    "high": {
        "steps": 25,
        "cfg": 2.5,
        "sampler": "res_multistep",
        "scheduler": "simple",
        "shift": 5.0,
        "budget": 50,
    },
    "max": {
        "steps": 50,
        "cfg": 3.0,
        "sampler": "euler",
        "scheduler": "simple",
        "shift": 5.0,
        "budget": 477,
    },
}

MOSS_EDIT_DEFAULT_CFG: dict[str, float] = {
    "medium": 1.0,
    "high": 3.5,
    "max": 4.0,
}

MOSS_SECOND_ORDER_SAMPLERS: tuple[str, ...] = (
    "heun",
    "dpm_2",
    "dpm_2_ancestral",
    "dpmpp_2s_ancestral",
    "dpmpp_sde",
    "dpmpp_sde_gpu",
    "seeds_2",
    "sa_solver",
)

MOSS_SDE_ANCESTRAL_SAMPLERS: tuple[str, ...] = (
    "euler_ancestral",
    "euler_ancestral_cfg_pp",
    "res_multistep_ancestral",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu",
    "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu",
    "er_sde",
    "dpm_2_ancestral",
    "dpmpp_2s_ancestral",
    "dpmpp_sde",
    "dpmpp_sde_gpu",
    "seeds_2",
    "lcm",
)

# All 29 samplers supported by Starbridge MOSS Image (recommended samplers first).
MOSS_SAMPLERS: tuple[str, ...] = (
    "res_multistep",
    "euler",
    "dpmpp_2m",
    "uni_pc",
    "euler_ancestral",
    "euler_cfg_pp",
    "euler_ancestral_cfg_pp",
    "res_multistep_ancestral",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu",
    "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu",
    "er_sde",
    "deis",
    "uni_pc_bh2",
    "ipndm",
    "ipndm_v",
    "gradient_estimation",
    "ddim",
    "lcm",
    "lms",
    *MOSS_SECOND_ORDER_SAMPLERS,
)

MOSS_SCHEDULERS: tuple[str, ...] = (
    "simple",
    "beta57",
    "karras",
    "beta",
    "sgm_uniform",
    "bong_tangent",
    "normal",
    "exponential",
    "linear_quadratic",
    "ddim_uniform",
    "kl_optimal",
)

MOSS_QUALITY_PRESETS: tuple[str, ...] = ("none", "default")

MOSS_QUALITY_PRESET_TEXTS: dict[str, str] = {
    "none": "",
    "default": (
        "大师级杰作，极致画质与精细细节，构图考究平衡，光影自然通透且层次分明，"
        "丰富的表面材质与微纹理刻画，主体清晰锐利，色彩高级和谐，高完成度"
    ),
}

MOSS_NEGATIVE_PRESETS: tuple[str, ...] = ("none", "default", "clean")

MOSS_NEGATIVE_PRESET_TEXTS: dict[str, str] = {
    "none": "",
    "default": (
        "worst quality, low quality, lowres, blurry, out of focus, jpeg artifacts, "
        "bad anatomy, deformed hands, extra fingers, fused fingers, distorted face, "
        "asymmetric eyes, bad proportions, plastic skin, waxy texture, oversaturated, "
        "watermark, text, signature, logo, cropped, censored"
    ),
    "clean": (
        "watermark, signature, logo, brand mark, text, subtitle, caption, UI overlay, "
        "border, white frame, letterbox, timestamp, jpeg artifacts, compression noise, "
        "blurry, cropped edge"
    ),
}

MOSS_POST_KEYS: tuple[str, ...] = ("bloom", "lut", "natural_look", "grain", "lens")

MOSS_SERVER_MANAGED_KEYS: frozenset[str] = frozenset(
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

MOSS_MAX_MIX = 32
MOSS_MAX_REFERENCES = 4
MOSS_MAX_NEGATIVE_CHARS = 800
MOSS_MAX_PROMPT_CHARS = 12_000
MOSS_MAX_SEED = 9_007_199_254_740_991
MOSS_MIN_SIDE = 256
MOSS_MAX_SIDE = 4096
MOSS_MIN_PIXELS = 262_144  # 512 * 512
MOSS_2K_MAX_PIXELS = 4_194_304  # 2048 * 2048
MOSS_MAX_PIXELS = 8_294_400  # 3840 * 2160
MOSS_STEPS_MIN = 1
MOSS_STEPS_MAX = 80
MOSS_CFG_MIN = 1.0
MOSS_CFG_MAX = 8.0
MOSS_SHIFT_MIN = 0.1
MOSS_SHIFT_MAX = 20.0
MOSS_DETAIL_MIN = -2.0
MOSS_DETAIL_MAX = 2.0
MOSS_EDIT_STRENGTH_MAX = 2.0
MOSS_LORA_STRENGTH_MIN = -2.0
MOSS_LORA_STRENGTH_MAX = 2.0
MOSS_REF_MAX_SINGLE_BYTES = 16 * 1024 * 1024
MOSS_REF_MAX_TOTAL_BYTES = 32 * 1024 * 1024

NAI_MIN_SIDE = 64
NAI_MAX_SIDE = 1920
NAI_MAX_PIXELS = 3_145_728

NAI_CHAR_REF_STRENGTH_MIN = 0.1
NAI_CHAR_REF_STRENGTH_MAX = 1.0
NAI_CHAR_REF_FIDELITY_MIN = 0.0
NAI_CHAR_REF_FIDELITY_MAX = 1.0
NAI_CHAR_REF_DEFAULT_STRENGTH = 0.85
NAI_CHAR_REF_DEFAULT_FIDELITY = 0.6
NAI_MAX_CHAR_CAPTIONS = 6
MAX_DIRECTOR_REFERENCE_IMAGES = 4

ReferenceImageRole = Literal["character", "character_mainoutfit", "costume", "style"]
REFERENCE_IMAGE_ROLES: tuple[str, ...] = (
    "character",
    "character_mainoutfit",
    "costume",
    "style",
)

IMAGE_GEN_KINDS: tuple[str, ...] = (
    "unknown",
    "chat_scene",
    "chat_selfie",
    "character_ref",
    "wardrobe_ref",
    "daily_outfit",
    "test",
    "map_overview",
    "map_floorplan",
    "map_room",
)

_HORIZ_WS_RE = re.compile(r"[ \t\u3000]+")
_INNER_MULTI_COMMA_RE = re.compile(r"\s*,\s*(?:,\s*)+")
_INNER_COMMA_SPACE_RE = re.compile(r"\s*,\s*")
_RESOLUTION_RE = re.compile(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$")
_ARTIST_SLOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

# JPEG SOF markers that carry width/height (excluding DHT=0xC4, JPG=0xC8, DAC=0xCC).
_JPEG_SOF_MARKERS: frozenset[int] = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)
_JPEG_STANDALONE_MARKERS: frozenset[int] = frozenset(
    {0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9}
)


@dataclass(slots=True)
class NaiNativeConfig:
    """Typed configuration for the NovelAI native / relay channel."""

    base_url: str = DEFAULT_NAI_BASE_URL
    api_key_enc: str = ""
    model: str = "nai-diffusion-4-5-full"
    protocol_mode: str = "native_ai"
    proxy_url: str = ""
    enable_fallback: bool = False
    backup_base_url: str = ""
    backup_api_key_enc: str = ""
    enable_char_reference: bool = True
    char_reference_strength: float = NAI_CHAR_REF_DEFAULT_STRENGTH
    char_reference_fidelity: float = NAI_CHAR_REF_DEFAULT_FIDELITY
    enable_user_char_reference: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> NaiNativeConfig:
        """Deserialize from a persisted/raw dictionary with safe defaults and range clamping."""
        if not isinstance(raw, dict):
            return cls()
        protocol_mode = str(raw.get("protocol_mode") or "native_ai").strip()
        if protocol_mode not in NAI_PROTOCOL_MODES:
            protocol_mode = "native_ai"
        raw_strength = raw.get("char_reference_strength", NAI_CHAR_REF_DEFAULT_STRENGTH)
        if isinstance(raw_strength, bool):
            strength = NAI_CHAR_REF_DEFAULT_STRENGTH
        else:
            try:
                strength = float(raw_strength)
                if not math.isfinite(strength):
                    raise ValueError("non-finite")
                strength = max(NAI_CHAR_REF_STRENGTH_MIN, min(NAI_CHAR_REF_STRENGTH_MAX, strength))
            except (TypeError, ValueError):
                strength = NAI_CHAR_REF_DEFAULT_STRENGTH
        raw_fidelity = raw.get("char_reference_fidelity", NAI_CHAR_REF_DEFAULT_FIDELITY)
        if isinstance(raw_fidelity, bool):
            fidelity = NAI_CHAR_REF_DEFAULT_FIDELITY
        else:
            try:
                fidelity = float(raw_fidelity)
                if not math.isfinite(fidelity):
                    raise ValueError("non-finite")
                fidelity = max(NAI_CHAR_REF_FIDELITY_MIN, min(NAI_CHAR_REF_FIDELITY_MAX, fidelity))
            except (TypeError, ValueError):
                fidelity = NAI_CHAR_REF_DEFAULT_FIDELITY
        return cls(
            base_url=str(raw.get("base_url") or DEFAULT_NAI_BASE_URL).strip() or DEFAULT_NAI_BASE_URL,
            api_key_enc=str(raw.get("api_key_enc") or ""),
            model=str(raw.get("model") or "nai-diffusion-4-5-full").strip() or "nai-diffusion-4-5-full",
            protocol_mode=protocol_mode,
            proxy_url=str(raw.get("proxy_url") or ""),
            enable_fallback=bool(raw.get("enable_fallback", False)),
            backup_base_url=str(raw.get("backup_base_url") or ""),
            backup_api_key_enc=str(raw.get("backup_api_key_enc") or ""),
            enable_char_reference=bool(raw.get("enable_char_reference", True)),
            char_reference_strength=strength,
            char_reference_fidelity=fidelity,
            enable_user_char_reference=bool(raw.get("enable_user_char_reference", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this typed configuration to a plain dictionary."""
        return {
            "base_url": self.base_url,
            "api_key_enc": self.api_key_enc,
            "model": self.model,
            "protocol_mode": self.protocol_mode,
            "proxy_url": self.proxy_url,
            "enable_fallback": bool(self.enable_fallback),
            "backup_base_url": self.backup_base_url,
            "backup_api_key_enc": self.backup_api_key_enc,
            "enable_char_reference": bool(self.enable_char_reference),
            "char_reference_strength": float(self.char_reference_strength),
            "char_reference_fidelity": float(self.char_reference_fidelity),
            "enable_user_char_reference": bool(self.enable_user_char_reference),
        }


@dataclass(slots=True)
class GeneratedImageBytes:
    """Raw validated image payload returned by a provider."""

    data: bytes
    mime: str
    ext: str
    width: int | None = None
    height: int | None = None


@dataclass(slots=True)
class ReferenceImageSpec:
    """Typed specification for a single NovelAI director reference image.

    Attributes:
        image_bytes: Raw image payload bytes (PNG/JPEG/WebP/GIF).
        role: Reference caption role (``"character"``, ``"character_mainoutfit"``,
            ``"costume"``, or ``"style"``).
        strength: Optional per-image strength override (``None`` uses request/config default).
        fidelity: Optional per-image fidelity override for V4/V4.5 (``None`` uses config default).
        source_tag: Local-only audit/logging tag (e.g. ``"outfit_tryon"``, ``"character_default"``,
            ``"uploaded_costume"``, ``"user_persona"``). Never transmitted upstream.
        mime: Optional declared MIME hint; actual format is always verified by magic bytes.
    """

    image_bytes: bytes
    role: ReferenceImageRole = "character"
    strength: float | None = None
    fidelity: float | None = None
    source_tag: str = ""
    mime: str = ""


@dataclass(slots=True)
class ImageGenRequest:
    """Unified generation request passed to any ``ImageGenProvider``."""

    prompt: str
    negative_prompt: str = ""
    artist_tags: str = ""
    model: str = ""
    width: int = 832
    height: int = 1216
    size_tier: str = ""
    steps: int = 24
    scale: float = 6.0
    cfg_rescale: float = 1.0
    sampler: str = "k_dpmpp_2m_sde"
    noise_schedule: str = "karras"
    seed: int = -1
    n: int = 1
    size: str = ""
    quality: str = ""
    output_format: str = ""
    background: str = ""
    gpt_size: str = ""
    gpt_quality: str = ""
    gpt_output_format: str = ""
    gpt_background: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    kind: str = "unknown"
    backend_override: str | None = None
    reference_images: list[tuple[bytes, str]] = field(default_factory=list)
    reference_specs: list[ReferenceImageSpec] | None = None
    char_captions: list[dict[str, Any]] = field(default_factory=list)
    char_reference_strength_override: float | None = None
    includes_protagonist: bool = False
    user_reference_included: bool = False
    moss_loras: list[dict[str, Any]] = field(default_factory=list)
    moss_params: dict[str, Any] = field(default_factory=dict)
    moss_group: str = ""
    moss_quality_preset: str = ""
    moss_negative_preset: str = ""
    moss_catalog_version: str = ""
    moss_disable_edit_loras: bool = False


@dataclass(slots=True)
class ImageGenResult:
    """Structured result returned by an ``ImageGenProvider``."""

    backend: str
    model: str
    final_prompt: str
    negative_prompt: str
    seed: int | None
    elapsed_ms: int
    images: list[GeneratedImageBytes]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QuotaResult:
    """Account quota/balance snapshot (used by sta1n ``/api/api/getUser``)."""

    ok: bool
    value: int | None = None
    balance: int | None = None
    enabled: bool | None = None
    message: str = ""


def supports_nai_char_reference(model: str) -> bool:
    """Return True if ``model`` supports NovelAI 4.5+ / 5 ``director_reference_*`` character reference."""
    cleaned = (model or "").strip().lower()
    return cleaned.startswith("nai-diffusion-4-5") or cleaned.startswith("nai-diffusion-5")


def build_default_artist_slots() -> list[dict[str, str]]:
    """Build the 6 default artist/style slots from ``DEFAULT_ARTIST_PRESETS``.

    Each slot leaves ``model`` empty so generation inherits the active channel's
    default model across both ``sta1n`` and ``nai_native``.
    """
    return [
        {
            "id": str(idx),
            "name": preset["label"],
            "model": "",
            "artists": preset["tags"],
        }
        for idx, preset in enumerate(DEFAULT_ARTIST_PRESETS, start=1)
    ]


def normalize_artist_slots(raw: Any) -> list[dict[str, str]]:
    """Validate and normalize user-configured artist/style slots.

    - Requires a ``list`` containing between ``ARTIST_SLOTS_MIN`` (1) and
      ``ARTIST_SLOTS_MAX`` (30) slot dicts.
    - Each slot requires non-empty ``name`` (<= 40 chars), optional ``model``
      string (<= 80 chars), and optional ``artists`` string (<= 2000 chars,
      preserved verbatim without stripping user formatting).
    - Keeps valid unique ``id`` values stable so deleting another slot never
      causes the active slot ID to drift; missing, invalid, or duplicate IDs
      receive fresh unique numeric IDs that never collide with existing IDs.
    - Raises ``ValueError`` with clear Chinese messages on invalid input.
    """
    if not isinstance(raw, list):
        raise ValueError("画风槽位列表必须为数组")
    if len(raw) < ARTIST_SLOTS_MIN:
        raise ValueError(f"画风槽位至少需要保留 {ARTIST_SLOTS_MIN} 个")
    if len(raw) > ARTIST_SLOTS_MAX:
        raise ValueError(f"画风槽位最多支持 {ARTIST_SLOTS_MAX} 个")

    staged: list[tuple[str | None, str, str, str]] = []
    used_ids: set[str] = set()
    max_numeric_id = 0

    for pos, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {pos} 个画风槽位格式无效，必须为对象")

        raw_name = item.get("name")
        if not isinstance(raw_name, str):
            raise ValueError(f"第 {pos} 个画风槽位名称必须为字符串")
        name = raw_name.strip()
        if not name:
            raise ValueError(f"第 {pos} 个画风槽位名称不能为空")
        if len(name) > ARTIST_SLOT_NAME_MAX_LEN:
            raise ValueError(
                f"第 {pos} 个画风槽位名称不能超过 {ARTIST_SLOT_NAME_MAX_LEN} 个字符"
            )

        raw_model = item.get("model", "")
        if raw_model is None:
            model = ""
        elif isinstance(raw_model, str):
            model = raw_model.strip()
        else:
            raise ValueError(f"第 {pos} 个画风槽位模型必须为字符串")
        if len(model) > ARTIST_SLOT_MODEL_MAX_LEN:
            raise ValueError(
                f"第 {pos} 个画风槽位模型名称不能超过 {ARTIST_SLOT_MODEL_MAX_LEN} 个字符"
            )

        raw_artists = item.get("artists", "")
        if raw_artists is None:
            artists = ""
        elif isinstance(raw_artists, str):
            artists = raw_artists
        else:
            raise ValueError(f"第 {pos} 个画风槽位画师串必须为字符串")
        if len(artists) > ARTIST_SLOT_ARTISTS_MAX_LEN:
            raise ValueError(
                f"第 {pos} 个画风槽位画师串不能超过 {ARTIST_SLOT_ARTISTS_MAX_LEN} 个字符"
            )

        raw_id = item.get("id")
        slot_id: str | None = None
        if raw_id is not None:
            if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
                raise ValueError(f"第 {pos} 个画风槽位 ID 格式无效")
            candidate = str(raw_id).strip()
            if (
                candidate
                and _ARTIST_SLOT_ID_RE.fullmatch(candidate)
                and candidate not in used_ids
            ):
                slot_id = candidate
                used_ids.add(candidate)
                if candidate.isdigit():
                    max_numeric_id = max(max_numeric_id, int(candidate))

        staged.append((slot_id, name, model, artists))

    next_num = max_numeric_id + 1
    normalized: list[dict[str, str]] = []
    for slot_id, name, model, artists in staged:
        if slot_id is None:
            while str(next_num) in used_ids:
                next_num += 1
            slot_id = str(next_num)
            used_ids.add(slot_id)
            next_num += 1
        normalized.append(
            {
                "id": slot_id,
                "name": name,
                "model": model,
                "artists": artists,
            }
        )
    return normalized


def resolve_artist_tags(preset_id: str | None, custom_artist: str = "") -> str:
    """Resolve artist preset identifier (preset id / ``custom`` / ``none``) into normalized tags."""
    key = (preset_id or "").strip()
    if not key or key == "none":
        return ""
    if key == "custom":
        return normalize_prompt(custom_artist)
    preset = ARTIST_PRESET_MAP.get(key)
    if preset is not None:
        return normalize_prompt(preset["tags"])
    return normalize_prompt(custom_artist)


def _clean_prompt_token(raw_token: str) -> str:
    """Clean whitespace and redundant commas inside a single top-level prompt token."""
    cleaned = _HORIZ_WS_RE.sub(" ", raw_token).strip()
    cleaned = cleaned.strip(",").strip()
    if not cleaned:
        return ""
    cleaned = _INNER_MULTI_COMMA_RE.sub(", ", cleaned)
    cleaned = _INNER_COMMA_SPACE_RE.sub(", ", cleaned)
    # Trim stray spaces immediately inside :: ... :: boundaries without breaking syntax.
    cleaned = re.sub(r"::\s*,\s*", "::", cleaned)
    cleaned = re.sub(r"\s*,\s*::", "::", cleaned)
    return cleaned.strip(",").strip()


def normalize_prompt(text: str) -> str:
    """Normalize a tag prompt while strictly preserving NAI ``::...::`` and bracket weights.

    - Converts newlines to comma-separated tags at top level.
    - Protects NAI weight blocks (``1.2::tag1, tag2::``, ``-0.5::tag::``, ``::tag::``)
      and nested bracket weights (``{...}``, ``[...]``, ``(...)``) from being split or damaged.
    - Collapses redundant whitespace and empty comma runs.
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    tokens: list[str] = []
    buf: list[str] = []

    in_double_colon = False
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0

    n = len(normalized)
    i = 0
    while i < n:
        ch = normalized[i]

        # Handle NAI `::` delimiters (only enter double-colon state if a closing `::` exists ahead).
        if ch == ":" and i + 1 < n and normalized[i + 1] == ":":
            if in_double_colon:
                buf.append("::")
                in_double_colon = False
                i += 2
                continue
            if normalized.find("::", i + 2) != -1:
                buf.append("::")
                in_double_colon = True
                i += 2
                continue

        if not in_double_colon:
            if ch == "(":
                paren_depth += 1
                buf.append(ch)
                i += 1
                continue
            if ch == ")" and paren_depth > 0:
                paren_depth -= 1
                buf.append(ch)
                i += 1
                continue
            if ch == "[":
                bracket_depth += 1
                buf.append(ch)
                i += 1
                continue
            if ch == "]" and bracket_depth > 0:
                bracket_depth -= 1
                buf.append(ch)
                i += 1
                continue
            if ch == "{":
                brace_depth += 1
                buf.append(ch)
                i += 1
                continue
            if ch == "}" and brace_depth > 0:
                brace_depth -= 1
                buf.append(ch)
                i += 1
                continue

        at_top_level = (
            not in_double_colon
            and paren_depth == 0
            and bracket_depth == 0
            and brace_depth == 0
        )

        if at_top_level and ch in (",", "\n"):
            token = _clean_prompt_token("".join(buf))
            if token:
                tokens.append(token)
            buf.clear()
            i += 1
            continue

        if ch == "\n":
            # Newline inside a protected weight block becomes a comma separator.
            buf.append(", ")
            i += 1
            continue

        buf.append(ch)
        i += 1

    if buf:
        token = _clean_prompt_token("".join(buf))
        if token:
            tokens.append(token)

    return ", ".join(tokens)


def compose_nai_prompt(prompt: str, artist_tags: str) -> str:
    """Compose normalized artist tags and main prompt in NAI canonical ``<artist>, <prompt>`` order."""
    norm_artist = normalize_prompt(artist_tags)
    norm_prompt = normalize_prompt(prompt)
    if norm_artist and norm_prompt:
        return f"{norm_artist}, {norm_prompt}"
    return norm_artist or norm_prompt


def normalize_nai_char_captions(
    raw_captions: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Validate and normalize NovelAI V4/V4.5/V5 ``char_captions`` entries.

    Returns ``(positive_slots, negative_slots, use_coords)`` where:
    - ``positive_slots`` and ``negative_slots`` always have identical length (up to
      ``NAI_MAX_CHAR_CAPTIONS``).
    - Each slot carries ``{"char_caption": str, "centers": [{"x": float, "y": float}, ...]}``
      with coordinates clamped to ``[0.0, 1.0]`` (defaulting to ``[{"x": 0.5, "y": 0.5}]``).
    - ``use_coords`` is ``True`` iff at least one kept slot provided explicit valid coordinates.
    """
    if not raw_captions:
        return [], [], False
    if not isinstance(raw_captions, (list, tuple)):
        logger.warning(
            "Ignoring malformed NAI char_captions of type %s (expected list)",
            type(raw_captions).__name__,
        )
        return [], [], False

    positive_slots: list[dict[str, Any]] = []
    negative_slots: list[dict[str, Any]] = []
    has_explicit_coords = False

    for idx, item in enumerate(raw_captions):
        if len(positive_slots) >= NAI_MAX_CHAR_CAPTIONS:
            logger.warning(
                "Truncating NAI char_captions to max %d slots (received %d)",
                NAI_MAX_CHAR_CAPTIONS,
                len(raw_captions),
            )
            break
        if not isinstance(item, dict):
            logger.warning(
                "Skipped malformed NAI char_captions entry at index %d (type=%s)",
                idx,
                type(item).__name__,
            )
            continue

        raw_pos = item.get("char_caption")
        if not isinstance(raw_pos, str):
            logger.warning(
                "Skipped NAI char_captions entry at index %d: char_caption must be str (got %s)",
                idx,
                type(raw_pos).__name__,
            )
            continue
        pos_caption = normalize_prompt(raw_pos)
        if not pos_caption:
            logger.warning(
                "Skipped NAI char_captions entry at index %d: empty char_caption after normalization",
                idx,
            )
            continue

        raw_neg = item.get("negative_caption", "")
        if raw_neg is None:
            neg_caption = ""
        elif isinstance(raw_neg, str):
            neg_caption = normalize_prompt(raw_neg)
        else:
            logger.warning(
                "Ignored non-string negative_caption on NAI char_captions[%d] (type=%s)",
                idx,
                type(raw_neg).__name__,
            )
            neg_caption = ""

        parsed_centers: list[dict[str, float]] = []
        raw_centers = item.get("centers")
        if raw_centers is not None:
            if isinstance(raw_centers, (list, tuple)):
                for c_idx, pt in enumerate(raw_centers):
                    if not isinstance(pt, dict):
                        logger.warning(
                            "Skipped malformed center at char_captions[%d].centers[%d] (type=%s)",
                            idx,
                            c_idx,
                            type(pt).__name__,
                        )
                        continue
                    rx = pt.get("x")
                    ry = pt.get("y")
                    if isinstance(rx, bool) or isinstance(ry, bool):
                        logger.warning(
                            "Skipped boolean coordinate at char_captions[%d].centers[%d]",
                            idx,
                            c_idx,
                        )
                        continue
                    try:
                        fx = float(rx)
                        fy = float(ry)
                    except (TypeError, ValueError):
                        logger.warning(
                            "Skipped non-numeric coordinate at char_captions[%d].centers[%d]",
                            idx,
                            c_idx,
                        )
                        continue
                    if not (math.isfinite(fx) and math.isfinite(fy)):
                        logger.warning(
                            "Skipped non-finite coordinate at char_captions[%d].centers[%d]",
                            idx,
                            c_idx,
                        )
                        continue
                    parsed_centers.append(
                        {
                            "x": round(max(0.0, min(1.0, fx)), 4),
                            "y": round(max(0.0, min(1.0, fy)), 4),
                        }
                    )
            else:
                logger.warning(
                    "Ignored non-list centers on NAI char_captions[%d] (type=%s)",
                    idx,
                    type(raw_centers).__name__,
                )

        if parsed_centers:
            has_explicit_coords = True
            slot_centers = parsed_centers
        else:
            slot_centers = [{"x": 0.5, "y": 0.5}]

        positive_slots.append(
            {
                "char_caption": pos_caption,
                "centers": [dict(pt) for pt in slot_centers],
            }
        )
        negative_slots.append(
            {
                "char_caption": neg_caption,
                "centers": [dict(pt) for pt in slot_centers],
            }
        )

    return positive_slots, negative_slots, has_explicit_coords


def parse_resolution(resolution: str) -> tuple[int, int]:
    """Parse a ``WxH`` resolution string (e.g. ``832x1216``) into ``(width, height)``."""
    match = _RESOLUTION_RE.match(resolution or "")
    if not match:
        raise ValueError(f"分辨率格式无效（需为 宽x高，例如 832x1216）：{resolution!r}")
    return int(match.group(1)), int(match.group(2))


def normalize_nai_size(width: int, height: int) -> tuple[int, int]:
    """Normalize ``(width, height)`` to NAI constraints: multiples of 64, 64..1920, area <= 3,145,728."""
    w_in = int(width)
    h_in = int(height)
    if w_in <= 0 or h_in <= 0:
        raise ValueError(f"图片宽高必须为正整数（收到 {w_in}x{h_in}）")

    w = float(w_in)
    h = float(h_in)

    max_side = max(w, h)
    if max_side > NAI_MAX_SIDE:
        scale = NAI_MAX_SIDE / max_side
        w *= scale
        h *= scale

    area = w * h
    if area > NAI_MAX_PIXELS:
        scale = math.sqrt(NAI_MAX_PIXELS / area)
        w *= scale
        h *= scale

    nw = max(NAI_MIN_SIDE, min(NAI_MAX_SIDE, int(round(w / 64.0)) * 64))
    nh = max(NAI_MIN_SIDE, min(NAI_MAX_SIDE, int(round(h / 64.0)) * 64))

    # Rounding up to the nearest 64 can slightly cross NAI_MAX_PIXELS (e.g. 1792x1792).
    while nw * nh > NAI_MAX_PIXELS and (nw > NAI_MIN_SIDE or nh > NAI_MIN_SIDE):
        if nw >= nh and nw > NAI_MIN_SIDE:
            nw -= 64
        elif nh > NAI_MIN_SIDE:
            nh -= 64
        else:
            break

    return nw, nh


def extract_image_dimensions(raw: bytes) -> tuple[int | None, int | None]:
    """Extract ``(width, height)`` from raw PNG/JPEG/WebP/GIF bytes without external dependencies."""
    if not raw or len(raw) < 10:
        return None, None

    # 1. PNG (IHDR chunk at bytes 12..24)
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        return (w, h) if w > 0 and h > 0 else (None, None)

    # 2. GIF (logical screen descriptor at bytes 6..10)
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", raw[6:10])
        return (w, h) if w > 0 and h > 0 else (None, None)

    # 3. WebP (RIFF....WEBP followed by VP8 / VP8L / VP8X)
    if len(raw) >= 25 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        fourcc = raw[12:16]
        if fourcc == b"VP8 " and len(raw) >= 30 and raw[23:26] == b"\x9d\x01\x2a":
            w_raw, h_raw = struct.unpack("<HH", raw[26:30])
            w = w_raw & 0x3FFF
            h = h_raw & 0x3FFF
            return (w, h) if w > 0 and h > 0 else (None, None)
        if fourcc == b"VP8L" and len(raw) >= 25 and raw[20] == 0x2F:
            bits = struct.unpack("<I", raw[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return (w, h) if w > 0 and h > 0 else (None, None)
        if fourcc == b"VP8X" and len(raw) >= 30:
            w = int.from_bytes(raw[24:27], "little") + 1
            h = int.from_bytes(raw[27:30], "little") + 1
            return (w, h) if w > 0 and h > 0 else (None, None)
        return None, None

    # 4. JPEG (walk marker segments until SOF)
    if raw[:2] == b"\xff\xd8":
        n = len(raw)
        offset = 2
        while offset < n:
            if raw[offset] != 0xFF:
                offset += 1
                continue
            while offset < n and raw[offset] == 0xFF:
                offset += 1
            if offset >= n:
                break
            marker = raw[offset]
            offset += 1
            if marker == 0x00:
                continue
            if marker in _JPEG_STANDALONE_MARKERS:
                if marker == 0xD9:  # EOI
                    break
                continue
            if marker == 0xDA:  # SOS (image scan begins; SOF must precede SOS)
                break
            if offset + 2 > n:
                break
            seg_len = struct.unpack(">H", raw[offset : offset + 2])[0]
            if seg_len < 2 or offset + seg_len > n:
                break
            if marker in _JPEG_SOF_MARKERS and seg_len >= 7:
                h, w = struct.unpack(">HH", raw[offset + 3 : offset + 7])
                return (w, h) if w > 0 and h > 0 else (None, None)
            offset += seg_len

    return None, None


# ---------------------------------------------------------------------------
# Starbridge MOSS Image pure validation & computation helpers
# ---------------------------------------------------------------------------

_MOSS_TRAILING_SEP_RE = re.compile(r"[,，、;；\s]+$")
_MOSS_COMMA_SPLIT_RE = re.compile(r"\s*[,，]\s*")


def validate_moss_size(size: str) -> tuple[str, int, int]:
    """Validate and normalize a MOSS ``WIDTHxHEIGHT`` size string.

    - ``"auto"`` resolves to ``("768x1024", 768, 1024)``.
    - Enforces 16-pixel alignment on both sides, each side in ``256..4096``,
      and total pixel count in ``512*512..3840*2160`` (262,144..8,294,400).
    """
    if not isinstance(size, str):
        raise ValueError("MOSS 尺寸必须为字符串（例如 768x1024 或 auto）")
    cleaned = size.strip().lower()
    if cleaned == "auto":
        return DEFAULT_MOSS_SIZE, 768, 1024
    if not cleaned:
        raise ValueError("MOSS 尺寸不能为空（示例：768x1024）")

    w, h = parse_resolution(cleaned)
    if not (MOSS_MIN_SIDE <= w <= MOSS_MAX_SIDE and MOSS_MIN_SIDE <= h <= MOSS_MAX_SIDE):
        raise ValueError(
            f"MOSS 尺寸每边必须在 {MOSS_MIN_SIDE}–{MOSS_MAX_SIDE} 像素之间（收到 {w}x{h}）"
        )
    if w % 16 != 0 or h % 16 != 0:
        raise ValueError(f"MOSS 尺寸宽和高必须为 16 的倍数（收到 {w}x{h}）")

    pixels = w * h
    if not (MOSS_MIN_PIXELS <= pixels <= MOSS_MAX_PIXELS):
        raise ValueError(
            f"MOSS 总像素必须在 512×512 ({MOSS_MIN_PIXELS}) 至 3840×2160 ({MOSS_MAX_PIXELS}) 之间"
            f"（收到 {w}x{h}={pixels}）"
        )
    return f"{w}x{h}", w, h


def is_moss_4k_size(size: str) -> bool:
    """Return True iff ``size`` parses to a pixel count strictly above 2048×2048 (4K tier)."""
    if not isinstance(size, str):
        return False
    cleaned = size.strip().lower()
    if not cleaned or cleaned == "auto":
        return False
    try:
        w, h = parse_resolution(cleaned)
    except ValueError:
        return False
    return (w * h) > MOSS_2K_MAX_PIXELS


def compute_moss_work(steps: int, cfg: float, sampler: str) -> int:
    """Compute MOSS sampling work score ``W``.

    Formula: ``(2 * steps - 1 if second_order else steps) * (2 if cfg > 1 else 1)``.
    """
    if isinstance(steps, bool):
        raise ValueError("MOSS steps 必须为正整数")
    try:
        steps_int = int(steps)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MOSS steps 必须为正整数（收到 {steps!r}）") from exc
    if steps_int < 1:
        raise ValueError(f"MOSS steps 必须为正整数（收到 {steps!r}）")

    if isinstance(cfg, bool):
        raise ValueError("MOSS cfg 必须为数值")
    try:
        cfg_val = float(cfg)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MOSS cfg 必须为数值（收到 {cfg!r}）") from exc
    if not math.isfinite(cfg_val):
        raise ValueError(f"MOSS cfg 必须为有限数值（收到 {cfg!r}）")

    sampler_clean = (sampler or "").strip().lower()
    step_units = (2 * steps_int - 1) if sampler_clean in MOSS_SECOND_ORDER_SAMPLERS else steps_int
    cfg_multiplier = 2 if cfg_val > 1.0 else 1
    return step_units * cfg_multiplier


def evaluate_moss_sampling_budget(
    *,
    quality: str,
    steps: int | None = None,
    cfg: float | None = None,
    sampler: str | None = None,
    is_edit: bool = False,
) -> dict[str, Any]:
    """Evaluate effective MOSS sampling parameters against the selected quality tier budget."""
    raw_tier = (quality or "").strip().lower()
    if not raw_tier or raw_tier == "auto":
        tier = DEFAULT_MOSS_QUALITY
    elif raw_tier in MOSS_QUALITIES:
        tier = raw_tier
    else:
        raise ValueError(
            f"不支持的 MOSS 质量档位：{quality!r}（仅支持 {', '.join(MOSS_QUALITIES)}）"
        )

    tier_defaults = MOSS_TIER_DEFAULTS[tier]
    default_cfg = MOSS_EDIT_DEFAULT_CFG[tier] if is_edit else float(tier_defaults["cfg"])
    eff_steps = int(steps) if steps is not None else int(tier_defaults["steps"])
    eff_cfg = float(cfg) if cfg is not None else default_cfg
    explicit_sampler = (sampler or "").strip()
    eff_sampler = explicit_sampler if explicit_sampler else str(tier_defaults["sampler"])

    work = compute_moss_work(eff_steps, eff_cfg, eff_sampler)
    budget = int(tier_defaults["budget"])
    over_budget = work > budget

    suggested_tier: str | None = None
    for candidate in MOSS_QUALITIES:
        cand_defaults = MOSS_TIER_DEFAULTS[candidate]
        cand_cfg_default = MOSS_EDIT_DEFAULT_CFG[candidate] if is_edit else float(cand_defaults["cfg"])
        cand_steps = int(steps) if steps is not None else int(cand_defaults["steps"])
        cand_cfg = float(cfg) if cfg is not None else cand_cfg_default
        cand_sampler = explicit_sampler if explicit_sampler else str(cand_defaults["sampler"])
        if compute_moss_work(cand_steps, cand_cfg, cand_sampler) <= int(cand_defaults["budget"]):
            suggested_tier = candidate
            break

    return {
        "tier": tier,
        "steps": eff_steps,
        "cfg": eff_cfg,
        "sampler": eff_sampler,
        "work": work,
        "budget": budget,
        "over_budget": over_budget,
        "suggested_tier": suggested_tier,
    }


def normalize_moss_loras(
    raw: Any,
    *,
    max_mix: int = MOSS_MAX_MIX,
    strict_single_edit: bool = True,
) -> list[dict[str, Any]]:
    """Validate and normalize a MOSS LoRA selection list.

    - Enforces unique positive integer ``slot >= 1`` and total count ``<= max_mix``.
    - Enforces non-zero ``strength`` in ``[-2.0, 2.0]`` (default ``0.6`` if omitted).
    - For ``kind == "edit"``, requires ``strength > 0``; when ``strict_single_edit=True``
      also enforces at most one edit LoRA.
    - Preserves local metadata fields (``name``, ``kind``, ``scope``, ``edit_format``,
      ``max_references``) for UI display and runtime compatibility filtering.
    """
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("MOSS LoRA 列表必须为数组")
    if max_mix < 1:
        raise ValueError("max_mix 必须为正整数")
    if len(raw) > max_mix:
        raise ValueError(f"MOSS LoRA 最多混用 {max_mix} 项（当前 {len(raw)} 项）")

    normalized: list[dict[str, Any]] = []
    seen_slots: set[int] = set()
    edit_count = 0

    for pos, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {pos} 个 MOSS LoRA 项格式无效，必须为对象")

        raw_slot = item.get("slot")
        if isinstance(raw_slot, bool) or raw_slot is None:
            raise ValueError(f"第 {pos} 个 MOSS LoRA 缺少有效的正整数槽位 slot")
        try:
            if isinstance(raw_slot, float) and not raw_slot.is_integer():
                raise ValueError("non-integer slot")
            slot = int(raw_slot)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第 {pos} 个 MOSS LoRA 槽位 slot 必须为正整数") from exc
        if slot < 1:
            raise ValueError(f"第 {pos} 个 MOSS LoRA 槽位 slot 必须 >= 1（收到 {slot}）")
        if slot in seen_slots:
            raise ValueError(f"MOSS LoRA 槽位 #{slot} 重复")
        seen_slots.add(slot)

        raw_strength = item.get("strength", 0.6)
        if raw_strength is None:
            strength = 0.6
        elif isinstance(raw_strength, bool):
            raise ValueError(f"MOSS LoRA #{slot} 权重 strength 必须为数值")
        else:
            try:
                strength = float(raw_strength)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"MOSS LoRA #{slot} 权重 strength 必须为数值") from exc
        if (
            not math.isfinite(strength)
            or strength < MOSS_LORA_STRENGTH_MIN
            or strength > MOSS_LORA_STRENGTH_MAX
            or strength == 0.0
        ):
            raise ValueError(
                f"MOSS LoRA #{slot} 权重必须在 {MOSS_LORA_STRENGTH_MIN:g} 到 {MOSS_LORA_STRENGTH_MAX:g} 之间且不能为 0"
            )
        strength = round(strength, 4)

        raw_kind = item.get("kind")
        kind = str(raw_kind or "standard").strip().lower() or "standard"
        if kind == "edit":
            if strength <= 0.0:
                raise ValueError(f"人物一致性编辑 LoRA #{slot} 权重必须大于 0（收到 {strength}）")
            edit_count += 1
            if strict_single_edit and edit_count > 1:
                raise ValueError("人物一致性编辑 LoRA 每次最多选择 1 个")

        raw_name = item.get("name")
        name = str(raw_name).strip() if isinstance(raw_name, str) else ""

        raw_scope = item.get("scope")
        scope = str(raw_scope).strip().lower() if isinstance(raw_scope, str) else ""

        raw_edit_format = item.get("edit_format")
        edit_format = str(raw_edit_format).strip() if isinstance(raw_edit_format, str) else ""

        raw_max_refs = item.get("max_references")
        max_references: int | None = None
        if raw_max_refs is not None and not isinstance(raw_max_refs, bool):
            try:
                parsed_max_refs = int(raw_max_refs)
                if parsed_max_refs >= 1:
                    max_references = parsed_max_refs
            except (TypeError, ValueError):
                logger.warning(
                    "Ignored malformed max_references=%r on MOSS LoRA #%d",
                    raw_max_refs,
                    slot,
                )

        normalized.append(
            {
                "slot": slot,
                "strength": strength,
                "name": name,
                "kind": kind,
                "scope": scope,
                "edit_format": edit_format,
                "max_references": max_references,
            }
        )

    return normalized


def normalize_moss_post(raw: Any) -> dict[str, float]:
    """Validate MOSS optical post-processing settings (5 keys in ``[0, 1]``, dropping ``<= 0``)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("MOSS 光学后期 post 配置必须为对象")

    cleaned: dict[str, float] = {}
    for key, value in raw.items():
        if key not in MOSS_POST_KEYS:
            raise ValueError(
                f"不支持的 MOSS 光学后期参数：{key!r}（仅支持 {', '.join(MOSS_POST_KEYS)}）"
            )
        if value is None:
            continue
        if isinstance(value, bool):
            raise ValueError(f"MOSS 后期参数 {key} 必须为 0 到 1 之间的数值")
        try:
            num = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"MOSS 后期参数 {key} 必须为 0 到 1 之间的数值") from exc
        if not math.isfinite(num) or num < 0.0 or num > 1.0:
            raise ValueError(f"MOSS 后期参数 {key} 必须在 0 到 1 之间（收到 {value!r}）")
        if num <= 0.0:
            continue
        cleaned[key] = round(num, 4)
    return cleaned


def _truncate_moss_negative_prompt(text: str, max_chars: int) -> str:
    """Safely truncate MOSS negative prompt on a comma boundary to ``<= max_chars``."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    prefix = text[:max_chars]
    # If the very next character is already a comma separator, keep the entire prefix cleanly.
    if text[max_chars] in (",", "，"):
        exact = _MOSS_TRAILING_SEP_RE.sub("", prefix).strip()
        if exact:
            logger.info(
                "Truncated MOSS negative_prompt at exact comma boundary: %d -> %d chars (limit=%d)",
                len(text),
                len(exact),
                max_chars,
            )
            return exact

    last_comma = max(prefix.rfind(","), prefix.rfind("，"))
    if last_comma > 0:
        truncated = _MOSS_TRAILING_SEP_RE.sub("", prefix[:last_comma]).strip()
        if truncated:
            logger.info(
                "Truncated MOSS negative_prompt on comma boundary: %d -> %d chars (limit=%d)",
                len(text),
                len(truncated),
                max_chars,
            )
            return truncated

    hard_cut = _MOSS_TRAILING_SEP_RE.sub("", prefix).strip() or prefix
    logger.info(
        "Truncated MOSS negative_prompt without comma boundary: %d -> %d chars (limit=%d)",
        len(text),
        len(hard_cut),
        max_chars,
    )
    return hard_cut


def compose_moss_prompt_and_negative(
    prompt: str,
    *,
    negative_prompt: str = "",
    quality_preset: str = "none",
    negative_preset: str = "none",
    max_negative_chars: int = MOSS_MAX_NEGATIVE_CHARS,
) -> tuple[str, str]:
    """Idempotently append local MOSS quality & negative presets and bound negative length.

    Matches Starbridge ImagePlayground local preset composition:
    - ``quality_preset == "default"`` appends the Chinese quality suffix with ``"，"``
      when ``prompt`` is non-empty and does not already contain the preset text.
    - ``negative_preset`` (``"default"`` / ``"clean"``) merges missing tags with ``", "``
      and safely truncates the combined ``negative_prompt`` to ``<= max_negative_chars``.
    """
    raw_prompt = prompt if isinstance(prompt, str) else ""
    stripped_prompt = raw_prompt.strip()

    q_key = (quality_preset or "none").strip().lower()
    if q_key not in MOSS_QUALITY_PRESET_TEXTS:
        logger.warning("Unknown MOSS quality_preset=%r; falling back to 'none'", quality_preset)
        q_key = "none"
    q_text = MOSS_QUALITY_PRESET_TEXTS[q_key]

    if stripped_prompt and q_text:
        if q_text.lower() in stripped_prompt.lower():
            final_prompt = stripped_prompt
        else:
            head = _MOSS_TRAILING_SEP_RE.sub("", stripped_prompt)
            final_prompt = f"{head}，{q_text}" if head else q_text
    else:
        final_prompt = stripped_prompt

    n_key = (negative_preset or "none").strip().lower()
    if n_key not in MOSS_NEGATIVE_PRESET_TEXTS:
        logger.warning("Unknown MOSS negative_preset=%r; falling back to 'none'", negative_preset)
        n_key = "none"
    n_text = MOSS_NEGATIVE_PRESET_TEXTS[n_key]

    user_neg = (negative_prompt if isinstance(negative_prompt, str) else "").strip()
    if user_neg and n_text:
        if n_text.lower() in user_neg.lower():
            combined_neg = user_neg
        else:
            existing_tags = {
                tok.strip().lower()
                for tok in _MOSS_COMMA_SPLIT_RE.split(user_neg)
                if tok.strip()
            }
            extra_tags = [
                tok.strip()
                for tok in _MOSS_COMMA_SPLIT_RE.split(n_text)
                if tok.strip() and tok.strip().lower() not in existing_tags
            ]
            if extra_tags:
                head = _MOSS_TRAILING_SEP_RE.sub("", user_neg)
                suffix = ", ".join(extra_tags)
                combined_neg = f"{head}, {suffix}" if head else suffix
            else:
                combined_neg = user_neg
    else:
        combined_neg = user_neg or n_text

    final_negative = _truncate_moss_negative_prompt(combined_neg, max_negative_chars)
    return final_prompt, final_negative
