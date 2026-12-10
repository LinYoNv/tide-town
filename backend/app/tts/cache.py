"""TTS content-hash cache, encrypted config, atomic disk storage, and 500 MB LRU eviction."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import secrets as py_secrets
import sqlite3
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import AppError, Settings
from app.db.crypto import SecretManager, atomic_write_bytes, mask_secret_tail
from app.db.database import Database, utc_now_iso
from app.tts.base import (
    DEFAULT_AUDIO_CACHE_MAX_BYTES,
    DEFAULT_TTS_BASE_URL,
    DEFAULT_TTS_FORMAT,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_PROVIDER,
    DEFAULT_TTS_PROXY_URL,
    DEFAULT_TTS_SPEED,
    DEFAULT_TTS_TEXT_FILTER,
    DEFAULT_TTS_VOLUME,
    FISH_AUDIO_SUPPORTED_MODELS,
    SUPPORTED_AUDIO_FORMATS,
    SUPPORTED_TTS_PROVIDERS,
    VOICE_MAX_CHARS_DEFAULT,
    VOICE_MAX_SECONDS_DEFAULT,
    TTSProvider,
    TTSRequest,
    clamp_voice_text,
    compute_target_speed_for_duration,
    default_tts_text_filter,
    estimate_speech_duration_sec,
    has_speakable_content,
    media_type_for_format,
    normalize_audio_format,
    normalize_tts_text_filter,
    preprocess_tts_text,
    probe_audio_duration_ms,
)
from app.tts.fish_audio import FishAudioTTSProvider, normalize_proxy_url, redact_proxy_url

logger = logging.getLogger(__name__)

TTS_CONFIG_KEY = "tts_config"
AUDIO_CACHE_MAX_BYTES_KEY = "audio_cache_max_bytes"

_SAFE_ASSET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

_LLM_VOICE_COOLDOWN_RANGE = (0, 20)
_LLM_VOICE_MAX_SECONDS_RANGE = (5, 120)
_LLM_VOICE_MAX_CHARS_RANGE = (40, 800)

DEFAULT_TTS_CONFIG: dict[str, Any] = {
    "enabled": True,
    "provider": DEFAULT_TTS_PROVIDER,
    "base_url": DEFAULT_TTS_BASE_URL,
    "proxy_url": DEFAULT_TTS_PROXY_URL,
    "api_key_enc": None,
    "model_id": DEFAULT_TTS_MODEL,
    "format": DEFAULT_TTS_FORMAT,
    "speed": DEFAULT_TTS_SPEED,
    "volume": DEFAULT_TTS_VOLUME,
    "auto_voice_in_phone": False,
    "auto_voice_autonomous": False,
    "llm_voice_enabled": True,
    "llm_voice_cooldown_turns": 2,
    "llm_voice_max_seconds": VOICE_MAX_SECONDS_DEFAULT,
    "llm_voice_max_chars": VOICE_MAX_CHARS_DEFAULT,
    "allow_default_voice_fallback": True,
    "audio_cache_max_bytes": DEFAULT_AUDIO_CACHE_MAX_BYTES,
    "text_filter": dict(DEFAULT_TTS_TEXT_FILTER),
}


def compute_content_hash(
    *,
    provider: str,
    model_id: str,
    voice_id: str | None,
    speed: float,
    volume: float,
    fmt: str,
    adapted_text: str,
) -> str:
    """Compute deterministic SHA-256 content hash for TTS deduplication."""
    voice_part = (voice_id or "").strip()
    key_str = (
        f"{provider}|{model_id}|{voice_part}|"
        f"{float(speed)}|{float(volume)}|{fmt}|{adapted_text}"
    )
    return hashlib.sha256(key_str.encode("utf-8")).hexdigest()


def _parse_iso_ns(iso_str: str | None) -> int:
    if not iso_str:
        return 0
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return int(dt.timestamp() * 1_000_000_000)
    except Exception:
        return 0


def _validate_speed(value: Any) -> float:
    if isinstance(value, bool):
        raise AppError("ERR_TTS_INVALID_CONFIG", f"无效的语速参数：{value}", status_code=400)
    try:
        speed = float(value)
    except (TypeError, ValueError) as exc:
        raise AppError("ERR_TTS_INVALID_CONFIG", f"无效的语速参数：{value}", status_code=400) from exc
    if not math.isfinite(speed) or not (0.5 <= speed <= 2.0):
        raise AppError("ERR_TTS_INVALID_CONFIG", "语速必须在 0.5 到 2.0 之间", status_code=400)
    return speed


def _validate_volume(value: Any) -> float:
    if isinstance(value, bool):
        raise AppError("ERR_TTS_INVALID_CONFIG", f"无效的音量参数：{value}", status_code=400)
    try:
        volume = float(value)
    except (TypeError, ValueError) as exc:
        raise AppError("ERR_TTS_INVALID_CONFIG", f"无效的音量参数：{value}", status_code=400) from exc
    if not math.isfinite(volume) or not (-20.0 <= volume <= 20.0):
        raise AppError("ERR_TTS_INVALID_CONFIG", "音量增益必须在 -20.0 到 20.0 dB 之间", status_code=400)
    return volume


def _validate_bool_config(value: Any, *, field_label: str) -> bool:
    if not isinstance(value, bool):
        raise AppError("ERR_TTS_INVALID_CONFIG", f"{field_label}必须为布尔值", status_code=400)
    return value


def _validate_int_range(value: Any, *, field_label: str, min_val: int, max_val: int) -> int:
    if isinstance(value, bool):
        raise AppError("ERR_TTS_INVALID_CONFIG", f"{field_label}必须为整数", status_code=400)
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise AppError("ERR_TTS_INVALID_CONFIG", f"{field_label}必须为整数", status_code=400)
        int_val = int(value)
    else:
        try:
            int_val = int(value)
        except (TypeError, ValueError) as exc:
            raise AppError("ERR_TTS_INVALID_CONFIG", f"{field_label}必须为整数", status_code=400) from exc
    if not (min_val <= int_val <= max_val):
        raise AppError(
            "ERR_TTS_INVALID_CONFIG",
            f"{field_label}必须在 {min_val} 到 {max_val} 之间",
            status_code=400,
        )
    return int_val


def _coerce_stored_int_range(
    value: Any,
    *,
    key: str,
    default: int,
    min_val: int,
    max_val: int,
) -> int:
    if isinstance(value, bool):
        logger.warning("Invalid stored tts_config.%s (%r); falling back to default %d", key, value, default)
        return default
    try:
        if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
            raise ValueError("non-integral float")
        parsed = int(value)
    except (TypeError, ValueError):
        logger.warning("Invalid stored tts_config.%s (%r); falling back to default %d", key, value, default)
        return default
    if not (min_val <= parsed <= max_val):
        logger.warning(
            "Out-of-range stored tts_config.%s=%d (allowed %d..%d); falling back to default %d",
            key,
            parsed,
            min_val,
            max_val,
            default,
        )
        return default
    return parsed


def _validate_base_url(value: Any) -> str:
    cleaned = str(value or "").strip().rstrip("/")
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise AppError("ERR_TTS_INVALID_CONFIG", "TTS Base URL 必须以 http:// 或 https:// 开头", status_code=400)
    return cleaned


def _validate_proxy_url(value: Any) -> str:
    try:
        return normalize_proxy_url("" if value is None else value)
    except ValueError as exc:
        raise AppError("ERR_TTS_INVALID_CONFIG", str(exc), status_code=400) from exc


def _validate_provider_name(value: Any) -> str:
    cleaned = str(value or DEFAULT_TTS_PROVIDER).strip().lower()
    if cleaned not in SUPPORTED_TTS_PROVIDERS:
        raise AppError(
            "ERR_TTS_UNSUPPORTED_PROVIDER",
            f"不支持的 TTS 供应商：{value}",
            status_code=400,
            detail={"supported_providers": sorted(SUPPORTED_TTS_PROVIDERS)},
        )
    return cleaned


def _validate_model_id(value: Any) -> str:
    cleaned = str(value or "").strip()
    if not cleaned or len(cleaned) > 100:
        raise AppError("ERR_TTS_INVALID_CONFIG", "TTS 模型 ID 不能为空且长度不超过 100 字符", status_code=400)
    return cleaned


class TTSCacheService:
    """Manages TTS configuration, content-hash deduplication, atomic disk cache, and LRU eviction."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        secrets: SecretManager | None = None,
        provider_factory: Callable[[dict[str, Any]], TTSProvider] | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self._secrets = secrets
        self._provider_factory = provider_factory
        self._last_access_ns: dict[str, int] = {}
        self._last_tick_ns: int = 0
        self._in_flight_locks: dict[str, tuple[asyncio.Lock, int]] = {}

    @property
    def secrets(self) -> SecretManager:
        if self._secrets is None:
            self._secrets = SecretManager(self.settings.secret_path)
        return self._secrets

    # ------------------------------------------------------------------
    # Configuration & supply/policy decoupling
    # ------------------------------------------------------------------

    async def get_raw_config(self) -> dict[str, Any]:
        """Load merged internal TTS config (contains ``api_key_enc``, never expose externally)."""
        stored = await self.db.get_config(TTS_CONFIG_KEY)
        merged: dict[str, Any] = dict(DEFAULT_TTS_CONFIG)
        if isinstance(stored, dict):
            for key in DEFAULT_TTS_CONFIG:
                if key in stored:
                    merged[key] = stored[key]
            # Support legacy/alias key if someone seeded tts_enabled directly in system_config.
            if "enabled" not in stored and "tts_enabled" in stored:
                merged["enabled"] = bool(stored["tts_enabled"])

        # Honor standalone system_config['audio_cache_max_bytes'] override when present.
        standalone_max = await self.db.get_config(AUDIO_CACHE_MAX_BYTES_KEY)
        if isinstance(standalone_max, (int, float)) and int(standalone_max) > 0:
            merged["audio_cache_max_bytes"] = int(standalone_max)
        else:
            raw_max = merged.get("audio_cache_max_bytes")
            if not isinstance(raw_max, (int, float)) or int(raw_max) <= 0:
                merged["audio_cache_max_bytes"] = DEFAULT_AUDIO_CACHE_MAX_BYTES
            else:
                merged["audio_cache_max_bytes"] = int(raw_max)

        merged["enabled"] = bool(merged["enabled"])
        merged["auto_voice_in_phone"] = bool(merged["auto_voice_in_phone"])
        merged["auto_voice_autonomous"] = bool(merged["auto_voice_autonomous"])
        merged["llm_voice_enabled"] = bool(merged["llm_voice_enabled"])
        merged["llm_voice_cooldown_turns"] = _coerce_stored_int_range(
            merged.get("llm_voice_cooldown_turns"),
            key="llm_voice_cooldown_turns",
            default=int(DEFAULT_TTS_CONFIG["llm_voice_cooldown_turns"]),
            min_val=_LLM_VOICE_COOLDOWN_RANGE[0],
            max_val=_LLM_VOICE_COOLDOWN_RANGE[1],
        )
        merged["llm_voice_max_seconds"] = _coerce_stored_int_range(
            merged.get("llm_voice_max_seconds"),
            key="llm_voice_max_seconds",
            default=int(DEFAULT_TTS_CONFIG["llm_voice_max_seconds"]),
            min_val=_LLM_VOICE_MAX_SECONDS_RANGE[0],
            max_val=_LLM_VOICE_MAX_SECONDS_RANGE[1],
        )
        merged["llm_voice_max_chars"] = _coerce_stored_int_range(
            merged.get("llm_voice_max_chars"),
            key="llm_voice_max_chars",
            default=int(DEFAULT_TTS_CONFIG["llm_voice_max_chars"]),
            min_val=_LLM_VOICE_MAX_CHARS_RANGE[0],
            max_val=_LLM_VOICE_MAX_CHARS_RANGE[1],
        )
        merged["allow_default_voice_fallback"] = bool(merged["allow_default_voice_fallback"])
        merged["speed"] = float(merged["speed"])
        merged["volume"] = float(merged["volume"])
        raw_proxy = merged.get("proxy_url")
        if raw_proxy is None:
            merged["proxy_url"] = ""
        else:
            try:
                merged["proxy_url"] = normalize_proxy_url(str(raw_proxy))
            except ValueError:
                logger.warning(
                    "Invalid stored tts_config.proxy_url (%s); falling back to direct connection",
                    redact_proxy_url(str(raw_proxy)),
                )
                merged["proxy_url"] = ""

        raw_filter = merged.get("text_filter")
        if raw_filter is None:
            merged["text_filter"] = default_tts_text_filter()
        else:
            try:
                merged["text_filter"] = normalize_tts_text_filter(raw_filter)
            except ValueError as exc:
                logger.warning(
                    "Invalid stored tts_config.text_filter (%s); falling back to defaults",
                    exc,
                )
                merged["text_filter"] = default_tts_text_filter()
        return merged

    async def get_cache_max_bytes(self) -> int:
        cfg = await self.get_raw_config()
        return int(cfg["audio_cache_max_bytes"])

    async def get_cache_stats(self) -> dict[str, Any]:
        row = await self.db.fetchone(
            "SELECT COUNT(*) AS cnt, COALESCE(SUM(byte_size), 0) AS total_bytes FROM audio_assets"
        )
        max_bytes = await self.get_cache_max_bytes()
        used_bytes = int(row["total_bytes"]) if row is not None else 0
        asset_count = int(row["cnt"]) if row is not None else 0
        return {
            "cache_used_bytes": used_bytes,
            "cache_asset_count": asset_count,
            "audio_cache_max_bytes": max_bytes,
            "cache_max_mb": round(max_bytes / (1024 * 1024), 4),
        }

    def _decrypt_api_key_optional(self, api_key_enc: str | None) -> str | None:
        if not api_key_enc:
            return None
        try:
            return self.secrets.decrypt(api_key_enc)
        except Exception:
            logger.warning("Failed to decrypt system_config.tts_config api_key_enc")
            return None

    async def get_public_config(self) -> dict[str, Any]:
        """Return redacted TTS configuration + LRU cache statistics (zero plaintext API key)."""
        cfg = await self.get_raw_config()
        stats = await self.get_cache_stats()

        api_key_enc = cfg.get("api_key_enc")
        has_api_key = bool(api_key_enc)
        key_hint: str | None = None
        if api_key_enc:
            plaintext = self._decrypt_api_key_optional(api_key_enc)
            key_hint = mask_secret_tail(plaintext) if plaintext else "****"

        return {
            "enabled": bool(cfg["enabled"]),
            "tts_enabled": bool(cfg["enabled"]),
            "provider": str(cfg["provider"]),
            "base_url": str(cfg["base_url"]),
            "proxy_url": str(cfg["proxy_url"]),
            "model_id": str(cfg["model_id"]),
            "format": normalize_audio_format(cfg["format"]),
            "speed": float(cfg["speed"]),
            "volume": float(cfg["volume"]),
            "has_api_key": has_api_key,
            "key_hint": key_hint,
            "auto_voice_in_phone": bool(cfg["auto_voice_in_phone"]),
            "auto_voice_autonomous": bool(cfg["auto_voice_autonomous"]),
            "llm_voice_enabled": bool(cfg["llm_voice_enabled"]),
            "llm_voice_cooldown_turns": int(cfg["llm_voice_cooldown_turns"]),
            "llm_voice_max_seconds": int(cfg["llm_voice_max_seconds"]),
            "llm_voice_max_chars": int(cfg["llm_voice_max_chars"]),
            "allow_default_voice_fallback": bool(cfg["allow_default_voice_fallback"]),
            "text_filter": normalize_tts_text_filter(cfg.get("text_filter")),
            "cache_max_mb": stats["cache_max_mb"],
            "audio_cache_max_bytes": stats["audio_cache_max_bytes"],
            "cache_used_bytes": stats["cache_used_bytes"],
            "cache_asset_count": stats["cache_asset_count"],
            "supported_models": list(FISH_AUDIO_SUPPORTED_MODELS),
            "supported_formats": sorted(SUPPORTED_AUDIO_FORMATS),
        }

    async def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist TTS configuration (encrypting any provided API key)."""
        current = await self.get_raw_config()
        next_cfg = dict(current)

        enabled_val = updates.get("enabled")
        tts_enabled_val = updates.get("tts_enabled")
        if enabled_val is not None and tts_enabled_val is not None and bool(enabled_val) != bool(tts_enabled_val):
            raise AppError(
                "ERR_TTS_INVALID_CONFIG",
                "enabled 与 tts_enabled 字段取值冲突",
                status_code=400,
            )
        if enabled_val is not None:
            next_cfg["enabled"] = bool(enabled_val)
        elif tts_enabled_val is not None:
            next_cfg["enabled"] = bool(tts_enabled_val)

        if updates.get("provider") is not None:
            next_cfg["provider"] = _validate_provider_name(updates["provider"])

        if updates.get("base_url") is not None:
            next_cfg["base_url"] = _validate_base_url(updates["base_url"])

        if "proxy_url" in updates and updates["proxy_url"] is not None:
            next_cfg["proxy_url"] = _validate_proxy_url(updates["proxy_url"])

        if updates.get("model_id") is not None:
            next_cfg["model_id"] = _validate_model_id(updates["model_id"])

        if updates.get("format") is not None:
            next_cfg["format"] = normalize_audio_format(updates["format"])

        if updates.get("speed") is not None:
            next_cfg["speed"] = _validate_speed(updates["speed"])

        if updates.get("volume") is not None:
            next_cfg["volume"] = _validate_volume(updates["volume"])

        if updates.get("auto_voice_in_phone") is not None:
            next_cfg["auto_voice_in_phone"] = bool(updates["auto_voice_in_phone"])

        if updates.get("auto_voice_autonomous") is not None:
            next_cfg["auto_voice_autonomous"] = bool(updates["auto_voice_autonomous"])

        if updates.get("llm_voice_enabled") is not None:
            next_cfg["llm_voice_enabled"] = _validate_bool_config(
                updates["llm_voice_enabled"],
                field_label="主动/LLM 语音开关",
            )

        if updates.get("llm_voice_cooldown_turns") is not None:
            next_cfg["llm_voice_cooldown_turns"] = _validate_int_range(
                updates["llm_voice_cooldown_turns"],
                field_label="主动语音冷却轮数",
                min_val=_LLM_VOICE_COOLDOWN_RANGE[0],
                max_val=_LLM_VOICE_COOLDOWN_RANGE[1],
            )

        if updates.get("llm_voice_max_seconds") is not None:
            next_cfg["llm_voice_max_seconds"] = _validate_int_range(
                updates["llm_voice_max_seconds"],
                field_label="单条语音最长秒数",
                min_val=_LLM_VOICE_MAX_SECONDS_RANGE[0],
                max_val=_LLM_VOICE_MAX_SECONDS_RANGE[1],
            )

        if updates.get("llm_voice_max_chars") is not None:
            next_cfg["llm_voice_max_chars"] = _validate_int_range(
                updates["llm_voice_max_chars"],
                field_label="单条语音字数上限",
                min_val=_LLM_VOICE_MAX_CHARS_RANGE[0],
                max_val=_LLM_VOICE_MAX_CHARS_RANGE[1],
            )

        if updates.get("allow_default_voice_fallback") is not None:
            next_cfg["allow_default_voice_fallback"] = _validate_bool_config(
                updates["allow_default_voice_fallback"],
                field_label="空音色默认兜底开关",
            )

        if "text_filter" in updates and updates["text_filter"] is not None:
            raw_tf = updates["text_filter"]
            if not isinstance(raw_tf, dict):
                raise AppError(
                    "ERR_INVALID_TTS_FILTER",
                    "朗读正文过滤配置必须为 JSON 对象",
                    status_code=400,
                )
            base_tf = normalize_tts_text_filter(current.get("text_filter"))
            merged_tf = {**base_tf, **raw_tf}
            try:
                next_cfg["text_filter"] = normalize_tts_text_filter(merged_tf)
            except ValueError as exc:
                raise AppError(
                    "ERR_INVALID_TTS_FILTER",
                    str(exc),
                    status_code=400,
                ) from exc

        limit_updated = False
        if updates.get("audio_cache_max_bytes") is not None:
            raw_bytes = updates["audio_cache_max_bytes"]
            try:
                max_bytes = int(raw_bytes)
            except (TypeError, ValueError) as exc:
                raise AppError("ERR_TTS_INVALID_CONFIG", "音频缓存上限必须为正整数", status_code=400) from exc
            if max_bytes <= 0:
                raise AppError("ERR_TTS_INVALID_CONFIG", "音频缓存上限必须大于 0 字节", status_code=400)
            next_cfg["audio_cache_max_bytes"] = max_bytes
            limit_updated = True
        elif updates.get("cache_max_mb") is not None:
            raw_mb = updates["cache_max_mb"]
            try:
                mb_val = float(raw_mb)
            except (TypeError, ValueError) as exc:
                raise AppError("ERR_TTS_INVALID_CONFIG", "音频缓存上限 (MB) 必须为正数", status_code=400) from exc
            if mb_val <= 0:
                raise AppError("ERR_TTS_INVALID_CONFIG", "音频缓存上限 (MB) 必须大于 0", status_code=400)
            next_cfg["audio_cache_max_bytes"] = max(1, int(round(mb_val * 1024 * 1024)))
            limit_updated = True

        # Encrypt API key if supplied; keep existing encrypted key unless clear_api_key=True.
        clear_api_key = bool(updates.get("clear_api_key", False))
        raw_api_key = updates.get("api_key")
        if clear_api_key:
            next_cfg["api_key_enc"] = None
        elif isinstance(raw_api_key, str) and raw_api_key.strip():
            next_cfg["api_key_enc"] = self.secrets.encrypt(raw_api_key.strip())

        # Strip any accidental plaintext key field before persisting.
        next_cfg.pop("api_key", None)
        next_cfg.pop("tts_enabled", None)

        now = utc_now_iso()
        payload = json.dumps(next_cfg, ensure_ascii=False)
        async with self.db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (TTS_CONFIG_KEY, payload, now),
            )
            if limit_updated:
                await conn.execute(
                    "DELETE FROM system_config WHERE key = ?",
                    (AUDIO_CACHE_MAX_BYTES_KEY,),
                )

        if limit_updated:
            await self.enforce_lru_limit()

        return await self.get_public_config()

    async def should_auto_voice(self, *, channel: str, autonomous: bool = False) -> bool:
        """Evaluate auto-voice policy independently from manual on-demand TTS capability."""
        cfg = await self.get_raw_config()
        if not cfg["enabled"]:
            return False
        if autonomous:
            return bool(cfg["auto_voice_autonomous"])
        if channel == "phone":
            return bool(cfg["auto_voice_in_phone"])
        return False

    async def preview_text(
        self,
        *,
        text: str,
        model_id: str | None = None,
        text_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dry-run TTS text filtering & emotion-tag adaptation with zero external calls."""
        cfg = await self.get_raw_config()
        resolved_model_id = _validate_model_id(model_id or cfg["model_id"])

        if text_filter is not None:
            if not isinstance(text_filter, dict):
                raise AppError(
                    "ERR_INVALID_TTS_FILTER",
                    "朗读正文过滤配置必须为 JSON 对象",
                    status_code=400,
                )
            base_tf = normalize_tts_text_filter(cfg.get("text_filter"))
            try:
                resolved_filter = normalize_tts_text_filter({**base_tf, **text_filter})
            except ValueError as exc:
                raise AppError(
                    "ERR_INVALID_TTS_FILTER",
                    str(exc),
                    status_code=400,
                ) from exc
        else:
            resolved_filter = normalize_tts_text_filter(cfg.get("text_filter"))

        original_text = text if isinstance(text, str) else ""
        processed_text = preprocess_tts_text(original_text, resolved_model_id, resolved_filter)
        return {
            "original_text": original_text,
            "processed_text": processed_text,
            "has_speakable_content": has_speakable_content(processed_text),
            "model_id": resolved_model_id,
        }

    # ------------------------------------------------------------------
    # Safe path resolution & LRU access tracking
    # ------------------------------------------------------------------

    def _validate_asset_id(self, asset_id: str) -> str:
        if not asset_id or not _SAFE_ASSET_ID_RE.fullmatch(asset_id):
            raise AppError(
                "ERR_INVALID_AUDIO_ID",
                "无效的音频资产 ID",
                status_code=400,
                detail={"asset_id": asset_id},
            )
        return asset_id

    def _resolve_asset_path(self, asset_id: str, fmt: str) -> Path:
        self._validate_asset_id(asset_id)
        normalized_fmt = normalize_audio_format(fmt)
        audio_root = self.settings.audio_dir.resolve()
        candidate = (audio_root / f"{asset_id}.{normalized_fmt}").resolve()
        if candidate.parent != audio_root:
            raise AppError("ERR_INVALID_AUDIO_ID", "音频路径越界被拒绝", status_code=400)
        return candidate

    def _touch_asset(self, asset_id: str, path: Path | None = None) -> None:
        now_ns = max(time.time_ns(), self._last_tick_ns + 1)
        self._last_tick_ns = now_ns
        self._last_access_ns[asset_id] = now_ns
        if path is not None and path.is_file():
            try:
                os.utime(path, ns=(now_ns, now_ns))
            except OSError:
                pass

    def _get_asset_access_ns(self, row: Any) -> int:
        asset_id = str(row["id"])
        in_mem = self._last_access_ns.get(asset_id)
        if in_mem is not None:
            return in_mem
        try:
            candidate = self._resolve_asset_path(asset_id, str(row["format"]))
            if candidate.is_file():
                return int(candidate.stat().st_mtime_ns)
        except (AppError, OSError):
            pass
        return _parse_iso_ns(row["created_at"])

    def _acquire_hash_lock(self, content_hash: str) -> asyncio.Lock:
        entry = self._in_flight_locks.get(content_hash)
        if entry is None:
            lock = asyncio.Lock()
            self._in_flight_locks[content_hash] = (lock, 1)
            return lock
        lock, refcount = entry
        self._in_flight_locks[content_hash] = (lock, refcount + 1)
        return lock

    def _release_hash_lock(self, content_hash: str) -> None:
        entry = self._in_flight_locks.get(content_hash)
        if entry is None:
            return
        lock, refcount = entry
        if refcount <= 1:
            self._in_flight_locks.pop(content_hash, None)
        else:
            self._in_flight_locks[content_hash] = (lock, refcount - 1)

    def _create_provider(self, cfg: dict[str, Any], provider_name: str) -> TTSProvider:
        if self._provider_factory is not None:
            provider_cfg = dict(cfg)
            provider_cfg["provider"] = provider_name
            provider_cfg["api_key"] = self._decrypt_api_key_optional(cfg.get("api_key_enc"))
            return self._provider_factory(provider_cfg)

        if provider_name != "fish_audio":
            raise AppError(
                "ERR_TTS_UNSUPPORTED_PROVIDER",
                f"不支持的 TTS 供应商：{provider_name}",
                status_code=400,
            )

        api_key = self._decrypt_api_key_optional(cfg.get("api_key_enc"))
        if not api_key:
            raise AppError(
                "ERR_TTS_NOT_CONFIGURED",
                "未配置 Fish Audio API Key，请先在设置页保存密钥",
                status_code=400,
            )
        return FishAudioTTSProvider(
            api_key=api_key,
            base_url=str(cfg["base_url"]),
            proxy_url=str(cfg.get("proxy_url") or ""),
        )

    # ------------------------------------------------------------------
    # Synthesis + cache lookup + atomic persist + LRU eviction
    # ------------------------------------------------------------------

    async def synthesize(
        self,
        *,
        message_id: int | None = None,
        character_id: str | None = None,
        text: str | None = None,
        voice_id: str | None = None,
        model_id: str | None = None,
        fmt: str | None = None,
        speed: float | None = None,
        volume: float | None = None,
        target_duration_sec: float | None = None,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Synthesize audio for a message or ad-hoc text with content-hash caching."""
        cfg = await self.get_raw_config()
        if not cfg["enabled"]:
            raise AppError(
                "ERR_TTS_DISABLED",
                "语音合成能力已停用，请在设置页开启 TTS 供给开关",
                status_code=400,
            )

        resolved_text = text
        resolved_char_id = character_id
        if message_id is not None:
            msg_row = await self.db.fetchone(
                """
                SELECT id, sender_type, sender_id, content, audio_asset_id, recalled_at
                FROM timeline_messages
                WHERE id = ?
                """,
                (message_id,),
            )
            if msg_row is None:
                raise AppError("ERR_MESSAGE_NOT_FOUND", f"消息不存在：{message_id}", status_code=404)
            if msg_row["recalled_at"] is not None:
                raise AppError("ERR_MESSAGE_RECALLED", "已撤回的消息无法合成语音", status_code=400)
            if resolved_text is None:
                resolved_text = str(msg_row["content"])
            if resolved_char_id is None and msg_row["sender_type"] == "character":
                resolved_char_id = str(msg_row["sender_id"])

        if resolved_text is None or not resolved_text.strip():
            raise AppError("ERR_TTS_EMPTY_TEXT", "合成文本不能为空", status_code=400)

        # Resolve per-character TTS settings when character_id is available.
        char_provider: str | None = None
        char_voice_id: str | None = None
        char_tts_cfg: dict[str, Any] = {}
        if resolved_char_id is not None:
            char_row = await self.db.fetchone(
                """
                SELECT id, tts_provider, tts_voice_id, tts_config_json
                FROM characters
                WHERE id = ?
                """,
                (resolved_char_id,),
            )
            if char_row is None:
                if character_id is not None:
                    raise AppError("ERR_CHARACTER_NOT_FOUND", f"角色不存在：{resolved_char_id}", status_code=404)
                logger.warning(
                    "Message %s references deleted character %s; falling back to default TTS settings",
                    message_id,
                    resolved_char_id,
                )
                resolved_char_id = None
            else:
                char_provider = char_row["tts_provider"]
                char_voice_id = char_row["tts_voice_id"]
                try:
                    parsed_char_cfg = json.loads(char_row["tts_config_json"] or "{}")
                    if isinstance(parsed_char_cfg, dict):
                        char_tts_cfg = parsed_char_cfg
                except json.JSONDecodeError:
                    logger.warning("Invalid tts_config_json for character %s; ignoring overrides", resolved_char_id)

        provider_name = _validate_provider_name(char_provider or cfg["provider"])
        resolved_voice_id = (
            voice_id.strip()
            if (voice_id is not None and voice_id.strip())
            else (char_voice_id.strip() if char_voice_id and char_voice_id.strip() else None)
        )
        if resolved_voice_id is None and not cfg["allow_default_voice_fallback"]:
            if resolved_char_id is not None:
                raise AppError(
                    "ERR_TTS_VOICE_NOT_BOUND",
                    "该角色尚未绑定音色 ID，且已关闭默认音色兜底，请在设置页绑定音色或开启默认音色兜底",
                    status_code=400,
                    detail={"character_id": resolved_char_id},
                )
            raise AppError(
                "ERR_TTS_VOICE_NOT_BOUND",
                "未指定音色 ID，且已关闭默认音色兜底，请指定音色 ID 或在设置页开启默认音色兜底",
                status_code=400,
            )
        used_default_voice = resolved_voice_id is None

        resolved_model_id = _validate_model_id(
            model_id or char_tts_cfg.get("model_id") or cfg["model_id"]
        )
        resolved_fmt = normalize_audio_format(
            fmt or char_tts_cfg.get("format") or cfg["format"]
        )
        base_speed = _validate_speed(
            speed if speed is not None else char_tts_cfg.get("speed", cfg["speed"])
        )
        resolved_volume = _validate_volume(
            volume if volume is not None else char_tts_cfg.get("volume", cfg["volume"])
        )

        resolved_max_chars: int | None = None
        if max_chars is not None:
            if isinstance(max_chars, bool):
                raise AppError("ERR_TTS_INVALID_CONFIG", "单条语音字数上限必须为正整数", status_code=400)
            if isinstance(max_chars, float) and (not math.isfinite(max_chars) or not max_chars.is_integer()):
                raise AppError("ERR_TTS_INVALID_CONFIG", "单条语音字数上限必须为正整数", status_code=400)
            try:
                resolved_max_chars = int(max_chars)
            except (TypeError, ValueError) as exc:
                raise AppError("ERR_TTS_INVALID_CONFIG", f"无效的单条语音字数上限：{max_chars}", status_code=400) from exc
            if resolved_max_chars <= 0:
                raise AppError("ERR_TTS_INVALID_CONFIG", "单条语音字数上限必须大于 0", status_code=400)

        resolved_target_sec: float | None = None
        if target_duration_sec is not None:
            if isinstance(target_duration_sec, bool):
                raise AppError("ERR_TTS_INVALID_CONFIG", "目标时长必须为正数", status_code=400)
            try:
                resolved_target_sec = float(target_duration_sec)
            except (TypeError, ValueError) as exc:
                raise AppError("ERR_TTS_INVALID_CONFIG", f"无效的目标时长：{target_duration_sec}", status_code=400) from exc
            if not math.isfinite(resolved_target_sec) or resolved_target_sec <= 0:
                raise AppError("ERR_TTS_INVALID_CONFIG", "目标时长必须为大于 0 的有限数值", status_code=400)

        speakable_text = preprocess_tts_text(
            resolved_text,
            resolved_model_id,
            cfg.get("text_filter"),
        )
        if resolved_max_chars is not None and speakable_text:
            clamped_text = clamp_voice_text(speakable_text, resolved_max_chars)
            if clamped_text != speakable_text:
                logger.info(
                    "Clamped TTS speakable text to max_chars=%d (orig_len=%d -> clamped_len=%d, message_id=%s, character_id=%s)",
                    resolved_max_chars,
                    len(speakable_text),
                    len(clamped_text),
                    message_id,
                    resolved_char_id,
                )
                speakable_text = clamped_text

        if not has_speakable_content(speakable_text):
            logger.info(
                "Skipping TTS synthesis: no speakable content left after text filtering "
                "(message_id=%s, character_id=%s, raw_len=%d)",
                message_id,
                resolved_char_id,
                len(resolved_text),
            )
            raise AppError(
                "ERR_TTS_NO_SPEAKABLE_TEXT",
                "过滤后没有可朗读的正文内容",
                status_code=400,
            )

        resolved_speed = base_speed
        if resolved_target_sec is not None and speed is None:
            resolved_speed = compute_target_speed_for_duration(
                speakable_text,
                resolved_target_sec,
                base_speed=base_speed,
            )
            if resolved_speed != base_speed:
                logger.info(
                    "Pre-adjusted TTS speed for target_duration_sec=%.2fs: base_speed=%.2f -> resolved_speed=%.2f (est=%.2fs)",
                    resolved_target_sec,
                    base_speed,
                    resolved_speed,
                    estimate_speech_duration_sec(speakable_text, speed=base_speed),
                )

        content_hash = compute_content_hash(
            provider=provider_name,
            model_id=resolved_model_id,
            voice_id=resolved_voice_id,
            speed=resolved_speed,
            volume=resolved_volume,
            fmt=resolved_fmt,
            adapted_text=speakable_text,
        )

        # Serialize concurrent synthesis of identical content_hash to prevent duplicate billing.
        hash_lock = self._acquire_hash_lock(content_hash)
        try:
            async with hash_lock:
                cached = await self._lookup_valid_cache_hit(content_hash, message_id=message_id)
                if cached is not None:
                    cached["adapted_text"] = speakable_text
                    return cached

                provider = self._create_provider(cfg, provider_name)
                try:
                    req = TTSRequest(
                        text=speakable_text,
                        voice_id=resolved_voice_id,
                        model_id=resolved_model_id,
                        format=resolved_fmt,
                        speed=resolved_speed,
                        volume=resolved_volume,
                    )
                    result = await provider.synthesize(req)
                finally:
                    await provider.aclose()

                if not result.audio_bytes:
                    raise AppError("ERR_TTS_EMPTY_AUDIO", "TTS 返回了空音频数据", status_code=502)

                final_fmt = normalize_audio_format(result.format)
                asset_id = f"aud_{py_secrets.token_urlsafe(12)}"
                self.settings.ensure_data_dirs()
                target_path = self._resolve_asset_path(asset_id, final_fmt)

                # Atomic write to disk first; on failure leave zero partial/0-byte files and no DB row.
                try:
                    atomic_write_bytes(target_path, result.audio_bytes, mode=0o600)
                except Exception as exc:
                    try:
                        target_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    logger.error("Atomic write failed for TTS asset %s: %r", asset_id, exc)
                    raise AppError(
                        "ERR_TTS_STORAGE_FAILED",
                        "音频文件落盘失败",
                        status_code=500,
                        detail={"reason": str(exc)},
                    ) from exc

                byte_size = len(result.audio_bytes)
                duration_ms = result.duration_ms
                if duration_ms is None:
                    duration_ms = await asyncio.to_thread(
                        probe_audio_duration_ms,
                        result.audio_bytes,
                        final_fmt,
                        target_path,
                    )
                now = utc_now_iso()
                rel_file_path = f"{asset_id}.{final_fmt}"

                try:
                    async with self.db.write_transaction() as conn:
                        await conn.execute(
                            """
                            INSERT INTO audio_assets (
                              id, content_hash, character_id, provider, model_id,
                              voice_id, format, file_path, byte_size, duration_ms, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                asset_id,
                                content_hash,
                                resolved_char_id,
                                provider_name,
                                resolved_model_id,
                                resolved_voice_id,
                                final_fmt,
                                rel_file_path,
                                byte_size,
                                duration_ms,
                                now,
                            ),
                        )
                        if message_id is not None:
                            await conn.execute(
                                "UPDATE timeline_messages SET audio_asset_id = ? WHERE id = ?",
                                (asset_id, message_id),
                            )
                except sqlite3.IntegrityError:
                    target_path.unlink(missing_ok=True)
                    winner = await self._lookup_valid_cache_hit(content_hash, message_id=message_id)
                    if winner is not None:
                        winner["adapted_text"] = speakable_text
                        return winner
                    raise
                except Exception:
                    target_path.unlink(missing_ok=True)
                    raise

                self._touch_asset(asset_id, target_path)
                await self.enforce_lru_limit(exclude_asset_id=asset_id)

                return {
                    "asset_id": asset_id,
                    "audio_url": f"/api/audio/{asset_id}",
                    "cached": False,
                    "format": final_fmt,
                    "byte_size": byte_size,
                    "duration_ms": duration_ms,
                    "provider": provider_name,
                    "model_id": resolved_model_id,
                    "voice_id": resolved_voice_id,
                    "used_default_voice": used_default_voice,
                    "content_hash": content_hash,
                    "adapted_text": result.adapted_text or speakable_text,
                }
        finally:
            self._release_hash_lock(content_hash)

    async def _lookup_valid_cache_hit(
        self,
        content_hash: str,
        *,
        message_id: int | None = None,
    ) -> dict[str, Any] | None:
        row = await self.db.fetchone(
            """
            SELECT id, content_hash, character_id, provider, model_id,
                   voice_id, format, file_path, byte_size, duration_ms, created_at
            FROM audio_assets
            WHERE content_hash = ?
            """,
            (content_hash,),
        )
        if row is None:
            return None

        asset_id = str(row["id"])
        fmt = normalize_audio_format(row["format"])
        try:
            candidate = self._resolve_asset_path(asset_id, fmt)
        except AppError:
            candidate = None

        if candidate is None or not candidate.is_file() or candidate.stat().st_size <= 0:
            logger.warning(
                "Stale audio_assets row %s (missing or empty disk file); purging and regenerating",
                asset_id,
            )
            await self.db.execute_write("DELETE FROM audio_assets WHERE id = ?", (asset_id,))
            if candidate is not None and candidate.exists():
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
            self._last_access_ns.pop(asset_id, None)
            return None

        duration_ms = row["duration_ms"]
        if duration_ms is None:
            probed_ms = await asyncio.to_thread(
                probe_audio_duration_ms,
                b"",
                fmt,
                candidate,
            )
            if probed_ms is not None:
                duration_ms = probed_ms
                try:
                    await self.db.execute_write(
                        "UPDATE audio_assets SET duration_ms = ? WHERE id = ?",
                        (duration_ms, asset_id),
                    )
                    logger.info(
                        "Lazily backfilled duration_ms=%d for cached audio asset %s",
                        duration_ms,
                        asset_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to persist backfilled duration_ms for audio asset %s: %r",
                        asset_id,
                        exc,
                    )

        if message_id is not None:
            await self.db.execute_write(
                "UPDATE timeline_messages SET audio_asset_id = ? WHERE id = ?",
                (asset_id, message_id),
            )

        self._touch_asset(asset_id, candidate)
        voice_val = row["voice_id"]
        used_default_voice = voice_val is None or not str(voice_val).strip()
        return {
            "asset_id": asset_id,
            "audio_url": f"/api/audio/{asset_id}",
            "cached": True,
            "format": fmt,
            "byte_size": int(row["byte_size"]),
            "duration_ms": duration_ms,
            "provider": str(row["provider"]),
            "model_id": str(row["model_id"]),
            "voice_id": voice_val,
            "used_default_voice": used_default_voice,
            "content_hash": str(row["content_hash"]),
        }

    # ------------------------------------------------------------------
    # LRU eviction & full cache clear
    # ------------------------------------------------------------------

    async def enforce_lru_limit(self, *, exclude_asset_id: str | None = None) -> dict[str, Any]:
        """Evict least-recently-used assets when total size exceeds ``audio_cache_max_bytes``.

        Deletion order is strictly:
        1) DELETE rows from ``audio_assets`` (triggers FK ``ON DELETE SET NULL`` on ``timeline_messages``),
        2) unlink disk files inside ``settings.audio_dir``.
        """
        max_bytes = await self.get_cache_max_bytes()
        rows = await self.db.fetchall(
            "SELECT id, format, file_path, byte_size, created_at FROM audio_assets"
        )
        total_bytes = sum(int(r["byte_size"]) for r in rows)
        if total_bytes <= max_bytes:
            return {
                "evicted_count": 0,
                "freed_bytes": 0,
                "remaining_bytes": total_bytes,
                "max_bytes": max_bytes,
            }

        ordered = sorted(
            rows,
            key=lambda r: (self._get_asset_access_ns(r), str(r["created_at"]), str(r["id"])),
        )

        victims: list[Any] = []
        freed_bytes = 0
        for row in ordered:
            if total_bytes - freed_bytes <= max_bytes:
                break
            if exclude_asset_id is not None and str(row["id"]) == exclude_asset_id:
                continue
            victims.append(row)
            freed_bytes += int(row["byte_size"])

        if not victims:
            logger.warning(
                "Audio cache total %d bytes exceeds limit %d bytes, but only active asset %s remains",
                total_bytes,
                max_bytes,
                exclude_asset_id,
            )
            return {
                "evicted_count": 0,
                "freed_bytes": 0,
                "remaining_bytes": total_bytes,
                "max_bytes": max_bytes,
            }

        # Step 1: Delete DB rows first so FK ON DELETE SET NULL clears timeline_messages.audio_asset_id.
        async with self.db.write_transaction() as conn:
            for row in victims:
                await conn.execute("DELETE FROM audio_assets WHERE id = ?", (str(row["id"]),))

        # Step 2: Unlink disk files strictly within settings.audio_dir.
        for row in victims:
            aid = str(row["id"])
            self._last_access_ns.pop(aid, None)
            try:
                path = self._resolve_asset_path(aid, str(row["format"]))
                if path.exists() and not path.is_symlink():
                    path.unlink(missing_ok=True)
            except (AppError, OSError) as exc:
                logger.warning("Failed to remove evicted audio file for %s: %r", aid, exc)

        remaining_bytes = max(0, total_bytes - freed_bytes)
        logger.info(
            "Evicted %d audio asset(s) via LRU (freed=%d bytes, remaining=%d/%d bytes)",
            len(victims),
            freed_bytes,
            remaining_bytes,
            max_bytes,
        )
        return {
            "evicted_count": len(victims),
            "freed_bytes": freed_bytes,
            "remaining_bytes": remaining_bytes,
            "max_bytes": max_bytes,
        }

    async def clear_all_cache(self) -> dict[str, Any]:
        """Delete all ``audio_assets`` DB rows (triggering FK SET NULL) and all cached audio files."""
        rows = await self.db.fetchall("SELECT id, format, file_path, byte_size FROM audio_assets")
        deleted_count = len(rows)
        freed_bytes = sum(int(r["byte_size"]) for r in rows)

        # Step 1: Delete DB rows first (ON DELETE SET NULL updates timeline_messages.audio_asset_id).
        async with self.db.write_transaction() as conn:
            await conn.execute("DELETE FROM audio_assets")

        # Step 2: Remove disk files from settings.audio_dir (known + any orphaned audio files).
        self._last_access_ns.clear()
        audio_root = self.settings.audio_dir.resolve()
        if audio_root.is_dir():
            for row in rows:
                try:
                    path = self._resolve_asset_path(str(row["id"]), str(row["format"]))
                    if path.exists() and not path.is_symlink():
                        path.unlink(missing_ok=True)
                except (AppError, OSError) as exc:
                    logger.warning("Failed to delete cached audio %s: %r", row["id"], exc)

            for child in audio_root.iterdir():
                if (
                    child.is_file()
                    and not child.is_symlink()
                    and child.parent.resolve() == audio_root
                    and child.suffix.lstrip(".").lower() in SUPPORTED_AUDIO_FORMATS
                ):
                    try:
                        child.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning("Failed to sweep orphan audio file %s: %r", child, exc)

        logger.info("Cleared all audio cache (deleted=%d, freed=%d bytes)", deleted_count, freed_bytes)
        return {
            "cleared": True,
            "deleted_count": deleted_count,
            "freed_bytes": freed_bytes,
        }

    # ------------------------------------------------------------------
    # Safe audio loading for GET /api/audio/{asset_id}
    # ------------------------------------------------------------------

    async def load_audio_asset(self, asset_id: str) -> tuple[bytes, str, str]:
        """Safely load audio bytes, media type, and quoted SHA-256 ETag."""
        self._validate_asset_id(asset_id)

        row = await self.db.fetchone(
            "SELECT id, format, file_path, byte_size FROM audio_assets WHERE id = ?",
            (asset_id,),
        )
        if row is None:
            raise AppError("ERR_AUDIO_NOT_FOUND", f"音频资产不存在：{asset_id}", status_code=404)

        fmt = normalize_audio_format(row["format"])
        candidate = self._resolve_asset_path(asset_id, fmt)
        if not candidate.is_file() or candidate.is_symlink():
            raise AppError("ERR_AUDIO_NOT_FOUND", f"音频文件不存在：{asset_id}", status_code=404)

        raw = candidate.read_bytes()
        if not raw:
            raise AppError("ERR_AUDIO_NOT_FOUND", f"音频文件为空：{asset_id}", status_code=404)

        self._touch_asset(asset_id, candidate)
        etag = f'"{hashlib.sha256(raw).hexdigest()}"'
        return raw, media_type_for_format(fmt), etag
