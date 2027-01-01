from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

APP_VERSION = "1.6.2"
DEFAULT_WALK_SECONDS_PER_HOP: float = 5.0
DEFAULT_DRESS_TIDY_SECONDS: float = 10.0
DEFAULT_DRESS_CHANGE_SECONDS: float = 18.0
MAX_DRESS_SECONDS: float = 600.0


def _parse_nonneg_float_env(
    env_name: str,
    default: float,
    *,
    max_value: float | None = None,
) -> float:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        logger.warning(
            "Invalid %s=%r; falling back to %.1f",
            env_name,
            raw,
            default,
        )
        return default
    if not math.isfinite(value) or value < 0.0:
        logger.warning(
            "Invalid %s=%r (must be finite and >= 0.0); falling back to %.1f",
            env_name,
            raw,
            default,
        )
        return default
    if max_value is not None and value > max_value:
        logger.warning(
            "Invalid %s=%r (must be <= %.1f); falling back to %.1f",
            env_name,
            raw,
            max_value,
            default,
        )
        return default
    return value


def _parse_walk_seconds_per_hop(default: float = DEFAULT_WALK_SECONDS_PER_HOP) -> float:
    return _parse_nonneg_float_env("RP_TOWN_WALK_SECONDS_PER_HOP", default)


def _parse_dress_tidy_seconds(default: float = DEFAULT_DRESS_TIDY_SECONDS) -> float:
    return _parse_nonneg_float_env(
        "RP_TOWN_DRESS_TIDY_SECONDS",
        default,
        max_value=MAX_DRESS_SECONDS,
    )


def _parse_dress_change_seconds(default: float = DEFAULT_DRESS_CHANGE_SECONDS) -> float:
    return _parse_nonneg_float_env(
        "RP_TOWN_DRESS_CHANGE_SECONDS",
        default,
        max_value=MAX_DRESS_SECONDS,
    )


class AppError(Exception):
    """Structured domain/API error mapped cleanly to HTTP responses."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        detail: Any = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = detail

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "detail": self.detail,
            }
        }


@dataclass(slots=True)
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(
            (os.environ.get("RP_TOWN_DATA_DIR") or "").strip()
            or str(Path(__file__).resolve().parents[2] / "data")
        )
    )
    host: str = field(default_factory=lambda: os.environ.get("RP_TOWN_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("RP_TOWN_PORT", "8410")))
    system_timezone: str = field(default_factory=lambda: os.environ.get("RP_TOWN_TIMEZONE", "Asia/Shanghai"))
    admin_password: str = field(default_factory=lambda: os.environ.get("RP_TOWN_PASSWORD", ""))
    session_cookie_name: str = "rp_town_session"
    session_ttl_days: int = 30
    cookie_secure: bool = field(
        default_factory=lambda: os.environ.get("RP_TOWN_COOKIE_SECURE", "0").lower() in ("1", "true", "yes")
    )
    login_rate_limit_max_attempts: int = field(
        default_factory=lambda: int(os.environ.get("RP_TOWN_LOGIN_MAX_ATTEMPTS", "5"))
    )
    login_rate_limit_window_seconds: int = field(
        default_factory=lambda: int(os.environ.get("RP_TOWN_LOGIN_WINDOW_S", "300"))
    )
    trace_max_rows: int = field(default_factory=lambda: int(os.environ.get("RP_TOWN_TRACE_MAX_ROWS", "300")))
    trace_max_bytes: int = field(
        default_factory=lambda: int(os.environ.get("RP_TOWN_TRACE_MAX_BYTES", str(50 * 1024 * 1024)))
    )
    upload_max_bytes: int = field(
        default_factory=lambda: int(os.environ.get("RP_TOWN_UPLOAD_MAX_BYTES", str(10 * 1024 * 1024)))
    )
    walk_seconds_per_hop: float = field(default_factory=_parse_walk_seconds_per_hop)
    dress_tidy_seconds: float = field(default_factory=_parse_dress_tidy_seconds)
    dress_change_seconds: float = field(default_factory=_parse_dress_change_seconds)
    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.environ.get(
                "RP_TOWN_CORS_ORIGINS",
                "http://127.0.0.1:15173,http://localhost:15173,https://localhost,capacitor://localhost,http://localhost",
            ).split(",")
            if o.strip()
        ]
    )
    frontend_dist_dir: Path = field(
        default_factory=lambda: Path(
            (os.getenv("RP_TOWN_FRONTEND_DIST") or "").strip()
            or str(Path(__file__).resolve().parents[2] / "frontend" / "dist")
        )
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rp_town.db"

    @property
    def secret_path(self) -> Path:
        return self.data_dir / "app.secret"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def map_assets_dir(self) -> Path:
        return self.data_dir / "map-assets"

    @property
    def wardrobe_assets_dir(self) -> Path:
        return self.data_dir / "wardrobe-assets"

    @property
    def generated_images_dir(self) -> Path:
        return self.data_dir / "generated-images"

    @property
    def character_assets_dir(self) -> Path:
        return self.data_dir / "character-assets"

    @property
    def user_assets_dir(self) -> Path:
        return self.data_dir / "user-assets"

    @property
    def releases_dir(self) -> Path:
        return self.data_dir / "releases"

    @property
    def tv_cache_dir(self) -> Path:
        return self.data_dir / "tv-cache"

    def ensure_data_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.data_dir, 0o700)
        except OSError:
            pass
        for sub in (self.audio_dir, self.uploads_dir, self.map_assets_dir):
            sub.mkdir(parents=True, exist_ok=True)
        for private_dir in (
            self.wardrobe_assets_dir,
            self.generated_images_dir,
            self.character_assets_dir,
            self.user_assets_dir,
            self.releases_dir,
            self.tv_cache_dir,
        ):
            private_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                os.chmod(private_dir, 0o700)
            except OSError:
                pass
