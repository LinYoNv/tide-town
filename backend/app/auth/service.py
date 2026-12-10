from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
import time
from typing import Callable

from app.config import AppError, Settings
from app.db.crypto import generate_base64url_token, hash_password, hash_token, verify_password
from app.db.database import Database

logger = logging.getLogger(__name__)

ADMIN_PASSWORD_CONFIG_KEY = "admin_password_hash"
DEFAULT_DEV_PASSWORD = "rp-town-dev"
VALID_DEVICE_TYPES = frozenset({"web", "android_apk"})
DEFAULT_LAST_SEEN_FLUSH_INTERVAL_SECONDS = 300.0
_LAST_SEEN_CACHE_MAX_ENTRIES = 4096


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_utc(value: str) -> datetime:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(slots=True)
class AuthSessionInfo:
    """Verified session metadata attached to authenticated requests."""

    token_hash: str
    device_name: str
    device_type: str
    expires_at: str


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window rate limiter for login attempts.

    Once an IP reaches ``max_attempts`` failed attempts within ``window_seconds``,
    ALL subsequent attempts (even with the correct password) are blocked until
    the oldest attempt falls outside the sliding window.
    """

    def __init__(
        self,
        max_attempts: int,
        window_seconds: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if window_seconds < 1:
            raise ValueError("window_seconds must be >= 1")
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._clock = clock
        self._attempts: dict[str, deque[float]] = {}

    def _prune(self, client_ip: str, now: float) -> deque[float] | None:
        bucket = self._attempts.get(client_ip)
        if not bucket:
            return None
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if not bucket:
            self._attempts.pop(client_ip, None)
            return None
        return bucket

    def check(self, client_ip: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)`` for ``client_ip``."""
        now = self._clock()
        bucket = self._prune(client_ip, now)
        if bucket is None or len(bucket) < self.max_attempts:
            return True, 0
        elapsed = now - bucket[0]
        remaining = max(1, math.ceil(self.window_seconds - elapsed))
        return False, remaining

    def record_failure(self, client_ip: str) -> int:
        """Record a failed attempt for ``client_ip`` and return active failure count."""
        now = self._clock()
        bucket = self._prune(client_ip, now)
        if bucket is None:
            bucket = deque()
            self._attempts[client_ip] = bucket
        bucket.append(now)
        return len(bucket)

    def reset(self, client_ip: str) -> None:
        """Clear recorded failures for ``client_ip`` after an allowed successful login."""
        self._attempts.pop(client_ip, None)


class AuthService:
    """Single-owner password authentication, sliding-window rate limit, and session storage."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        clock: Callable[[], float] = time.monotonic,
        utc_now: Callable[[], datetime] | None = None,
        last_seen_flush_interval_seconds: float = DEFAULT_LAST_SEEN_FLUSH_INTERVAL_SECONDS,
    ) -> None:
        self.db = db
        self.settings = settings
        self._clock = clock
        self._utc_now = utc_now or (lambda: datetime.now(timezone.utc))
        self._init_lock = asyncio.Lock()
        self._last_seen_flush_interval = max(0.0, float(last_seen_flush_interval_seconds))
        self._last_seen_flushed: OrderedDict[str, float] = OrderedDict()
        self.rate_limiter = SlidingWindowRateLimiter(
            max_attempts=settings.login_rate_limit_max_attempts,
            window_seconds=settings.login_rate_limit_window_seconds,
            clock=clock,
        )

    def _mark_last_seen_flushed(self, token_hash: str, now_mono: float) -> None:
        self._last_seen_flushed[token_hash] = now_mono
        self._last_seen_flushed.move_to_end(token_hash)
        while len(self._last_seen_flushed) > _LAST_SEEN_CACHE_MAX_ENTRIES:
            self._last_seen_flushed.popitem(last=False)

    def _forget_last_seen_flushed(self, token_hash: str) -> None:
        self._last_seen_flushed.pop(token_hash, None)

    async def ensure_password_initialized(self) -> str:
        """Ensure ``system_config.admin_password_hash`` exists and return the scrypt hash."""
        existing = await self.db.get_config(ADMIN_PASSWORD_CONFIG_KEY)
        if isinstance(existing, str) and existing:
            return existing

        async with self._init_lock:
            existing = await self.db.get_config(ADMIN_PASSWORD_CONFIG_KEY)
            if isinstance(existing, str) and existing:
                return existing

            if self.settings.admin_password:
                initial_password = self.settings.admin_password
            else:
                initial_password = DEFAULT_DEV_PASSWORD
                logger.warning(
                    "RP_TOWN_PASSWORD not set; initializing admin_password_hash with development fallback password"
                )

            pw_hash = hash_password(initial_password)
            await self.db.set_config(ADMIN_PASSWORD_CONFIG_KEY, pw_hash)
            return pw_hash

    async def login(
        self,
        client_ip: str,
        password: str,
        device_name: str = "web",
        device_type: str = "web",
    ) -> tuple[str, AuthSessionInfo]:
        """Authenticate and issue a base64url session token, strictly enforcing rate limits first."""
        if device_type not in VALID_DEVICE_TYPES:
            raise AppError(
                "ERR_INVALID_DEVICE_TYPE",
                f"不支持的设备类型: {device_type}",
                status_code=400,
                detail={"allowed": sorted(VALID_DEVICE_TYPES)},
            )

        ip_key = (client_ip or "unknown").strip() or "unknown"
        allowed, retry_after = self.rate_limiter.check(ip_key)
        if not allowed:
            logger.warning(
                "Blocked login attempt due to rate limit: ip=%s retry_after=%ss",
                ip_key,
                retry_after,
            )
            raise AppError(
                "ERR_RATE_LIMITED",
                f"登录尝试过于频繁，请在 {retry_after} 秒后重试",
                status_code=429,
                detail={"retry_after_seconds": retry_after},
            )

        stored_hash = await self.ensure_password_initialized()
        if not isinstance(password, str) or not password or not verify_password(password, stored_hash):
            attempts = self.rate_limiter.record_failure(ip_key)
            logger.warning("Failed login attempt: ip=%s attempts=%d", ip_key, attempts)
            raise AppError("ERR_INVALID_CREDENTIALS", "密码错误", status_code=401)

        self.rate_limiter.reset(ip_key)

        normalized_device_name = (device_name or "web").strip()[:64] or "web"
        raw_token = generate_base64url_token(32)
        token_hash = hash_token(raw_token)

        now_dt = self._utc_now()
        now_iso = _format_utc(now_dt)
        expires_iso = _format_utc(now_dt + timedelta(days=self.settings.session_ttl_days))

        await self.db.execute_write(
            """
            INSERT INTO auth_sessions (token_hash, device_name, device_type, created_at, expires_at, last_seen_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (token_hash, normalized_device_name, device_type, now_iso, expires_iso, now_iso),
        )
        self._mark_last_seen_flushed(token_hash, self._clock())

        session_info = AuthSessionInfo(
            token_hash=token_hash,
            device_name=normalized_device_name,
            device_type=device_type,
            expires_at=expires_iso,
        )
        return raw_token, session_info

    async def verify_token(self, raw_token: str | None) -> AuthSessionInfo | None:
        """Validate a raw session token, refresh ``last_seen_at``, and return session metadata."""
        if not raw_token or not isinstance(raw_token, str):
            return None

        token_hash = hash_token(raw_token)
        row = await self.db.fetchone(
            """
            SELECT token_hash, device_name, device_type, expires_at
            FROM auth_sessions
            WHERE token_hash = ?
            """,
            (token_hash,),
        )
        if row is None:
            return None

        now_dt = self._utc_now()
        expires_at_str = str(row["expires_at"])
        try:
            expires_dt = _parse_utc(expires_at_str)
        except ValueError:
            logger.warning("Invalid expires_at format in auth_sessions; rejecting session")
            return None

        if expires_dt <= now_dt:
            logger.info("Session expired; deleting token_hash prefix=%s", token_hash[:8])
            self._forget_last_seen_flushed(token_hash)
            await self.db.execute_write(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (token_hash,),
            )
            return None

        now_mono = self._clock()
        prev_flushed = self._last_seen_flushed.get(token_hash)
        should_flush = (
            prev_flushed is None
            or (now_mono - prev_flushed) >= self._last_seen_flush_interval
        )
        effective_expires_at = expires_at_str
        if should_flush:
            new_last_seen = _format_utc(now_dt)
            new_expires_at = _format_utc(now_dt + timedelta(days=self.settings.session_ttl_days))
            self._mark_last_seen_flushed(token_hash, now_mono)
            try:
                await self.db.execute_write(
                    "UPDATE auth_sessions SET last_seen_at = ?, expires_at = ? WHERE token_hash = ?",
                    (new_last_seen, new_expires_at, token_hash),
                )
            except Exception:
                if prev_flushed is None:
                    self._forget_last_seen_flushed(token_hash)
                else:
                    self._mark_last_seen_flushed(token_hash, prev_flushed)
                raise
            effective_expires_at = new_expires_at
        else:
            self._last_seen_flushed.move_to_end(token_hash)

        return AuthSessionInfo(
            token_hash=str(row["token_hash"]),
            device_name=str(row["device_name"]),
            device_type=str(row["device_type"]),
            expires_at=effective_expires_at,
        )

    async def logout(self, token_hash: str) -> None:
        """Invalidate a session immediately by deleting its hashed token."""
        self._forget_last_seen_flushed(token_hash)
        await self.db.execute_write(
            "DELETE FROM auth_sessions WHERE token_hash = ?",
            (token_hash,),
        )
