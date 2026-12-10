from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import Request
else:
    try:
        from fastapi import Request
    except ImportError:  # pragma: no cover - allows standalone unit tests without FastAPI
        Request = Any

from app.auth.service import AuthService, AuthSessionInfo
from app.config import AppError
from app.runtime import AppContainer

logger = logging.getLogger(__name__)

_TRUSTED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_QUERY_TOKEN_ALLOWED_METHODS = frozenset({"GET", "HEAD"})
_READONLY_MEDIA_ASSET_PATH_RE = re.compile(
    r"^/api/(?:map/assets|characters/assets|image-gen/assets|wardrobe/assets|chat/uploads|audio|system/user-persona/assets)/[^/\r\n]+\Z"
)
_READONLY_EXACT_ASSET_PATHS = frozenset({"/api/app/android/download"})


def is_readonly_media_asset_request(request: Request) -> bool:
    """Return True only for single-resource read-only binary media/APK download requests (GET/HEAD)."""
    method = getattr(request, "method", "")
    if not isinstance(method, str) or method not in _QUERY_TOKEN_ALLOWED_METHODS:
        return False
    url = getattr(request, "url", None)
    path = getattr(url, "path", "") if url is not None else ""
    if not isinstance(path, str):
        return False
    return path in _READONLY_EXACT_ASSET_PATHS or bool(_READONLY_MEDIA_ASSET_PATH_RE.fullmatch(path))


def get_container(request: Request) -> AppContainer:
    """Retrieve the shared ``AppContainer`` from ``request.app.state``."""
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise AppError("ERR_INTERNAL", "应用运行容器未初始化", status_code=500)
    return container


def get_client_ip(request: Request) -> str:
    """Extract client IP, trusting proxy headers only when peer is local loopback."""
    peer_host = request.client.host if request.client and request.client.host else ""
    if peer_host in _TRUSTED_LOOPBACK_HOSTS:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            first_ip = xff.split(",", 1)[0].strip()
            if first_ip:
                return first_ip
        real_ip = request.headers.get("x-real-ip")
        if real_ip and real_ip.strip():
            return real_ip.strip()
    return peer_host or "unknown"


def extract_session_token(request: Request) -> str | None:
    """Extract raw session token: ``Authorization: Bearer`` > HttpOnly Cookie > read-only media ``?token=``."""
    auth_header = request.headers.get("authorization")
    if auth_header:
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
            if token:
                return token

    app = getattr(request, "app", None)
    state = getattr(app, "state", None)
    container = getattr(state, "container", None)
    cookie_name = container.settings.session_cookie_name if container is not None else "rp_town_session"
    cookie_token = request.cookies.get(cookie_name)
    if cookie_token:
        return cookie_token

    query_params = getattr(request, "query_params", None)
    query_token = query_params.get("token") if query_params is not None else None
    if isinstance(query_token, str):
        token = query_token.strip()
        if token:
            if is_readonly_media_asset_request(request):
                return token
            logger.debug(
                "Ignored query session token on disallowed request: %s %s",
                getattr(request, "method", "?"),
                getattr(getattr(request, "url", None), "path", "?"),
            )
    return None


async def require_auth(request: Request) -> AuthSessionInfo:
    """FastAPI dependency enforcing valid session authentication on protected routes."""
    container = get_container(request)
    auth_service: AuthService | None = container.auth_service
    if auth_service is None:
        raise AppError("ERR_INTERNAL", "认证服务未初始化", status_code=500)

    raw_token = extract_session_token(request)
    if not raw_token:
        raise AppError("ERR_UNAUTHORIZED", "未登录或会话已过期", status_code=401)

    session = await auth_service.verify_token(raw_token)
    if session is None:
        raise AppError("ERR_UNAUTHORIZED", "未登录或会话已过期", status_code=401)

    return session
