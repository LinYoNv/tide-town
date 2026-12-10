from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel

from app.auth.deps import get_client_ip, get_container, require_auth
from app.auth.service import AuthService, AuthSessionInfo
from app.config import AppError

logger = logging.getLogger(__name__)

APP_VERSION = "0.1.0"

router = APIRouter(prefix="/api", tags=["auth"])


class LoginRequest(BaseModel):
    password: str
    device_name: str = "web"
    device_type: str = "web"
    issue_token: bool = False


@router.get("/health")
async def health_check(request: Request) -> dict[str, str]:
    """Public liveness/readiness probe without sensitive data."""
    container = get_container(request)
    try:
        row = await container.db.fetchone("SELECT 1 AS ok")
        if row is None or int(row["ok"]) != 1:
            raise RuntimeError("Unexpected health query result")
    except Exception as exc:
        logger.exception("Health check database probe failed")
        raise AppError(
            "ERR_DB_UNAVAILABLE",
            "数据库健康检查失败",
            status_code=503,
            detail={"reason": str(exc)},
        ) from exc

    return {
        "status": "ok",
        "version": APP_VERSION,
        "db": "ok",
        "scheduler": "idle",
    }


@router.post("/auth/login")
async def login(
    body: LoginRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    """Verify owner password, set 30-day HttpOnly Cookie, and optionally return a base64url token."""
    container = get_container(request)
    auth_service: AuthService | None = container.auth_service
    if auth_service is None:
        raise AppError("ERR_INTERNAL", "认证服务未初始化", status_code=500)

    client_ip = get_client_ip(request)
    raw_token, session = await auth_service.login(
        client_ip=client_ip,
        password=body.password,
        device_name=body.device_name,
        device_type=body.device_type,
    )

    response.set_cookie(
        key=container.settings.session_cookie_name,
        value=raw_token,
        max_age=container.settings.session_ttl_days * 86400,
        httponly=True,
        samesite="lax",
        path="/",
        secure=container.settings.cookie_secure,
    )

    return {
        "authenticated": True,
        "device_name": session.device_name,
        "device_type": session.device_type,
        "expires_at": session.expires_at,
        "token": raw_token if body.issue_token else None,
    }


@router.post("/auth/logout")
async def logout(
    request: Request,
    response: Response,
    session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, bool]:
    """Revoke the current session and clear the session Cookie."""
    container = get_container(request)
    auth_service: AuthService | None = container.auth_service
    if auth_service is None:
        raise AppError("ERR_INTERNAL", "认证服务未初始化", status_code=500)

    await auth_service.logout(session.token_hash)
    response.delete_cookie(
        key=container.settings.session_cookie_name,
        path="/",
        httponly=True,
        samesite="lax",
        secure=container.settings.cookie_secure,
    )
    return {"ok": True}


@router.get("/auth/me")
async def auth_me(
    session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return current authenticated session info."""
    return {
        "authenticated": True,
        "device_name": session.device_name,
        "device_type": session.device_type,
        "expires_at": session.expires_at,
    }
