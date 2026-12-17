from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel

from app.auth.deps import get_client_ip, get_container, require_auth
from app.auth.service import AuthService, AuthSessionInfo
from app.config import APP_VERSION, AppError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["auth"])


class LoginRequest(BaseModel):
    password: str
    device_name: str = "web"
    device_type: str = "web"
    issue_token: bool = False


class ChangePasswordRequest(BaseModel):
    old_password: str
    new_password: str
    revoke_other_sessions: bool = True


async def _disconnect_ws_sessions(
    container: Any,
    *,
    session_ids: set[str] | None = None,
    keep_session_id: str | None = None,
    close_code: int = 4401,
    reason: str = "session_revoked",
) -> int:
    ws_hub = getattr(container, "ws_hub", None)
    disconnect_fn = getattr(ws_hub, "disconnect_sessions", None)
    if not callable(disconnect_fn):
        return 0
    return int(
        await disconnect_fn(
            session_ids=session_ids,
            keep_session_id=keep_session_id,
            close_code=close_code,
            reason=reason,
        )
    )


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
    await _disconnect_ws_sessions(
        container,
        session_ids={session.session_id},
        reason="session_revoked",
    )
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
    request: Request,
    session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return current authenticated session info and default-password warning flag."""
    container = get_container(request)
    auth_service: AuthService | None = container.auth_service
    is_default_pw = await auth_service.is_default_password() if auth_service is not None else False
    return {
        "authenticated": True,
        "session_id": session.session_id,
        "device_name": session.device_name,
        "device_type": session.device_type,
        "expires_at": session.expires_at,
        "is_default_password": is_default_pw,
    }


@router.post("/auth/change-password")
async def change_password(
    body: ChangePasswordRequest,
    request: Request,
    session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Verify current owner password, update to a strong new password, and optionally kick other sessions."""
    container = get_container(request)
    auth_service: AuthService | None = container.auth_service
    if auth_service is None:
        raise AppError("ERR_INTERNAL", "认证服务未初始化", status_code=500)

    result = await auth_service.change_password(
        body.old_password,
        body.new_password,
        revoke_other_sessions=body.revoke_other_sessions,
        current_session_id=session.session_id,
    )
    if body.revoke_other_sessions:
        await _disconnect_ws_sessions(
            container,
            keep_session_id=session.session_id,
            reason="session_revoked",
        )
    return result


@router.get("/auth/sessions")
async def list_auth_sessions(
    request: Request,
    session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """List active non-expired device sessions without exposing tokens or hashes."""
    container = get_container(request)
    auth_service: AuthService | None = container.auth_service
    if auth_service is None:
        raise AppError("ERR_INTERNAL", "认证服务未初始化", status_code=500)

    sessions = await auth_service.list_sessions(current_session_id=session.session_id)
    return {
        "sessions": sessions,
        "total": len(sessions),
    }


@router.delete("/auth/sessions/{session_id}")
async def revoke_auth_session(
    session_id: str,
    request: Request,
    session: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Revoke another active device session by opaque session ID."""
    container = get_container(request)
    auth_service: AuthService | None = container.auth_service
    if auth_service is None:
        raise AppError("ERR_INTERNAL", "认证服务未初始化", status_code=500)

    revoked = await auth_service.revoke_session(
        session_id,
        current_session_id=session.session_id,
    )
    if not revoked:
        raise AppError(
            "ERR_SESSION_NOT_FOUND",
            "目标设备会话不存在或已过期",
            status_code=404,
            detail={"session_id": session_id},
        )
    await _disconnect_ws_sessions(
        container,
        session_ids={session_id.strip()},
        reason="session_revoked",
    )
    return {
        "ok": True,
        "revoked": True,
        "session_id": session_id,
    }
