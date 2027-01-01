from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sqlite3
from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import app_release as app_release_api
from app.api import auth as auth_api
from app.api import backstage as backstage_api
from app.api import characters as characters_api
from app.api import chat as chat_api
from app.api import image_gen as image_gen_api
from app.api import map as map_api
from app.api import memory as memory_api
from app.api import proactive as proactive_api
from app.api import prompt as prompt_api
from app.api import providers as providers_api
from app.api import qq_bridge as qq_bridge_api
from app.api import schedule as schedule_api
from app.api import system as system_api
from app.api import tts as tts_api
from app.api.tv import router as tv_router
from app.api import wardrobe as wardrobe_api
from app.api import weather as weather_api
from app.api import worldbook as worldbook_api
from app.api import worlds as worlds_api
from app.auth.service import AuthService
from app.chat.air_coordinator import AirCoordinator
from app.chat.timeline_service import TimelineService
from app.chat.turn_orchestrator import TurnOrchestrator
from app.chat.window_summary import WindowBridgeSummaryService
from app.config import APP_VERSION, AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database
from app.db.migrations import run_migrations
from app.image_gen.service import ImageGenService
from app.llm.client import LLMClient
from app.llm.decision_client import DecisionClient
from app.llm.wire_inspector import WireInspector
from app.memory.retriever import (
    EmbeddingClient,
    MemoryRetriever,
    build_embedding_http_client,
)
from app.memory.summarizer import MemorySummarizer
from app.proactive.dispatcher import PushDispatcher
from app.proactive.engine import ProactiveEngine
from app.proactive.persona_judge import PersonaJudge
from app.prompt.composer import PromptComposer
from app.qq_bridge.service import QqBridgeService
from app.realtime.ws_hub import WSHub
from app.runtime import AppContainer
from app.tts.cache import TTSCacheService
from app.tv.discover import TvDiscoverService
from app.tv.service import TvService
from app.world import weather_service
from app.world.background_life import BackgroundLifeScheduler
from app.world.calendar_context import CalendarContextService
from app.world.directed_scene_service import DirectedSceneService
from app.world.encounter_service import RoomEncounterService
from app.world.map_service import MapService, get_active_world_id
from app.world.rest_gate import RestGate
from app.world.schedule_service import ScheduleService
from app.world.state_service import StateService
from app.world.transit_service import CharacterTransitService
from app.world.wardrobe_service import WardrobeService
from app.world.world_service import WorldService
from app.worldbook.engine import WorldbookEngine

try:
    from app.world.backstage_service import BackstageService as _BackstageService
except ImportError:  # pragma: no cover - optional parallel module during staged rollout
    _BackstageService = None

logger = logging.getLogger(__name__)

SHARED_HTTP_MAX_CONNECTIONS = 64
SHARED_HTTP_MAX_KEEPALIVE_CONNECTIONS = 24
SHARED_HTTP_KEEPALIVE_EXPIRY_S = 30.0
DEFAULT_OPS_MAINTENANCE_CHECK_INTERVAL_S = 3600
DEFAULT_OPS_NIGHTLY_HOUR = 4
DEFAULT_MINUTE_SYNC_INTERVAL_S = 60
_VALID_CHECKPOINT_MODES = frozenset({"PASSIVE", "TRUNCATE"})


def _has_real_handler(target_logger: logging.Logger) -> bool:
    """Return True if ``target_logger`` already has at least one non-NullHandler handler."""
    return any(not isinstance(h, logging.NullHandler) for h in target_logger.handlers)


def _configure_app_logging(*, attach_handler: bool = True) -> logging.Logger:
    """Ensure ``app`` namespace emits INFO logs without breaking pytest ``caplog`` or duplicating lines.

    - Sets ``logging.getLogger("app")`` to ``INFO`` when unset or stricter than ``INFO``.
    - Keeps ``propagate = True`` so pytest ``caplog`` (attached to root logger) captures all ``app.*`` records.
    - When ``attach_handler=True``, mounts a single clean ``StreamHandler`` on ``app`` only if neither
      ``app`` nor the root logger already has a non-NullHandler handler (e.g., standard ``uvicorn`` leaves
      root unconfigured so ``journalctl`` sees ``app.*`` INFO logs, while pytest / custom ``basicConfig``
      already own root handlers and emit each line once).
    """
    app_logger = logging.getLogger("app")
    if app_logger.level == logging.NOTSET or app_logger.level > logging.INFO:
        app_logger.setLevel(logging.INFO)
    if attach_handler:
        root_logger = logging.getLogger()
        if not _has_real_handler(app_logger) and not _has_real_handler(root_logger):
            handler = logging.StreamHandler()
            handler.setLevel(logging.NOTSET)
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s %(levelname)s [%(name)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            setattr(handler, "_rp_town_app_handler", True)
            app_logger.addHandler(handler)
    return app_logger


_configure_app_logging(attach_handler=False)


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_referenced_upload_keys(attachments_raw: Any) -> tuple[set[str], set[str]]:
    """Extract referenced upload IDs and filenames from one message's attachments_json.

    Raises ValueError on malformed JSON so orphan GC fails closed rather than deleting live files.
    """
    if attachments_raw is None:
        return set(), set()
    if isinstance(attachments_raw, str):
        text = attachments_raw.strip()
        if not text:
            return set(), set()
        parsed = json.loads(text)
    elif isinstance(attachments_raw, list):
        parsed = attachments_raw
    else:
        raise ValueError(f"Unexpected attachments_json type: {type(attachments_raw).__name__}")

    if not isinstance(parsed, list):
        raise ValueError("attachments_json root must be a JSON array")

    ref_ids: set[str] = set()
    ref_names: set[str] = set()
    for item in parsed:
        if not isinstance(item, dict):
            continue
        for id_key in ("id", "upload_id", "asset_id"):
            val = item.get(id_key)
            if isinstance(val, str) and val.strip():
                ref_ids.add(val.strip())
        for path_key in ("path", "filename"):
            val = item.get(path_key)
            if isinstance(val, str) and val.strip():
                p = Path(val.strip())
                if p.name:
                    ref_names.add(p.name)
                if p.stem:
                    ref_ids.add(p.stem)
        url_val = item.get("url")
        if isinstance(url_val, str) and url_val.strip():
            url_path = urlsplit(url_val.strip()).path.rstrip("/")
            if "/uploads/" in url_path:
                seg = url_path.rsplit("/", 1)[-1].strip()
                if seg:
                    ref_ids.add(seg)
                    ref_names.add(seg)
                    seg_stem = Path(seg).stem
                    if seg_stem:
                        ref_ids.add(seg_stem)
    return ref_ids, ref_names


async def run_ops_maintenance(
    db: Database,
    settings: Settings,
    *,
    now_utc: datetime | None = None,
    proactive_drop_retention_days: int = 30,
    orphan_upload_min_age_hours: float = 24.0,
    checkpoint_mode: Literal["PASSIVE", "TRUNCATE"] = "PASSIVE",
) -> dict[str, Any]:
    """Low-frequency safe maintenance: expired sessions, old dropped proactive rows, orphan uploads, WAL checkpoint."""
    mode = str(checkpoint_mode or "PASSIVE").upper()
    if mode not in _VALID_CHECKPOINT_MODES:
        raise ValueError(f"Unsupported WAL checkpoint mode: {checkpoint_mode!r}")

    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)

    # 1. Prune expired auth_sessions
    session_rows = await db.fetchall("SELECT token_hash, expires_at FROM auth_sessions")
    expired_hashes: list[str] = []
    for row in session_rows:
        exp_dt = _parse_iso_utc(row["expires_at"])
        if exp_dt is None:
            logger.warning(
                "Ops maintenance skipped auth_sessions row with unparseable expires_at (hash_prefix=%s)",
                str(row["token_hash"])[:8],
            )
            continue
        if exp_dt <= now_dt:
            expired_hashes.append(str(row["token_hash"]))

    expired_sessions_deleted = 0
    if expired_hashes:
        async with db.write_transaction() as conn:
            for idx in range(0, len(expired_hashes), 500):
                batch = expired_hashes[idx : idx + 500]
                placeholders = ",".join("?" for _ in batch)
                cur = await conn.execute(
                    f"DELETE FROM auth_sessions WHERE token_hash IN ({placeholders})",
                    tuple(batch),
                )
                expired_sessions_deleted += max(0, int(cur.rowcount or 0))

    # 2. Prune proactive_records (status='judged_drop') older than retention days
    drop_cutoff = now_dt - timedelta(days=max(1, int(proactive_drop_retention_days)))
    drop_rows = await db.fetchall(
        "SELECT id, created_at FROM proactive_records WHERE status = 'judged_drop'"
    )
    stale_drop_ids: list[int] = []
    for row in drop_rows:
        created_dt = _parse_iso_utc(row["created_at"])
        if created_dt is not None and created_dt < drop_cutoff:
            stale_drop_ids.append(int(row["id"]))

    proactive_drops_deleted = 0
    if stale_drop_ids:
        async with db.write_transaction() as conn:
            for idx in range(0, len(stale_drop_ids), 500):
                batch = stale_drop_ids[idx : idx + 500]
                placeholders = ",".join("?" for _ in batch)
                cur = await conn.execute(
                    f"DELETE FROM proactive_records WHERE status = 'judged_drop' AND id IN ({placeholders})",
                    tuple(batch),
                )
                proactive_drops_deleted += max(0, int(cur.rowcount or 0))

    # 3. Orphan uploads/ GC (> 24h old & not referenced by any non-recalled timeline message or pending gift)
    orphan_uploads_deleted = 0
    orphan_uploads_bytes_freed = 0
    uploads_gc_aborted = False

    uploads_dir = settings.uploads_dir
    if uploads_dir.is_dir():
        ref_ids: set[str] = set()
        ref_names: set[str] = set()
        msg_rows = await db.fetchall(
            """
            SELECT id, attachments_json
            FROM timeline_messages
            WHERE recalled_at IS NULL
              AND attachments_json IS NOT NULL
              AND TRIM(attachments_json) != ''
              AND TRIM(attachments_json) != '[]'
            """
        )
        for mrow in msg_rows:
            try:
                ids, names = _extract_referenced_upload_keys(mrow["attachments_json"])
                ref_ids.update(ids)
                ref_names.update(names)
            except Exception as exc:
                logger.warning(
                    "Ops uploads GC aborted (fail-closed): malformed attachments_json on message_id=%s (%s)",
                    mrow["id"],
                    exc,
                )
                uploads_gc_aborted = True
                break

        if not uploads_gc_aborted:
            try:
                gift_rows = await db.fetchall(
                    """
                    SELECT source_upload_id
                    FROM wardrobe_pending_gifts
                    WHERE status = 'pending' AND source_upload_id IS NOT NULL
                    """
                )
                for grow in gift_rows:
                    uid = str(grow["source_upload_id"] or "").strip()
                    if uid:
                        ref_ids.add(uid)
            except sqlite3.OperationalError:
                pass

            uploads_root = uploads_dir.resolve()
            age_cutoff_ts = now_dt.timestamp() - max(0.0, float(orphan_upload_min_age_hours)) * 3600.0
            for entry in uploads_root.iterdir():
                if entry.name.startswith(".") or entry.is_symlink() or not entry.is_file():
                    continue
                try:
                    resolved = entry.resolve()
                except OSError:
                    continue
                if resolved.parent != uploads_root:
                    continue
                if entry.stem in ref_ids or entry.name in ref_names:
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                if st.st_mtime > age_cutoff_ts:
                    continue
                try:
                    entry.unlink()
                    orphan_uploads_deleted += 1
                    orphan_uploads_bytes_freed += int(st.st_size)
                    logger.info(
                        "Ops GC removed orphan upload: %s (age_h=%.1f, bytes=%d)",
                        entry.name,
                        (now_dt.timestamp() - st.st_mtime) / 3600.0,
                        int(st.st_size),
                    )
                except OSError as exc:
                    logger.warning("Ops GC failed to unlink orphan upload %s: %s", entry.name, exc)

    # 4. Gentle WAL checkpoint (PASSIVE normally; TRUNCATE during nightly maintenance)
    wal_checkpoint: dict[str, Any] = {
        "mode": mode,
        "busy": 0,
        "log_frames": 0,
        "checkpointed_frames": 0,
    }
    async with db._write_lock:
        async with db.conn.execute(f"PRAGMA wal_checkpoint({mode});") as cur:
            cp_row = await cur.fetchone()
    if cp_row is not None:
        wal_checkpoint["busy"] = int(cp_row[0])
        wal_checkpoint["log_frames"] = int(cp_row[1])
        wal_checkpoint["checkpointed_frames"] = int(cp_row[2])

    summary = {
        "ran_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "expired_sessions_deleted": expired_sessions_deleted,
        "proactive_drops_deleted": proactive_drops_deleted,
        "orphan_uploads_deleted": orphan_uploads_deleted,
        "orphan_uploads_bytes_freed": orphan_uploads_bytes_freed,
        "uploads_gc_aborted": uploads_gc_aborted,
        "wal_checkpoint": wal_checkpoint,
    }
    logger.info(
        "Ops maintenance finished: expired_sessions=%d proactive_drops=%d orphan_uploads=%d (%d bytes) wal_%s=(busy=%d, log=%d, ckpt=%d)",
        expired_sessions_deleted,
        proactive_drops_deleted,
        orphan_uploads_deleted,
        orphan_uploads_bytes_freed,
        mode,
        wal_checkpoint["busy"],
        wal_checkpoint["log_frames"],
        wal_checkpoint["checkpointed_frames"],
    )
    return summary


class OpsMaintenanceScheduler:
    """Low-frequency daily background maintenance scheduler (nightly TRUNCATE checkpoint + GC)."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        *,
        check_interval_seconds: int = DEFAULT_OPS_MAINTENANCE_CHECK_INTERVAL_S,
        nightly_hour: int = DEFAULT_OPS_NIGHTLY_HOUR,
    ) -> None:
        self.db = db
        self.settings = settings
        self.check_interval_seconds = max(60, int(check_interval_seconds))
        self.nightly_hour = int(nightly_hour) % 24
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._last_run_local_date: str | None = None
        self._last_run_utc: datetime | None = None

    async def _resolve_local_dt(self, now_utc: datetime) -> datetime:
        tz_name = self.settings.system_timezone
        try:
            configured = await self.db.get_config("system_timezone", tz_name)
            if isinstance(configured, str) and configured.strip():
                tz_name = configured.strip()
        except Exception:
            pass
        try:
            tz = ZoneInfo(tz_name)
        except Exception:
            tz = timezone.utc
        return now_utc.astimezone(tz)

    async def run_once(
        self,
        *,
        now_utc: datetime | None = None,
        checkpoint_mode: Literal["PASSIVE", "TRUNCATE"] | None = None,
    ) -> dict[str, Any]:
        now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        local_dt = await self._resolve_local_dt(now_dt)
        effective_mode: Literal["PASSIVE", "TRUNCATE"] = (
            checkpoint_mode
            if checkpoint_mode is not None
            else ("TRUNCATE" if local_dt.hour == self.nightly_hour else "PASSIVE")
        )
        res = await run_ops_maintenance(
            self.db,
            self.settings,
            now_utc=now_dt,
            checkpoint_mode=effective_mode,
        )
        self._last_run_local_date = local_dt.strftime("%Y-%m-%d")
        self._last_run_utc = now_dt
        return res

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="ops-maintenance-scheduler")
        logger.info(
            "OpsMaintenanceScheduler started (check_interval=%ds, nightly_hour=%02d:00)",
            self.check_interval_seconds,
            self.nightly_hour,
        )

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=float(self.check_interval_seconds),
                )
                break
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                break

            if self._stop_event.is_set():
                break
            try:
                now_dt = datetime.now(timezone.utc)
                local_dt = await self._resolve_local_dt(now_dt)
                local_date_str = local_dt.strftime("%Y-%m-%d")
                due_nightly = (
                    local_dt.hour == self.nightly_hour
                    and self._last_run_local_date != local_date_str
                )
                due_daily_fallback = (
                    self._last_run_utc is not None
                    and (now_dt - self._last_run_utc) >= timedelta(hours=24)
                )
                if due_nightly:
                    await self.run_once(now_utc=now_dt, checkpoint_mode="TRUNCATE")
                elif due_daily_fallback:
                    await self.run_once(now_utc=now_dt, checkpoint_mode="PASSIVE")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("OpsMaintenanceScheduler tick failed: %s", exc)

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("OpsMaintenanceScheduler stopped")


def _resolve_scheduler_status(background_life: Any, *, disabled: bool = False) -> str:
    """Return real runtime state of BackgroundLifeScheduler (heavy + 60s minute sync) for /api/health."""
    if disabled:
        return "disabled"
    if background_life is None:
        return "stopped"

    task = getattr(background_life, "_task", None)
    minute_task = getattr(background_life, "_minute_sync_task", None)
    for t in (task, minute_task):
        if t is not None and callable(getattr(t, "done", None)) and t.done():
            if callable(getattr(t, "cancelled", None)) and t.cancelled():
                continue
            try:
                if callable(getattr(t, "exception", None)) and t.exception() is not None:
                    return "error"
            except Exception:
                pass

    running_attr = getattr(background_life, "is_running", None)
    if callable(running_attr):
        try:
            return "running" if bool(running_attr()) else "stopped"
        except Exception:
            pass
    elif isinstance(running_attr, bool):
        return "running" if running_attr else "stopped"

    if task is None:
        return "stopped"
    if not task.done():
        if minute_task is not None and callable(getattr(minute_task, "done", None)) and minute_task.done():
            return "stopped"
        return "running"
    return "stopped"


def _build_optional_backstage_service(
    *,
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    timeline_service: TimelineService,
    state_service: StateService,
    ws_hub: WSHub,
    memory_retriever: Any = None,
) -> Any:
    """Safely instantiate BackstageService if available in the workspace."""
    if _BackstageService is None:
        return None
    candidate_kwargs: dict[str, Any] = {
        "db": db,
        "settings": settings,
        "llm_client": llm_client,
        "timeline_service": timeline_service,
        "state_service": state_service,
        "ws_hub": ws_hub,
        "memory_retriever": memory_retriever,
    }
    sig = inspect.signature(_BackstageService.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return _BackstageService(**candidate_kwargs)
    accepted = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    return _BackstageService(**accepted)


def _accepts_kwarg(cls: Any, name: str) -> bool:
    sig = inspect.signature(cls.__init__)
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


class PrivateNetworkAccessMiddleware:
    """Ensure Chromium PNA preflights get ``Access-Control-Allow-Private-Network: true`` only for allowed origins."""

    def __init__(self, app: Any, allowed_origins: Sequence[str] = ()) -> None:
        self.app = app
        self._allowed_origins = frozenset(
            origin.strip() for origin in allowed_origins if isinstance(origin, str) and origin.strip()
        )
        self._allow_all_origins = "*" in self._allowed_origins

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        has_pna_header = False
        req_pna_true = False
        req_origin: str | None = None
        for raw_name, raw_val in scope.get("headers") or ():
            name = raw_name.lower()
            if name == b"access-control-request-private-network":
                has_pna_header = True
                if raw_val.decode("latin-1").strip().lower() == "true":
                    req_pna_true = True
            elif name == b"origin":
                req_origin = raw_val.decode("latin-1").strip()

        if not has_pna_header:
            await self.app(scope, receive, send)
            return

        origin_allowed = bool(
            req_origin and (self._allow_all_origins or req_origin in self._allowed_origins)
        )

        async def send_with_pna(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers") or ())
                has_acao = any(
                    k.lower() == b"access-control-allow-origin" and bool(v.strip())
                    for k, v in headers
                )
                has_acapn = any(
                    k.lower() == b"access-control-allow-private-network"
                    for k, _ in headers
                )
                allow_pna = req_pna_true and (has_acao or origin_allowed)
                if allow_pna:
                    if not has_acapn:
                        headers.append((b"access-control-allow-private-network", b"true"))
                        message = {**message, "headers": headers}
                elif has_acapn:
                    headers = [
                        (k, v)
                        for k, v in headers
                        if k.lower() != b"access-control-allow-private-network"
                    ]
                    message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_pna)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_app_logging(attach_handler=True)
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()

        ws_hub = WSHub()
        wire_inspector = WireInspector(db=db, settings=cfg)
        shared_http_client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=SHARED_HTTP_MAX_CONNECTIONS,
                max_keepalive_connections=SHARED_HTTP_MAX_KEEPALIVE_CONNECTIONS,
                keepalive_expiry=SHARED_HTTP_KEEPALIVE_EXPIRY_S,
            ),
            timeout=httpx.Timeout(120.0, connect=10.0),
        )
        llm_client = LLMClient(
            db=db,
            secrets=secrets,
            wire_inspector=wire_inspector,
            settings=cfg,
            http_client=shared_http_client,
        )
        decision_client = DecisionClient(
            db=db,
            settings=cfg,
            secrets=secrets,
            wire_inspector=wire_inspector,
        )
        tv_kwargs: dict[str, Any] = {
            "db": db,
            "settings": cfg,
            "secrets": secrets,
            "llm_client": llm_client,
            "ws_hub": ws_hub,
            "http_client": shared_http_client,
        }
        if _accepts_kwarg(TvService, "decision_client"):
            tv_kwargs["decision_client"] = decision_client
        tv_service = TvService(**tv_kwargs)
        if getattr(tv_service, "decision_client", None) is None:
            setattr(tv_service, "decision_client", decision_client)

        tv_discover_kwargs: dict[str, Any] = {
            "db": db,
            "resolver": tv_service._get_resolver(),
            "llm_client": llm_client,
        }
        if _accepts_kwarg(TvDiscoverService, "decision_client"):
            tv_discover_kwargs["decision_client"] = decision_client
        tv_discover_service = TvDiscoverService(**tv_discover_kwargs)
        if getattr(tv_discover_service, "decision_client", None) is None:
            setattr(tv_discover_service, "decision_client", decision_client)
        tv_service.discover_service = tv_discover_service

        timeline_service = TimelineService(db=db, settings=cfg)
        window_bridge_summary_service = WindowBridgeSummaryService(
            db=db,
            llm_client=llm_client,
        )

        async def _on_window_anchor_stepped(
            character_id: str,
            evicted_messages: list[dict[str, Any]],
            new_anchor_seq: int,
            active_world_id: str | None = None,
        ) -> None:
            if getattr(window_bridge_summary_service, "_shutting_down", False):
                return
            try:
                char_row = await db.fetchone(
                    "SELECT name FROM characters WHERE id = ?",
                    (character_id,),
                )
                if char_row is None:
                    logger.debug(
                        "Skipped window step bridge summary: character_id=%s not found",
                        character_id,
                    )
                    return
                char_name = str(char_row["name"] or character_id).strip() or character_id
                resolved_world_id = (
                    str(active_world_id).strip()
                    if isinstance(active_world_id, str) and active_world_id.strip()
                    else await get_active_world_id(db)
                )
                user_persona_cfg = await db.get_config("user_persona", {"name": "你"})
                if isinstance(user_persona_cfg, dict):
                    user_name = str(user_persona_cfg.get("name") or "你").strip() or "你"
                else:
                    user_name = str(user_persona_cfg or "你").strip() or "你"
                window_bridge_summary_service.schedule_step_compression(
                    character_id=character_id,
                    character_name=char_name,
                    evicted_messages=evicted_messages,
                    new_anchor_seq=new_anchor_seq,
                    active_world_id=resolved_world_id,
                    user_name=user_name,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Window step bridge summary callback failed for character_id=%s new_anchor_seq=%d: %r",
                    character_id,
                    int(new_anchor_seq),
                    exc,
                )

        async def _on_recall_invalidation(
            character_id: str,
            recalled_min_seq: int | None = None,
            *,
            db_already_invalidated: bool = True,
        ) -> None:
            # TimelineService.recall_message / _clear_window_anchor already ran
            # invalidate_bridge_summary_in_conn inside their SQLite transaction;
            # only cancel in-flight compression tasks here so invalidation_gen is never bumped twice.
            if db_already_invalidated:
                cancel_fn = getattr(
                    window_bridge_summary_service,
                    "cancel_in_flight_for_character",
                    None,
                )
                if callable(cancel_fn):
                    res = cancel_fn(character_id)
                    if inspect.isawaitable(res):
                        await res
                    return
            inv_fn = getattr(window_bridge_summary_service, "invalidate_if_recalled", None)
            if callable(inv_fn):
                try:
                    sig = inspect.signature(inv_fn)
                    has_flag = "db_already_invalidated" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    has_flag = False
                if has_flag:
                    res = inv_fn(
                        character_id,
                        recalled_min_seq=recalled_min_seq,
                        db_already_invalidated=db_already_invalidated,
                    )
                    if inspect.isawaitable(res):
                        await res
                    return
                if not db_already_invalidated:
                    res = inv_fn(
                        character_id,
                        recalled_min_seq=recalled_min_seq,
                    )
                    if inspect.isawaitable(res):
                        await res
                    return
            tasks_by_char = getattr(window_bridge_summary_service, "_tasks_by_char", None)
            if isinstance(tasks_by_char, dict):
                cid = str(character_id or "").strip()
                for task in list(tasks_by_char.get(cid, ())):
                    if not task.done():
                        task.cancel()

        timeline_service.set_window_step_callback(_on_window_anchor_stepped)
        timeline_service.set_recall_invalidation_callback(_on_recall_invalidation)
        transit_service = CharacterTransitService(
            db=db,
            ws_hub=ws_hub,
            seconds_per_hop=cfg.walk_seconds_per_hop,
            decision_client=decision_client,
            dress_tidy_seconds=getattr(cfg, "dress_tidy_seconds", 10.0),
            dress_change_seconds=getattr(cfg, "dress_change_seconds", 18.0),
        )
        map_kwargs: dict[str, Any] = {"db": db, "settings": cfg, "ws_hub": ws_hub}
        if _accepts_kwarg(MapService, "transit_service"):
            map_kwargs["transit_service"] = transit_service
        if _accepts_kwarg(MapService, "tv_service"):
            map_kwargs["tv_service"] = tv_service
        map_service = MapService(**map_kwargs)
        if getattr(map_service, "transit_service", None) is None:
            setattr(map_service, "transit_service", transit_service)
        if getattr(map_service, "tv_service", None) is None:
            setattr(map_service, "tv_service", tv_service)
        world_kwargs: dict[str, Any] = {
            "db": db,
            "settings": cfg,
            "map_service": map_service,
            "ws_hub": ws_hub,
            "transit_service": transit_service,
        }
        if _accepts_kwarg(WorldService, "tv_service"):
            world_kwargs["tv_service"] = tv_service
        if _accepts_kwarg(WorldService, "window_bridge_summary_service"):
            world_kwargs["window_bridge_summary_service"] = window_bridge_summary_service
        world_service = WorldService(**world_kwargs)
        if getattr(world_service, "tv_service", None) is None:
            setattr(world_service, "tv_service", tv_service)
        calendar_context = CalendarContextService(db=db, settings=cfg)
        state_kwargs: dict[str, Any] = {"db": db, "settings": cfg}
        if _accepts_kwarg(StateService, "decision_client"):
            state_kwargs["decision_client"] = decision_client
        state_service = StateService(**state_kwargs)
        if getattr(state_service, "decision_client", None) is None:
            setattr(state_service, "decision_client", decision_client)

        rest_gate_kwargs: dict[str, Any] = {"db": db, "settings": cfg}
        if _accepts_kwarg(RestGate, "decision_client"):
            rest_gate_kwargs["decision_client"] = decision_client
        rest_gate = RestGate(**rest_gate_kwargs)
        if getattr(rest_gate, "decision_client", None) is None:
            setattr(rest_gate, "decision_client", decision_client)

        wardrobe_service = WardrobeService(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            ws_hub=ws_hub,
        )
        schedule_kwargs: dict[str, Any] = {
            "db": db,
            "settings": cfg,
            "llm_client": llm_client,
            "ws_hub": ws_hub,
            "calendar_fn": calendar_context.get_today_context,
            "state_service": state_service,
        }
        if _accepts_kwarg(ScheduleService, "wardrobe_service"):
            schedule_kwargs["wardrobe_service"] = wardrobe_service
        if _accepts_kwarg(ScheduleService, "transit_service"):
            schedule_kwargs["transit_service"] = transit_service
        if _accepts_kwarg(ScheduleService, "rest_gate"):
            schedule_kwargs["rest_gate"] = rest_gate
        if _accepts_kwarg(ScheduleService, "decision_client"):
            schedule_kwargs["decision_client"] = decision_client
        if _accepts_kwarg(ScheduleService, "map_service"):
            schedule_kwargs["map_service"] = map_service
        schedule_service = ScheduleService(**schedule_kwargs)
        if getattr(schedule_service, "transit_service", None) is None:
            setattr(schedule_service, "transit_service", transit_service)
        if getattr(schedule_service, "rest_gate", None) is None:
            setattr(schedule_service, "rest_gate", rest_gate)
        if getattr(schedule_service, "decision_client", None) is None:
            setattr(schedule_service, "decision_client", decision_client)
        set_schedule_map_fn = getattr(schedule_service, "set_map_service", None)
        if callable(set_schedule_map_fn):
            set_schedule_map_fn(map_service)
        if getattr(schedule_service, "map_service", None) is None:
            setattr(schedule_service, "map_service", map_service)

        # M3 services: Worldbook, Character-Isolated Long-Term Memory, AirCoordinator, optional BackstageService
        worldbook_engine = WorldbookEngine(db=db, settings=cfg)
        embedding_client = EmbeddingClient(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            http_client=build_embedding_http_client(),
            owns_http_client=True,
            http_client_factory=build_embedding_http_client,
        )
        memory_retriever = MemoryRetriever(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            embedding_client=embedding_client,
        )
        memory_summarizer = MemorySummarizer(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            retriever=memory_retriever,
            ws_hub=ws_hub,
        )
        air_coordinator = AirCoordinator(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            timeline_service=timeline_service,
            decision_client=decision_client,
        )
        backstage_service = _build_optional_backstage_service(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            timeline_service=timeline_service,
            state_service=state_service,
            ws_hub=ws_hub,
            memory_retriever=memory_retriever,
        )
        if backstage_service is not None and getattr(backstage_service, "memory_retriever", None) is None:
            setattr(backstage_service, "memory_retriever", memory_retriever)

        # M4 services: Fish Audio TTS cache, fail-closed PersonaJudge, PushDispatcher, ProactiveEngine
        tts_service = TTSCacheService(
            db=db,
            settings=cfg,
            secrets=secrets,
        )
        image_gen_service = ImageGenService(
            db=db,
            settings=cfg,
            secrets=secrets,
        )
        persona_judge_kwargs: dict[str, Any] = {
            "llm_client": llm_client,
            "settings": cfg,
        }
        if _accepts_kwarg(PersonaJudge, "decision_client"):
            persona_judge_kwargs["decision_client"] = decision_client
        persona_judge = PersonaJudge(**persona_judge_kwargs)
        if getattr(persona_judge, "decision_client", None) is None:
            setattr(persona_judge, "decision_client", decision_client)
        push_dispatcher = PushDispatcher(
            db=db,
            settings=cfg,
            secrets=secrets,
            ws_hub=ws_hub,
        )
        if backstage_service is not None:
            # BackstageService is constructed before PushDispatcher; bind the shared instance now.
            setattr(backstage_service, "push_dispatcher", push_dispatcher)
        directed_scene_service = DirectedSceneService(
            db=db,
            settings=cfg,
            llm_client=llm_client,
            decision_client=decision_client,
            timeline_service=timeline_service,
            schedule_service=schedule_service,
            rest_gate=rest_gate,
            ws_hub=ws_hub,
            transit_service=transit_service,
            push_dispatcher=push_dispatcher,
        )
        setattr(world_service, "directed_scene_service", directed_scene_service)
        proactive_kwargs: dict[str, Any] = {
            "db": db,
            "settings": cfg,
            "secrets": secrets,
            "timeline_service": timeline_service,
            "persona_judge": persona_judge,
            "dispatcher": push_dispatcher,
            "llm_client": llm_client,
            "ws_hub": ws_hub,
        }
        if _accepts_kwarg(ProactiveEngine, "tts_service"):
            proactive_kwargs["tts_service"] = tts_service
        if _accepts_kwarg(ProactiveEngine, "decision_client"):
            proactive_kwargs["decision_client"] = decision_client
        proactive_engine = ProactiveEngine(**proactive_kwargs)
        if getattr(proactive_engine, "decision_client", None) is None:
            setattr(proactive_engine, "decision_client", decision_client)

        composer_kwargs: dict[str, Any] = {
            "db": db,
            "settings": cfg,
            "timeline_service": timeline_service,
            "calendar_service": calendar_context,
            "state_service": state_service,
            "schedule_service": schedule_service,
            "worldbook_engine": worldbook_engine,
            "memory_retriever": memory_retriever,
        }
        if _accepts_kwarg(PromptComposer, "wardrobe_service"):
            composer_kwargs["wardrobe_service"] = wardrobe_service
        if _accepts_kwarg(PromptComposer, "tv_service"):
            composer_kwargs["tv_service"] = tv_service
        if _accepts_kwarg(PromptComposer, "transit_service"):
            composer_kwargs["transit_service"] = transit_service
        if _accepts_kwarg(PromptComposer, "map_service"):
            composer_kwargs["map_service"] = map_service
        if _accepts_kwarg(PromptComposer, "window_bridge_summary_service"):
            composer_kwargs["window_bridge_summary_service"] = window_bridge_summary_service
        prompt_composer = PromptComposer(**composer_kwargs)
        if getattr(prompt_composer, "tv_service", None) is None:
            setattr(prompt_composer, "tv_service", tv_service)
        if getattr(prompt_composer, "transit_service", None) is None:
            setattr(prompt_composer, "transit_service", transit_service)
        if getattr(prompt_composer, "map_service", None) is None:
            setattr(prompt_composer, "map_service", map_service)
        if getattr(prompt_composer, "window_bridge_summary_service", None) is None:
            setattr(
                prompt_composer,
                "window_bridge_summary_service",
                window_bridge_summary_service,
            )

        orchestrator_kwargs: dict[str, Any] = {
            "db": db,
            "settings": cfg,
            "llm_client": llm_client,
            "prompt_composer": prompt_composer,
            "timeline_service": timeline_service,
            "state_service": state_service,
            "rest_gate": rest_gate,
            "schedule_service": schedule_service,
            "air_coordinator": air_coordinator,
            "memory_retriever": memory_retriever,
            "memory_summarizer": memory_summarizer,
            "ws_hub": ws_hub,
            "proactive_engine": proactive_engine,
            "tts_service": tts_service,
        }
        if _accepts_kwarg(TurnOrchestrator, "wardrobe_service"):
            orchestrator_kwargs["wardrobe_service"] = wardrobe_service
        if _accepts_kwarg(TurnOrchestrator, "image_gen_service"):
            orchestrator_kwargs["image_gen_service"] = image_gen_service
        if _accepts_kwarg(TurnOrchestrator, "transit_service"):
            orchestrator_kwargs["transit_service"] = transit_service
        if _accepts_kwarg(TurnOrchestrator, "tv_service"):
            orchestrator_kwargs["tv_service"] = tv_service
        if _accepts_kwarg(TurnOrchestrator, "decision_client"):
            orchestrator_kwargs["decision_client"] = decision_client
        if _accepts_kwarg(TurnOrchestrator, "directed_scene_service"):
            orchestrator_kwargs["directed_scene_service"] = directed_scene_service
        if _accepts_kwarg(TurnOrchestrator, "map_service"):
            orchestrator_kwargs["map_service"] = map_service
        turn_orchestrator = TurnOrchestrator(**orchestrator_kwargs)
        if getattr(turn_orchestrator, "transit_service", None) is None:
            setattr(turn_orchestrator, "transit_service", transit_service)
        if getattr(turn_orchestrator, "tv_service", None) is None:
            setattr(turn_orchestrator, "tv_service", tv_service)
        if getattr(turn_orchestrator, "decision_client", None) is None:
            setattr(turn_orchestrator, "decision_client", decision_client)
        if getattr(turn_orchestrator, "directed_scene_service", None) is None:
            setattr(turn_orchestrator, "directed_scene_service", directed_scene_service)
        if getattr(turn_orchestrator, "map_service", None) is None:
            set_orch_map_fn = getattr(turn_orchestrator, "set_map_service", None)
            if callable(set_orch_map_fn):
                set_orch_map_fn(map_service)
            else:
                setattr(turn_orchestrator, "map_service", map_service)
        directed_scene_service.turn_orchestrator = turn_orchestrator
        tv_service.turn_orchestrator = turn_orchestrator

        qq_bridge_service = QqBridgeService(
            db=db,
            settings=cfg,
            secrets=secrets,
            turn_orchestrator=turn_orchestrator,
            tts_service=tts_service,
            ws_hub=ws_hub,
        )
        ws_hub.add_event_listener(qq_bridge_service.on_ws_event)
        push_dispatcher.qq_bridge_service = qq_bridge_service

        encounter_kwargs: dict[str, Any] = {
            "db": db,
            "schedule_service": schedule_service,
            "map_service": map_service,
            "turn_orchestrator": turn_orchestrator,
        }
        if _accepts_kwarg(RoomEncounterService, "decision_client"):
            encounter_kwargs["decision_client"] = decision_client
        encounter_service = RoomEncounterService(**encounter_kwargs)
        if getattr(encounter_service, "decision_client", None) is None:
            setattr(encounter_service, "decision_client", decision_client)
        set_encounter_fn = getattr(turn_orchestrator, "set_encounter_service", None)
        if callable(set_encounter_fn):
            set_encounter_fn(encounter_service)
        else:
            setattr(turn_orchestrator, "encounter_service", encounter_service)

        transit_service.add_arrival_listener(encounter_service.on_room_arrival)

        async def _on_user_moved(old_room_id: str | None, new_room_id: str) -> None:
            encounter_service.notify_user_moved(old_room_id, new_room_id)
            await schedule_service.follow_user_to_room_if_promised(
                old_room_id,
                new_room_id,
                ws_hub=ws_hub,
                transit_service=transit_service,
            )

        map_service.add_user_move_listener(_on_user_moved)

        bg_kwargs: dict[str, Any] = {
            "db": db,
            "settings": cfg,
            "schedule_service": schedule_service,
            "state_service": state_service,
            "rest_gate": rest_gate,
            "ws_hub": ws_hub,
        }
        bg_sig = inspect.signature(BackgroundLifeScheduler.__init__)
        bg_has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in bg_sig.parameters.values()
        )
        if "wardrobe_service" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["wardrobe_service"] = wardrobe_service
        if "backstage_service" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["backstage_service"] = backstage_service
        if "proactive_engine" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["proactive_engine"] = proactive_engine
        if "llm_client" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["llm_client"] = llm_client
        if "transit_service" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["transit_service"] = transit_service
        if "turn_orchestrator" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["turn_orchestrator"] = turn_orchestrator
        if "push_dispatcher" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["push_dispatcher"] = push_dispatcher
        if "tv_service" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["tv_service"] = tv_service
        if "decision_client" in bg_sig.parameters or bg_has_var_kw:
            bg_kwargs["decision_client"] = decision_client
        if "minute_sync_interval_seconds" in bg_sig.parameters or bg_has_var_kw:
            raw_minute_sync = os.environ.get(
                "RP_TOWN_MINUTE_SYNC_INTERVAL_S",
                str(DEFAULT_MINUTE_SYNC_INTERVAL_S),
            )
            try:
                minute_sync_interval_s = max(1, int(raw_minute_sync))
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid RP_TOWN_MINUTE_SYNC_INTERVAL_S=%r; falling back to %ds",
                    raw_minute_sync,
                    DEFAULT_MINUTE_SYNC_INTERVAL_S,
                )
                minute_sync_interval_s = DEFAULT_MINUTE_SYNC_INTERVAL_S
            bg_kwargs["minute_sync_interval_seconds"] = minute_sync_interval_s
        background_life = BackgroundLifeScheduler(**bg_kwargs)
        if getattr(background_life, "transit_service", None) is None:
            setattr(background_life, "transit_service", transit_service)
        if getattr(background_life, "turn_orchestrator", None) is None:
            setattr(background_life, "turn_orchestrator", turn_orchestrator)
        if getattr(background_life, "push_dispatcher", None) is None:
            setattr(background_life, "push_dispatcher", push_dispatcher)
        if getattr(background_life, "tv_service", None) is None:
            setattr(background_life, "tv_service", tv_service)
        if getattr(background_life, "decision_client", None) is None:
            setattr(background_life, "decision_client", decision_client)
        set_wakeup_cb = getattr(schedule_service, "set_wakeup_callback", None)
        if callable(set_wakeup_cb):
            set_wakeup_cb(background_life.handle_external_wakeup)

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            wire_inspector=wire_inspector,
            llm_client=llm_client,
            decision_client=decision_client,
            prompt_composer=prompt_composer,
            timeline_service=timeline_service,
            window_bridge_summary_service=window_bridge_summary_service,
            turn_orchestrator=turn_orchestrator,
            ws_hub=ws_hub,
            map_service=map_service,
            state_service=state_service,
            calendar_context=calendar_context,
            rest_gate=rest_gate,
            schedule_service=schedule_service,
            background_life=background_life,
            transit_service=transit_service,
            air_coordinator=air_coordinator,
            worldbook_engine=worldbook_engine,
            memory_retriever=memory_retriever,
            memory_summarizer=memory_summarizer,
            backstage_service=backstage_service,
            directed_scene_service=directed_scene_service,
            tts_service=tts_service,
            proactive_engine=proactive_engine,
            push_dispatcher=push_dispatcher,
            wardrobe_service=wardrobe_service,
            image_gen_service=image_gen_service,
            tv_service=tv_service,
            qq_bridge_service=qq_bridge_service,
        )
        setattr(app.state.container, "world_service", world_service)
        setattr(app.state.container, "encounter_service", encounter_service)
        app.state.world_service = world_service
        app.state.tv_service = tv_service
        app.state.qq_bridge_service = qq_bridge_service
        app.state.encounter_service = encounter_service
        app.state.decision_client = decision_client
        app.state.directed_scene_service = directed_scene_service
        app.state.window_bridge_summary_service = window_bridge_summary_service

        ops_interval_s = int(
            os.environ.get(
                "RP_TOWN_OPS_MAINTENANCE_INTERVAL_S",
                str(DEFAULT_OPS_MAINTENANCE_CHECK_INTERVAL_S),
            )
        )
        ops_maintenance = OpsMaintenanceScheduler(
            db=db,
            settings=cfg,
            check_interval_seconds=ops_interval_s,
        )
        disable_scheduler = os.environ.get("RP_TOWN_DISABLE_SCHEDULER", "0").lower() in ("1", "true", "yes")
        app.state.shared_http_client = shared_http_client
        app.state.ops_maintenance = ops_maintenance
        app.state.scheduler_disabled = disable_scheduler

        if not disable_scheduler:
            background_life.start()
            ops_maintenance.start()

        await directed_scene_service.recover(disable_scheduler=disable_scheduler)

        logger.info(
            "潮汐小镇 · Tide Town backend started (version=%s, data_dir=%s, backstage=%s, tts=%s, proactive=%s, wardrobe=%s, image_gen=%s, tv=%s, qq_bridge=%s, bridge_summary=%s)",
            APP_VERSION,
            cfg.data_dir,
            backstage_service is not None,
            tts_service is not None,
            proactive_engine is not None,
            wardrobe_service is not None,
            image_gen_service is not None,
            tv_service is not None,
            qq_bridge_service is not None,
            window_bridge_summary_service is not None,
        )

        async def warm_weather_cache() -> None:
            try:
                db = app.state.container.db
                if (await weather_service.get_weather_config(db))["enabled"]:
                    await weather_service.refresh_weather_if_due(db)
            except Exception:
                logger.warning("Weather startup refresh failed", exc_info=True)

        weather_task = asyncio.create_task(warm_weather_cache(), name="weather-startup")
        try:
            yield
        finally:
            weather_task.cancel()
            await asyncio.gather(weather_task, return_exceptions=True)
            ws_hub.remove_event_listener(qq_bridge_service.on_ws_event)
            await qq_bridge_service.aclose()
            await directed_scene_service.shutdown()
            await ops_maintenance.stop()
            await background_life.stop()
            await encounter_service.shutdown()
            tv_close_fn = getattr(tv_service, "aclose", None)
            if callable(tv_close_fn):
                await tv_close_fn()
            flush_fn = getattr(turn_orchestrator, "flush_post_turn_tasks", None)
            if callable(flush_fn):
                await flush_fn(timeout=5.0)
            timeline_service.set_window_step_callback(None)
            pending_step_cbs = [
                t for t in list(getattr(timeline_service, "_callback_tasks", ())) if not t.done()
            ]
            for t in pending_step_cbs:
                t.cancel()
            if pending_step_cbs:
                await asyncio.gather(*pending_step_cbs, return_exceptions=True)
            try:
                await window_bridge_summary_service.shutdown()
            except Exception as exc:
                logger.warning("Failed to shut down window_bridge_summary_service cleanly: %s", exc)
            active_transit = getattr(app.state.container, "transit_service", None) or transit_service
            await active_transit.stop()
            retriever_close_fn = getattr(memory_retriever, "aclose", None)
            if callable(retriever_close_fn):
                try:
                    await retriever_close_fn()
                except Exception as exc:
                    logger.warning("Failed to close memory_retriever HTTP pool cleanly: %s", exc)
            decision_close_fn = getattr(decision_client, "aclose", None)
            if callable(decision_close_fn):
                try:
                    await decision_close_fn()
                except Exception as exc:
                    logger.warning("Failed to close decision_client HTTP pool cleanly: %s", exc)
            close_fn = getattr(llm_client, "aclose", None)
            if callable(close_fn):
                await close_fn()
            if not shared_http_client.is_closed:
                await shared_http_client.aclose()
            await db.close()
            logger.info("潮汐小镇 · Tide Town backend stopped")

    app = FastAPI(
        title="潮汐小镇 · Tide Town API",
        version=APP_VERSION,
        lifespan=lifespan,
    )

    cors_kwargs: dict[str, Any] = {
        "allow_origins": cfg.cors_origins,
        "allow_credentials": True,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }
    if _accepts_kwarg(CORSMiddleware, "allow_private_network"):
        cors_kwargs["allow_private_network"] = True
    app.add_middleware(CORSMiddleware, **cors_kwargs)
    app.add_middleware(
        PrivateNetworkAccessMiddleware,
        allowed_origins=cfg.cors_origins,
    )

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.get("/api/health", tags=["system"])
    async def health_check(request: Request) -> dict[str, str]:
        """Public liveness/readiness probe reporting real app version and live scheduler status."""
        container = getattr(request.app.state, "container", None)
        if container is None:
            raise AppError("ERR_INTERNAL", "应用容器尚未初始化", status_code=503)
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

        scheduler_disabled = bool(getattr(request.app.state, "scheduler_disabled", False))
        scheduler_status = _resolve_scheduler_status(
            getattr(container, "background_life", None),
            disabled=scheduler_disabled,
        )
        return {
            "status": "ok",
            "version": str(request.app.version or APP_VERSION),
            "db": "ok",
            "scheduler": scheduler_status,
        }

    # Mount API routers (map_api before system_api so /api/places, /api/rooms/{id}, /api/map/move-user use MapService+WSHub)
    app.include_router(auth_api.router)
    app.include_router(backstage_api.router)
    # Deduplicate legacy /api/health route copied from auth_api without mutating auth_api.router
    seen_health = False
    deduped_routes = []
    for route in app.router.routes:
        if getattr(route, "path", None) == "/api/health":
            if seen_health:
                continue
            seen_health = True
        deduped_routes.append(route)
    app.router.routes[:] = deduped_routes
    app.include_router(map_api.router)
    app.include_router(worlds_api.router)
    app.include_router(schedule_api.router)
    app.include_router(worldbook_api.router)
    app.include_router(memory_api.router)
    app.include_router(system_api.router)
    app.include_router(weather_api.router)
    app.include_router(providers_api.router)
    app.include_router(characters_api.router)
    app.include_router(prompt_api.router)
    app.include_router(chat_api.router)
    app.include_router(tts_api.router)
    app.include_router(proactive_api.router)
    app.include_router(wardrobe_api.router)
    app.include_router(image_gen_api.router)
    app.include_router(app_release_api.router)
    app.include_router(tv_router)
    app.include_router(qq_bridge_api.router)

    # SPA static assets + History API fallback
    dist_dir = cfg.frontend_dist_dir.resolve()
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "code": "ERR_NOT_FOUND",
                        "message": f"API endpoint not found: /{full_path}",
                        "detail": None,
                    }
                },
            )
        index_file = dist_dir / "index.html"
        if not index_file.is_file():
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "code": "ERR_FRONTEND_NOT_BUILT",
                        "message": "Frontend dist/index.html not found",
                        "detail": None,
                    }
                },
            )
        if full_path:
            candidate = (dist_dir / full_path).resolve()
            try:
                candidate.relative_to(dist_dir)
                if candidate.is_file():
                    return FileResponse(str(candidate))
            except ValueError:
                pass
        return FileResponse(str(index_file), headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
