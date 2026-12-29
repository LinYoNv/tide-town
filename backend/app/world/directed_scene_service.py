"""Durable user-directed character-to-character scene service.

Supports phone, same-room in-person, and move-then-in-person peer interactions
with strict visibility/information isolation, dual-track intent recognition
(DecisionClient first, gated LLM fallback second), non-blocking background
execution, sleep-gate respect, authentic persona reporting with push gating,
and clean lifecycle/recovery management.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import math
import re
import sqlite3
import uuid
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.chat import window_summary as _window_summary_mod
from app.chat.window_summary import (
    check_message_world_ownership,
    extract_directed_scene_ids,
    extract_room_ids_from_message,
    load_directed_scene_world_map,
    load_room_world_map,
    load_world_created_at,
)
from app.config import AppError
from app.db.database import utc_now_iso
from app.llm.decision_client import DecisionQuestion
from app.proactive.dispatcher import DEFAULT_PROACTIVE_CONFIG, PROACTIVE_CONFIG_KEY, USER_REST_SILENCE_KEY
from app.proactive.engine import is_in_quiet_hours
from app.world.rest_gate import is_sleep_gate_enabled, record_manual_wake_hold

logger = logging.getLogger(__name__)

VALID_TRANSPORTS: frozenset[str] = frozenset({"auto", "phone", "in_person", "move"})
VALID_REPORT_POLICIES: frozenset[str] = frozenset({"auto", "always", "never"})
VALID_SCENE_STATUSES: frozenset[str] = frozenset({"waiting", "running", "completed", "cancelled", "failed"})
TERMINAL_SCENE_STATUSES: frozenset[str] = frozenset({"completed", "cancelled", "failed"})

DEFAULT_MAX_TURNS: int = 4
MIN_MAX_TURNS: int = 2
MAX_MAX_TURNS: int = 6
DEFAULT_SCENE_TTL_HOURS: int = 6
DEFAULT_POLL_INTERVAL_S: float = 15.0
DEFAULT_MOVE_TIMEOUT_S: float = 40.0
DEFAULT_WAIT_TIMEOUT_S: float = 90.0
DECISION_INTENT_TIMEOUT_S: float = 5.5
DECISION_INTENT_OUTER_TIMEOUT_S: float = 6.0
LLM_INTENT_TIMEOUT_S: float = 12.0
LLM_INTENT_OUTER_TIMEOUT_S: float = 13.0
LLM_TURN_TIMEOUT_S: float = 35.0
LLM_TURN_OUTER_TIMEOUT_S: float = 40.0

# ---------------------------------------------------------------------------
# Intent prefilter regexes (0ms fast-path to prevent false triggers & latency)
# ---------------------------------------------------------------------------

_DELEGATION_ACTION_RE = re.compile(
    r"(?:"
    r"帮我|替我|麻烦(?:你)?|劳驾|"
    r"你去|过去|去找|去陪|去看看|去问|去叫|去喊|去通知|去告诉|跑一趟|"
    r"问问|问一下|问下|打听|"
    r"转告|传话|捎话|捎个话|带个话|带句话|通知|提醒|说一声|告诉|"
    r"喊|叫.{0,8}(?:过来|来|一下|醒|起床)|"
    r"发(?:个|条|一下)?(?:消息|短信|微信|信息|私信)|私信|私聊|联系|商量|约(?:一下|下|好|个)?|"
    r"跟.{0,10}说|和.{0,10}说|找.{0,8}(?:聊|问|说|商量|谈)"
    r")"
)

_THIRD_PERSON_PRONOUN_RE = re.compile(r"(?:她|他|对方|人家)")

_STRONG_PRONOUN_DELEGATION_RE = re.compile(
    r"(?:"
    r"(?:帮我|替我|麻烦你?|你去|过去|去)(?:[^，,。！!？?\n]{0,8})"
    r"(?:问问|问一下|问下|打听|找|陪|看看|转告|传话|捎话|捎个话|带个话|通知|提醒|喊|叫|联系|私信|私聊|"
    r"发(?:个|条|一下)?(?:消息|短信|微信|信息)|跟|和)"
    r"|(?:问问|问一下|问下|打听|转告|传话|通知|提醒|联系|私信|私聊|去找|过去找|去陪|去看看|"
    r"发(?:个|条|一下)?(?:消息|短信|微信|信息)给|跟|和)(?:[^，,。！!？?\n]{0,4})(?:她|他|对方|人家)"
    r")"
)

# Group-chat guard: only trigger inside phone:group when user explicitly asks for
# private contact or going in person to find someone.
_GROUP_EXPLICIT_DELEGATION_RE = re.compile(
    r"(?:"
    r"私聊|私信|私下|单独(?:联系|发(?:个|条)?(?:消息|短信|微信|信息)|找|聊|问|说|转告)|"
    r"发(?:个|条|一下)?私信|"
    r"亲自去|过去找|去[^\s，,。！!？?]{0,8}找|去房间找|去看看|去陪|跑一趟"
    r")"
)

# ---------------------------------------------------------------------------
# Output tag sanitization & structured JSON parsing
# ---------------------------------------------------------------------------

_CLOSED_THOUGHT_TAG_RE = re.compile(
    r"<(?:thought|think)\b[^>]*>([\s\S]*?)</(?:thought|think)\s*>",
    re.IGNORECASE,
)
_PC_META_TAG_RE = re.compile(r"<pc_meta\b[^>]*>[\s\S]*?</pc_meta\s*>", re.IGNORECASE)
_UNCLOSED_THOUGHT_TAG_RE = re.compile(r"<(?:thought|think)\b[^>]*>[\s\S]*$", re.IGNORECASE)
_STRAY_CLOSING_TAG_RE = re.compile(r"</(?:thought|think|pc_meta)\s*>", re.IGNORECASE)
_CONTROL_MEDIA_TAG_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"<move\b[^>]*>[\s\S]*?</move\s*>|<move\b[^>]*/>|</?move\b[^>]*>", re.IGNORECASE),
    re.compile(r"<voice\b[^>]*>[\s\S]*?</voice\s*>|<voice\b[^>]*/>|</?voice\b[^>]*>", re.IGNORECASE),
    re.compile(r"<image\b[^>]*>[\s\S]*?</image\s*>|<image\b[^>]*/>|</?image\b[^>]*>", re.IGNORECASE),
    re.compile(r"<draw\b[^>]*>[\s\S]*?</draw\s*>|<draw\b[^>]*/>|</?draw\b[^>]*>", re.IGNORECASE),
    re.compile(r"\[SILENT\]", re.IGNORECASE),
)
_BROKEN_JSON_HINT_RE = re.compile(
    r'(?:^\s*[\{\[]|"(?:content|thought|continue|directed|target_id|initiator_id)"\s*:)',
    re.IGNORECASE,
)
_META_LABEL_LINE_RE = re.compile(
    r"^\s*(?:思考|内心|内心独白|想法|潜台词|推理|分析|Thought|Thinking|Reasoning)\s*[：:]",
    re.IGNORECASE,
)


def _extract_inline_thoughts(raw: str) -> str:
    parts = [m.group(1).strip() for m in _CLOSED_THOUGHT_TAG_RE.finditer(raw or "") if m.group(1).strip()]
    return "\n".join(parts).strip()


def _clean_model_text(raw: Any) -> str:
    """Strip all thinking/meta/control/media tags before validating non-empty dialogue."""
    if not isinstance(raw, str):
        return ""
    text = raw
    text = _CLOSED_THOUGHT_TAG_RE.sub("", text)
    text = _PC_META_TAG_RE.sub("", text)
    text = _UNCLOSED_THOUGHT_TAG_RE.sub("", text)
    text = _STRAY_CLOSING_TAG_RE.sub("", text)
    for pat in _CONTROL_MEDIA_TAG_RES:
        text = pat.sub("", text)
    return text.strip()


def _parse_structured_output(
    raw: Any,
    *,
    strict_json: bool = False,
    external_thought: str = "",
) -> tuple[dict[str, Any], str]:
    """Parse structured JSON from LLM output safely without misparsing meta-labels or broken JSON."""
    if isinstance(raw, dict):
        return dict(raw), _clean_model_text(external_thought)

    from app.world.schedule_service import _extract_json_object

    raw_str = str(raw or "")
    inline_thought = _extract_inline_thoughts(raw_str)
    combined_thought = _clean_model_text(external_thought or inline_thought)

    # Strip closed thinking/pc_meta blocks first so leading CoT never breaks JSON extraction.
    without_closed = _PC_META_TAG_RE.sub("", _CLOSED_THOUGHT_TAG_RE.sub("", raw_str))
    without_closed = _STRAY_CLOSING_TAG_RE.sub("", without_closed).strip()

    for candidate in (without_closed, raw_str.strip()):
        if not candidate:
            continue
        try:
            parsed = _extract_json_object(candidate)
            if isinstance(parsed, dict):
                return parsed, combined_thought
        except Exception:
            pass

    if strict_json:
        raise AppError("ERR_SCENE_OUTPUT", "模型未返回有效的结构化 JSON", status_code=502)

    cleaned_plain = _clean_model_text(raw_str)
    if (
        not cleaned_plain
        or _BROKEN_JSON_HINT_RE.search(cleaned_plain)
        or _META_LABEL_LINE_RE.match(cleaned_plain)
    ):
        raise AppError("ERR_SCENE_OUTPUT", "角色交流返回了无效的结构化内容", status_code=502)

    return {"content": cleaned_plain, "continue": False}, combined_thought


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _parse_str_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(v).strip() for v in raw if str(v or "").strip()]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(v).strip() for v in parsed if str(v or "").strip()]


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _build_unique_short_names(actors: list[dict[str, Any]]) -> dict[str, str]:
    """Map actor_id -> unique 2-char Chinese given-name suffix (surname stripped) when unambiguous."""
    owners: dict[str, set[str]] = {}
    for actor in actors:
        cid = str(actor.get("id") or "").strip()
        name = str(actor.get("name") or "").strip()
        if cid and len(name) in (3, 4) and all("\u4e00" <= ch <= "\u9fff" for ch in name):
            owners.setdefault(name[-2:], set()).add(cid)
    return {
        next(iter(cids)): suffix
        for suffix, cids in owners.items()
        if len(cids) == 1
    }


def _actor_mentioned_in_text(
    text: str,
    actor: dict[str, Any],
    unique_short_names: dict[str, str],
) -> bool:
    """Return True if text mentions actor by full name, alias, or unique given-name short form."""
    raw = text or ""
    if not raw.strip():
        return False
    raw_lower = raw.lower()
    cid = str(actor.get("id") or "").strip()
    tokens: list[str] = []
    name = str(actor.get("name") or "").strip()
    if name:
        tokens.append(name)
    short = unique_short_names.get(cid)
    if short:
        tokens.append(short)
    for alias in _parse_str_list(actor.get("aliases_json")):
        if len(alias) >= 2:
            tokens.append(alias)
        elif len(alias) == 1 and f"@{alias}" in raw:
            return True

    for tok in tokens:
        if tok.isascii():
            if len(tok) >= 2 and re.search(
                rf"(?<![a-z0-9]){re.escape(tok.lower())}(?![a-z0-9])",
                raw_lower,
            ):
                return True
        elif tok in raw:
            return True
    return False


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _format_room_display_name(place_name: str | None, room_name: str | None) -> str:
    p = str(place_name or "").strip()
    r = str(room_name or "").strip()
    if p and r:
        return r if r.startswith(p) else f"{p}·{r}"
    return r or p or ""


def _clamp_max_turns(raw: Any) -> int:
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_TURNS
    return max(MIN_MAX_TURNS, min(MAX_MAX_TURNS, val))


def _is_ordinary_shared_phone_row(
    *,
    channel: Any,
    room_key: Any,
    metadata_json: Any,
) -> bool:
    """Return True iff the row is an ordinary shared phone DM/group message without world/scene tags."""
    shared_fn = getattr(_window_summary_mod, "is_ordinary_shared_phone_message", None)
    if callable(shared_fn):
        return bool(shared_fn(channel=channel, room_key=room_key, metadata=metadata_json))
    ch = str(channel or "").strip()
    if ch and ch != "phone":
        return False
    rk = str(room_key or "").strip()
    if rk != "phone:group" and not rk.startswith("phone:dm:"):
        return False
    if metadata_json is None:
        return True
    if isinstance(metadata_json, str):
        cleaned = metadata_json.strip()
        if not cleaned or cleaned == "null":
            return True
        try:
            meta = json.loads(cleaned)
        except (TypeError, ValueError):
            return False
    elif isinstance(metadata_json, dict):
        meta = metadata_json
    else:
        return False
    if not isinstance(meta, dict):
        return False
    if str(meta.get("world_id") or "").strip():
        return False
    if str(meta.get("directed_scene_id") or "").strip():
        return False
    return True


def _transport_human_label(transport: str) -> str:
    return {
        "phone": "手机消息",
        "in_person": "当面交谈",
        "move": "前往当面交谈",
    }.get(transport, "交流")


class DirectedSceneService:
    """Manages durable user-directed character-to-character scenes."""

    def __init__(
        self,
        *,
        db: Any,
        settings: Any,
        llm_client: Any = None,
        decision_client: Any = None,
        timeline_service: Any = None,
        schedule_service: Any = None,
        rest_gate: Any = None,
        ws_hub: Any = None,
        transit_service: Any = None,
        push_dispatcher: Any = None,
        turn_orchestrator: Any = None,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        move_timeout_s: float = DEFAULT_MOVE_TIMEOUT_S,
        wait_timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
    ) -> None:
        self.db = db
        self.settings = settings
        self.llm_client = llm_client
        self.decision_client = decision_client
        self.timeline_service = timeline_service
        self.schedule_service = schedule_service
        self.rest_gate = rest_gate
        self.ws_hub = ws_hub
        self.transit_service = transit_service
        self.push_dispatcher = push_dispatcher
        self.turn_orchestrator = turn_orchestrator

        self._poll_interval_s = max(0.5, float(poll_interval_s))
        self._move_timeout_s = max(0.2, float(move_timeout_s))
        self._wait_timeout_s = max(1.0, float(wait_timeout_s))

        self._locks: dict[str, asyncio.Lock] = {}
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._scene_cancel_events: dict[str, asyncio.Event] = {}
        self._push_tasks: set[asyncio.Task[Any]] = set()
        self._worker: asyncio.Task[Any] | None = None
        self._closed = False

    # ------------------------------------------------------------------
    # Basic config / entity / broadcast helpers
    # ------------------------------------------------------------------

    async def _world(self) -> str:
        raw = await self.db.get_config("active_world_id", "tide_town")
        val = str(raw or "").strip()
        return val or "tide_town"

    async def _tz(self) -> ZoneInfo:
        default_tz = str(getattr(self.settings, "system_timezone", None) or "Asia/Shanghai")
        raw = await self.db.get_config("system_timezone", default_tz)
        tz_name = str(raw or default_tz).strip() or "Asia/Shanghai"
        try:
            return ZoneInfo(tz_name)
        except Exception:
            return ZoneInfo("Asia/Shanghai")

    async def _read_user_room_id(self, conn: Any | None = None) -> str | None:
        """Read system_config['user_room_id'] safely without double json.loads."""
        if conn is None:
            raw = await self.db.get_config("user_room_id", None)
            if isinstance(raw, str):
                cleaned = raw.strip()
                return cleaned or None
            return None

        async with conn.execute(
            "SELECT value_json FROM system_config WHERE key = 'user_room_id'"
        ) as cur:
            row = await cur.fetchone()
        if row is None or row[0] is None:
            return None
        try:
            parsed = json.loads(row[0])
        except (TypeError, ValueError):
            parsed = row[0]
        if isinstance(parsed, str):
            cleaned = parsed.strip()
            return cleaned or None
        return None

    async def _broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        if self.ws_hub is None:
            return
        broadcast_fn = getattr(self.ws_hub, "broadcast", None)
        if not callable(broadcast_fn):
            return
        try:
            res = broadcast_fn(event_type, data)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Directed scene WS broadcast(%s) failed: err_type=%s",
                event_type,
                type(exc).__name__,
            )

    async def _broadcast_scene_updated(self, scene: Mapping[str, Any]) -> None:
        await self._broadcast(
            "backstage.directed.updated",
            {
                "scene_id": str(scene["scene_id"]),
                "world_id": str(scene["world_id"]),
                "status": str(scene["status"]),
                "report_status": str(scene["report_status"]),
                "room_id": scene["room_id"],
                "initiator_id": str(scene["initiator_id"]),
                "target_id": str(scene["target_id"]),
            },
        )

    async def _actor(self, cid: str, world: str) -> dict[str, Any]:
        row = await self.db.fetchone(
            """
            SELECT c.id, c.name, c.short_bio, c.persona_text,
                   s.room_id, COALESCE(s.sleep_state, 'awake') AS sleep_state,
                   COALESCE(s.activity_text, '') AS activity_text,
                   r.name AS room_name, p.name AS place_name, p.world_id
            FROM characters c
            JOIN character_states s ON s.character_id = c.id
            JOIN rooms r ON r.id = s.room_id
            JOIN town_places p ON p.id = r.place_id
            WHERE c.id = ? AND c.enabled = 1 AND r.enabled = 1 AND p.enabled = 1
            """,
            (cid,),
        )
        if row is None or str(row["world_id"]) != world:
            raise AppError("ERR_SCENE_CHARACTER", "场景角色不在当前世界的有效地点", status_code=409)
        data = dict(row)
        data["sleep_state"] = str(data.get("sleep_state") or "awake").strip().lower()
        walk = self.transit_service.get_transit(cid) if self.transit_service is not None else None
        data["walking"] = walk
        return data

    async def _room(self, rid: str, world: str) -> dict[str, Any]:
        row = await self.db.fetchone(
            """
            SELECT r.id, r.name, p.name AS place_name, p.world_id
            FROM rooms r
            JOIN town_places p ON p.id = r.place_id
            WHERE r.id = ? AND r.enabled = 1 AND p.enabled = 1
            """,
            (rid,),
        )
        if row is None or str(row["world_id"]) != world:
            raise AppError("ERR_SCENE_ROOM", "目的地不在当前世界或已停用", status_code=409)
        return dict(row)

    async def _audience(
        self,
        rid: str | None,
        *,
        conn: Any | None = None,
        sleep_gate_on: bool | None = None,
    ) -> list[str]:
        """Return enabled characters currently in `rid` (respecting sleep_gate_enabled & active departures)."""
        if not rid:
            return []
        gate_on = (
            await is_sleep_gate_enabled(conn if conn is not None else self.db)
            if sleep_gate_on is None
            else bool(sleep_gate_on)
        )
        sql = (
            """
            SELECT c.id FROM characters c
            JOIN character_states s ON c.id = s.character_id
            WHERE c.enabled = 1 AND s.room_id = ? AND COALESCE(s.sleep_state, 'awake') != 'asleep'
            ORDER BY c.sort_order ASC, c.id ASC
            """
            if gate_on
            else """
            SELECT c.id FROM characters c
            JOIN character_states s ON c.id = s.character_id
            WHERE c.enabled = 1 AND s.room_id = ?
            ORDER BY c.sort_order ASC, c.id ASC
            """
        )
        if conn is not None:
            async with conn.execute(sql, (rid,)) as cur:
                rows = await cur.fetchall()
        else:
            rows = await self.db.fetchall(sql, (rid,))

        get_transit = (
            getattr(self.transit_service, "get_transit", None)
            if self.transit_service is not None
            else None
        )
        visible: list[str] = []
        for row in rows:
            cid = str(row["id"])
            if callable(get_transit):
                tr = get_transit(cid)
                if isinstance(tr, dict) and tr.get("to_room_id") != rid:
                    continue
            visible.append(cid)
        return visible

    def _check_cancel(self, cancel_event: asyncio.Event | None) -> None:
        if self._closed or (cancel_event is not None and cancel_event.is_set()):
            raise asyncio.CancelledError("Directed scene cancelled")

    async def _source_valid(self, scene: Mapping[str, Any]) -> None:
        if await self._world() != str(scene["world_id"]):
            raise AppError("ERR_SCENE_WORLD", "场景所属世界已切换", status_code=409)
        src_mid = scene.get("source_message_id")
        if src_mid is not None:
            row = await self.db.fetchone(
                "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                (src_mid,),
            )
            if row is None or row["recalled_at"] is not None:
                raise AppError("ERR_SCENE_SOURCE", "发起消息已撤回，停止角色交流", status_code=409)

    async def _cancel_walk_safe(
        self,
        char_id: str,
        *,
        reason: str,
        expected_walk_id: str | None = None,
        expected_owner_token: str | None = None,
    ) -> None:
        if self.transit_service is None:
            return
        cancel_fn = getattr(self.transit_service, "cancel_walk", None)
        if not callable(cancel_fn):
            return
        try:
            kwargs: dict[str, Any] = {"reason": reason, "broadcast": True}
            if expected_walk_id and _accepts_kwarg(cancel_fn, "expected_walk_id"):
                kwargs["expected_walk_id"] = expected_walk_id
            if expected_owner_token and _accepts_kwarg(cancel_fn, "expected_owner_token"):
                kwargs["expected_owner_token"] = expected_owner_token
            res = cancel_fn(char_id, **kwargs)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning("Directed scene cancel_walk failed for %s: %s", char_id, type(exc).__name__)

    # ------------------------------------------------------------------
    # LLM & DecisionClient routing helpers
    # ------------------------------------------------------------------

    async def _has_active_decision_route(self) -> bool:
        dc = self.decision_client
        if dc is None or not callable(getattr(dc, "decide", None)):
            return False
        has_fn = getattr(dc, "has_active_decision_route", None)
        if callable(has_fn):
            try:
                active = has_fn("decision_default")
                if inspect.isawaitable(active):
                    active = await active
                return bool(active)
            except Exception as exc:  # noqa: BLE001
                logger.info("DirectedScene decision route check failed: err_type=%s", type(exc).__name__)
                return False
        resolve_fn = getattr(dc, "resolve_decision_route", None)
        if callable(resolve_fn):
            try:
                resolved = resolve_fn("decision_default")
                if inspect.isawaitable(resolved):
                    resolved = await resolved
                if resolved is None:
                    return False
                if isinstance(resolved, Mapping) and resolved.get("enabled") is False:
                    return False
                return True
            except Exception as exc:  # noqa: BLE001
                logger.info("DirectedScene decision route resolve failed: err_type=%s", type(exc).__name__)
                return False
        return True

    async def _resolve_llm_purpose(self, candidates: tuple[str, ...]) -> str | None:
        if self.llm_client is None or not callable(getattr(self.llm_client, "complete", None)):
            return None
        resolve_fn = getattr(self.llm_client, "resolve_route", None)
        if not callable(resolve_fn):
            return candidates[0] if candidates else None
        for purpose in candidates:
            try:
                res = resolve_fn(purpose)
                if inspect.isawaitable(res):
                    await res
                return purpose
            except AppError:
                continue
            except Exception as exc:  # noqa: BLE001
                logger.info("DirectedScene route probe failed for %s: err_type=%s", purpose, type(exc).__name__)
                continue
        return None

    async def _invoke_llm(
        self,
        *,
        purposes: tuple[str, ...],
        task: str,
        system_prompt: str,
        user_prompt: str,
        character_id: str | None = None,
        scene_id: str | None = None,
        temperature: float = 0.65,
        max_tokens: int | None = None,
        timeout_s: float = LLM_TURN_TIMEOUT_S,
        outer_timeout_s: float = LLM_TURN_OUTER_TIMEOUT_S,
        disable_thinking: bool = False,
        strict_json: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[dict[str, Any], str, str]:
        """Resolve an available LLM route, call complete(), and return (parsed_dict, extracted_thought, trace_id)."""
        purpose = await self._resolve_llm_purpose(purposes)
        if purpose is None:
            raise AppError("ERR_SCENE_LLM", "角色交流模型路由未配置", status_code=503)

        params: dict[str, Any] = {
            "temperature": temperature,
            "timeout_s": timeout_s,
        }
        if max_tokens is not None:
            params["max_tokens"] = int(max_tokens)

        complete_fn = self.llm_client.complete
        candidate_kwargs: dict[str, Any] = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "character_id": character_id,
            "manifest": {"source": task, "scene_id": scene_id},
            "params": params,
            "cancel_event": cancel_event,
            "disable_thinking": disable_thinking,
        }
        call_kwargs = {
            k: v for k, v in candidate_kwargs.items() if _accepts_kwarg(complete_fn, k)
        }
        result = await asyncio.wait_for(complete_fn(**call_kwargs), timeout=outer_timeout_s)
        raw_content = getattr(result, "content", result)
        ext_thought = str(getattr(result, "thought_content", "") or "")
        trace_id = str(getattr(result, "trace_id", "") or "")
        parsed, thought = _parse_structured_output(
            raw_content,
            strict_json=strict_json,
            external_thought=ext_thought,
        )
        return parsed, thought, trace_id

    # ------------------------------------------------------------------
    # Dual-track low-latency intent recognition
    # ------------------------------------------------------------------

    async def _load_filtered_context(
        self,
        *,
        source_room_key: str,
        source_character_ids: list[str],
        source_message_id: int | None,
        limit: int = 6,
        active_world_id: str | None = None,
        active_world_created_at: str | None = None,
    ) -> list[dict[str, Any]]:
        """Load recent room/DM messages strictly visible to source_character_ids and owned by active world."""
        if not source_character_ids:
            return []

        target_limit = max(1, int(limit))
        resolved_world_id = str(active_world_id or "").strip() or await self._world()
        resolved_world_created_at = (
            str(active_world_created_at).strip()
            if active_world_created_at is not None
            else await load_world_created_at(self.db, resolved_world_id)
        )

        placeholders = ",".join("?" for _ in source_character_ids)
        base_clauses = [
            "tm.room_key = ?",
            "tm.recalled_at IS NULL",
            "tm.sender_type IN ('user', 'character')",
            f"EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value IN ({placeholders}))",
        ]
        base_params: list[Any] = [source_room_key, *source_character_ids]
        if source_message_id is not None:
            base_clauses.append("tm.id != ?")
            base_params.append(int(source_message_id))

        page_size = max(target_limit * 4, 24)
        cursor_before_seq: int | None = None
        kept: list[dict[str, Any]] = []
        dropped_count = 0

        while len(kept) < target_limit:
            clauses = list(base_clauses)
            params = list(base_params)
            if cursor_before_seq is not None:
                clauses.append("tm.seq < ?")
                params.append(cursor_before_seq)
            params.append(page_size)

            rows = await self.db.fetchall(
                f"""
                SELECT tm.id, tm.seq, tm.channel, tm.room_id, tm.room_key,
                       tm.sender_type, tm.sender_id, tm.content, tm.metadata_json,
                       c.name AS sender_name
                FROM timeline_messages tm
                LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
                WHERE {' AND '.join(clauses)}
                ORDER BY tm.seq DESC
                LIMIT ?
                """,
                tuple(params),
            )
            if not rows:
                break

            page_dicts = [dict(r) for r in rows]
            room_ids: set[str] = set()
            scene_ids: set[str] = set()
            for item in page_dicts:
                room_ids.update(
                    extract_room_ids_from_message(
                        item,
                        db_room_id=item.get("room_id"),
                        db_room_key=item.get("room_key"),
                        authoritative_db=True,
                    )
                )
                scene_ids.update(
                    extract_directed_scene_ids(
                        item,
                        db_metadata_json=item.get("metadata_json"),
                        db_room_key=item.get("room_key"),
                        authoritative_db=True,
                    )
                )

            room_world_map = await load_room_world_map(self.db, room_ids)
            scene_world_map = await load_directed_scene_world_map(self.db, scene_ids)

            for item in page_dicts:
                if _is_ordinary_shared_phone_row(
                    channel=item.get("channel"),
                    room_key=item.get("room_key"),
                    metadata_json=item.get("metadata_json"),
                ):
                    ok, reason = True, ""
                else:
                    ok, reason = check_message_world_ownership(
                        item,
                        target_world_id=resolved_world_id,
                        target_world_created_at=resolved_world_created_at,
                        room_world_map=room_world_map,
                        scene_world_map=scene_world_map,
                        db_room_id=item.get("room_id"),
                        db_room_key=item.get("room_key"),
                        db_metadata_json=item.get("metadata_json"),
                        db_channel=item.get("channel"),
                        authoritative_db=True,
                    )
                if not ok:
                    dropped_count += 1
                    logger.info(
                        "DirectedSceneService._load_filtered_context dropped cross-world/orphan message "
                        "id=%r seq=%r room_key=%r active_world_id=%s (%s)",
                        item.get("id"),
                        item.get("seq"),
                        item.get("room_key"),
                        resolved_world_id,
                        reason,
                    )
                    continue
                kept.append(item)
                if len(kept) >= target_limit:
                    break

            if len(rows) < page_size:
                break
            oldest_seq = int(rows[-1]["seq"])
            if cursor_before_seq is not None and oldest_seq >= cursor_before_seq:
                break
            cursor_before_seq = oldest_seq

        if dropped_count > 0:
            logger.info(
                "DirectedSceneService._load_filtered_context excluded %d cross-world/orphan message(s) "
                "for room_key=%r active_world_id=%s (kept=%d/%d)",
                dropped_count,
                source_room_key,
                resolved_world_id,
                len(kept),
                target_limit,
            )
        return kept

    @staticmethod
    def _match_explicit_destination_room(
        text: str,
        rooms: list[dict[str, Any]],
    ) -> str | None:
        """Resolve an unambiguously named room in text when transport == 'move'."""
        candidates: list[tuple[int, str]] = []
        for r in rooms:
            rname = str(r.get("name") or "").strip()
            if len(rname) >= 2 and rname in text:
                candidates.append((len(rname), str(r["id"])))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        top_len = candidates[0][0]
        top_matches = {rid for length, rid in candidates if length == top_len}
        return next(iter(top_matches)) if len(top_matches) == 1 else None

    async def recognize(
        self,
        text: str,
        *,
        source_character_ids: list[str],
        source_room_key: str,
        source_message_id: int | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any] | None:
        """Identify whether a user message delegates character A to contact/meet character B.

        Track 0: O(1) high-confidence lexical & actor-presence prefilter (zero LLM cost on normal chat).
        Track 1 (priority): Single parallel DecisionClient.decide() call (zero thinking, <= 6s).
        Track 2 (fallback when no decision route): Gated LLMClient.complete() only on explicit
                 actor name + delegation verb hit (disable_thinking=True, max_tokens=256, timeout <= 12s).
        """
        cleaned = (text or "").strip()
        if not cleaned or len(cleaned) > 2000 or not source_character_ids:
            return None
        self._check_cancel(cancel_event)

        is_group_chat = str(source_room_key or "").strip() == "phone:group"
        if is_group_chat and not _GROUP_EXPLICIT_DELEGATION_RE.search(cleaned):
            return None

        world = await self._world()
        world_created_at = await load_world_created_at(self.db, world)
        actor_rows = await self.db.fetchall(
            """
            SELECT c.id, c.name, c.aliases_json, s.room_id,
                   COALESCE(s.sleep_state, 'awake') AS sleep_state,
                   r.name AS room_name, p.name AS place_name
            FROM characters c
            JOIN character_states s ON s.character_id = c.id
            JOIN rooms r ON r.id = s.room_id
            JOIN town_places p ON p.id = r.place_id
            WHERE c.enabled = 1 AND r.enabled = 1 AND p.enabled = 1 AND p.world_id = ?
            ORDER BY c.sort_order ASC, c.id ASC
            """,
            (world,),
        )
        actors = [dict(r) for r in actor_rows]
        if len(actors) < 2:
            return None

        actor_by_id = {str(a["id"]): a for a in actors}
        valid_initiators = [
            actor_by_id[cid]
            for cid in dict.fromkeys(str(c).strip() for c in source_character_ids if str(c or "").strip())
            if cid in actor_by_id
        ]
        if not valid_initiators:
            return None
        initiator_id_set = {str(a["id"]) for a in valid_initiators}

        # Non-group chats only consider enabled characters outside source_character_ids.
        # Group chats allow any other enabled character when explicit private/move delegation was requested.
        other_actors = [a for a in actors if str(a["id"]) not in initiator_id_set]
        if not is_group_chat and not other_actors:
            return None
        target_pool = other_actors if not is_group_chat else actors

        unique_short_names = _build_unique_short_names(actors)
        mentioned_targets = [
            a for a in target_pool if _actor_mentioned_in_text(cleaned, a, unique_short_names)
        ]
        action_hit = bool(_DELEGATION_ACTION_RE.search(cleaned))
        explicit_name_and_action = bool(mentioned_targets and action_hit)

        context_rows: list[dict[str, Any]] | None = None
        pronoun_context_hit = False
        if not explicit_name_and_action:
            if (
                not is_group_chat
                and _THIRD_PERSON_PRONOUN_RE.search(cleaned)
                and _STRONG_PRONOUN_DELEGATION_RE.search(cleaned)
            ):
                context_rows = await self._load_filtered_context(
                    source_room_key=source_room_key,
                    source_character_ids=list(initiator_id_set),
                    source_message_id=source_message_id,
                    limit=6,
                    active_world_id=world,
                    active_world_created_at=world_created_at,
                )
                recent_three = context_rows[:3]
                if any(
                    _actor_mentioned_in_text(str(msg.get("content") or ""), cand, unique_short_names)
                    for msg in recent_three
                    for cand in other_actors
                ):
                    pronoun_context_hit = True

        if not explicit_name_and_action and not pronoun_context_hit:
            return None

        if context_rows is None:
            context_rows = await self._load_filtered_context(
                source_room_key=source_room_key,
                source_character_ids=list(initiator_id_set),
                source_message_id=source_message_id,
                limit=6,
                active_world_id=world,
                active_world_created_at=world_created_at,
            )

        room_rows = await self.db.fetchall(
            """
            SELECT r.id, r.name, p.name AS place_name
            FROM rooms r
            JOIN town_places p ON p.id = r.place_id
            WHERE p.world_id = ? AND r.enabled = 1 AND p.enabled = 1
            """,
            (world,),
        )
        rooms = [dict(r) for r in room_rows]

        # Track 1 (priority): DecisionClient parallel classification
        if await self._has_active_decision_route():
            return await self._recognize_with_decision_model(
                cleaned=cleaned,
                source_room_key=source_room_key,
                is_group_chat=is_group_chat,
                valid_initiators=valid_initiators,
                target_pool=target_pool,
                rooms=rooms,
                context_rows=context_rows,
                cancel_event=cancel_event,
            )

        # Track 2 (fallback when no decision route is configured):
        # Strictly requires explicit target name + delegation verb hit.
        if not explicit_name_and_action:
            return None

        return await self._recognize_with_llm_fallback(
            cleaned=cleaned,
            source_room_key=source_room_key,
            is_group_chat=is_group_chat,
            valid_initiators=valid_initiators,
            target_pool=target_pool,
            rooms=rooms,
            context_rows=context_rows,
            cancel_event=cancel_event,
        )

    async def _recognize_with_decision_model(
        self,
        *,
        cleaned: str,
        source_room_key: str,
        is_group_chat: bool,
        valid_initiators: list[dict[str, Any]],
        target_pool: list[dict[str, Any]],
        rooms: list[dict[str, Any]],
        context_rows: list[dict[str, Any]],
        cancel_event: asyncio.Event | None,
    ) -> dict[str, Any] | None:
        channel_desc = (
            "手机群聊（仅在明确要求私下联系或亲自前往某房间找人时才算委托）"
            if is_group_chat
            else ("手机私聊" if source_room_key.startswith("phone:") else "房间当面对话")
        )
        init_lines = [
            f"- {a['id']}: {a['name']}（当前在{_format_room_display_name(a.get('place_name'), a.get('room_name'))}）"
            for a in valid_initiators
        ]
        target_lines = [
            f"- {a['id']}: {a['name']}（当前在{_format_room_display_name(a.get('place_name'), a.get('room_name'))}，状态:{a.get('sleep_state', 'awake')}）"
            for a in target_pool
        ]
        ctx_lines: list[str] = []
        for msg in reversed(context_rows):
            who = "用户" if msg["sender_type"] == "user" else (msg.get("sender_name") or msg["sender_id"])
            snippet = " ".join(str(msg.get("content") or "").split())[:140]
            if snippet:
                ctx_lines.append(f"{who}: {snippet}")

        state_parts = [
            f"【当前频道】{channel_desc}",
            "【可委托的执行角色】\n" + "\n".join(init_lines),
            "【候选目标角色】\n" + "\n".join(target_lines),
        ]
        if ctx_lines:
            state_parts.append("【近期对话上下文（仅用于指代消解，历史中的委托不算本轮指令）】\n" + "\n".join(ctx_lines))
        state_parts.append(f"【用户最新消息】{cleaned}")
        state_text = "\n\n".join(state_parts)

        target_criteria: dict[str, str] = {
            str(a["id"]): f"委托对象是 {a['name']}"
            for a in target_pool
        }
        target_criteria["none"] = "没有明确目标角色或不是委托指令"

        questions: dict[str, DecisionQuestion] = {
            "is_delegation": DecisionQuestion(
                type="choice",
                instructions=(
                    "判断用户最新消息是否明确委托执行角色去联系、传话、打听或亲自前往找另一位目标角色交流。"
                    "普通闲聊、假设情景、回忆过去、询问建议、否定指令、或用户直接向当前角色发问都选 no。"
                    + ("当前是群聊，只有明确要求私下联系/私信或亲自前往找某人时才选 yes。" if is_group_chat else "")
                ),
                criteria={
                    "yes": "用户明确委托角色去联系、问询、转告或前往找另一位目标角色。",
                    "no": "普通聊天、假设、回忆、否定指令或未构成跨角色委托。",
                },
            ),
            "target_id": DecisionQuestion(
                type="choice",
                instructions="选择被联系或寻找的目标角色 ID；若非委托或目标不明确，选 none。",
                criteria=target_criteria,
            ),
            "transport": DecisionQuestion(
                type="choice",
                instructions=(
                    "判断用户指定的交流方式：明确要求亲自过去/前往找人选 move；"
                    "明确要求发消息/短信/微信/私信/打电话选 phone；未强制指定方式选 auto。"
                ),
                criteria={
                    "move": "明确要求角色移动、过去或亲自去某地找目标角色。",
                    "phone": "明确要求通过手机发消息、私信、微信、短信等方式联系。",
                    "auto": "未强制指定移动或手机，按双方是否同房自动决定。",
                },
            ),
            "wake_target": DecisionQuestion(
                type="choice",
                instructions="判断用户是否明确要求叫醒、喊醒或拍醒正在睡觉的目标角色。",
                criteria={
                    "yes": "用户明确要求叫醒熟睡的目标角色。",
                    "no": "未要求叫醒目标角色，或明确不要吵醒对方。",
                },
            ),
        }
        if len(valid_initiators) > 1:
            questions["initiator_id"] = DecisionQuestion(
                type="choice",
                instructions="从可委托执行角色中选择用户指定负责执行本次委托的角色 ID。",
                criteria={
                    str(a["id"]): f"由 {a['name']} 执行委托"
                    for a in valid_initiators
                },
            )

        decide_fn = self.decision_client.decide
        candidate_kwargs: dict[str, Any] = {
            "purpose": "decision_default",
            "state": state_text,
            "questions": questions,
            "timeout_s": DECISION_INTENT_TIMEOUT_S,
            "cancel_event": cancel_event,
            "manifest": {"source": "directed_scene_intent", "room_key": source_room_key},
            "task": "directed_scene_intent",
        }
        call_kwargs = {k: v for k, v in candidate_kwargs.items() if _accepts_kwarg(decide_fn, k)}

        try:
            res = await asyncio.wait_for(
                decide_fn(**call_kwargs),
                timeout=DECISION_INTENT_OUTER_TIMEOUT_S,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.info("Directed-scene decision intent unavailable (%s); keeping normal chat", type(exc).__name__)
            return None

        self._check_cancel(cancel_event)

        raw_answers = res.get("answers") if isinstance(res, Mapping) else getattr(res, "answers", None)
        if not isinstance(raw_answers, Mapping):
            return None

        def _get_choice(qid: str) -> tuple[str | None, float | None, Any]:
            ans = raw_answers.get(qid)
            if ans is None:
                return None, None, None
            if isinstance(ans, Mapping):
                choice = ans.get("choice")
                conf = ans.get("confidence")
                probs = ans.get("probabilities")
            else:
                choice = getattr(ans, "choice", None)
                conf = getattr(ans, "confidence", None)
                probs = getattr(ans, "probabilities", None)
            clean_choice = str(choice).strip() if isinstance(choice, str) and choice.strip() else None
            conf_val = float(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) and math.isfinite(float(conf)) else None
            return clean_choice, conf_val, probs

        is_del_choice, is_del_conf, is_del_probs = _get_choice("is_delegation")
        if is_del_choice != "yes":
            return None
        if is_del_conf is not None and is_del_conf < 0.55:
            return None
        if isinstance(is_del_probs, Mapping) and "yes" in is_del_probs:
            try:
                if float(is_del_probs["yes"]) < 0.55:
                    return None
            except (TypeError, ValueError):
                pass

        target_id, _, _ = _get_choice("target_id")
        valid_target_ids = {str(a["id"]) for a in target_pool}
        if not target_id or target_id == "none" or target_id not in valid_target_ids:
            return None

        valid_initiator_ids = {str(a["id"]) for a in valid_initiators}
        if len(valid_initiators) == 1:
            initiator_id = str(valid_initiators[0]["id"])
        else:
            initiator_id, _, _ = _get_choice("initiator_id")
            if not initiator_id or initiator_id not in valid_initiator_ids:
                return None

        if initiator_id == target_id:
            return None

        transport, _, _ = _get_choice("transport")
        if transport not in ("auto", "phone", "move"):
            transport = "auto"

        wake_choice, _, _ = _get_choice("wake_target")
        wake_target = wake_choice == "yes"

        dest_room_id = (
            self._match_explicit_destination_room(cleaned, rooms)
            if transport == "move"
            else None
        )
        return {
            "initiator_id": initiator_id,
            "target_id": target_id,
            "transport": transport,
            "destination_room_id": dest_room_id,
            "wake_target": wake_target,
            "report_policy": "auto",
            "directive": cleaned,
        }

    async def _recognize_with_llm_fallback(
        self,
        *,
        cleaned: str,
        source_room_key: str,
        is_group_chat: bool,
        valid_initiators: list[dict[str, Any]],
        target_pool: list[dict[str, Any]],
        rooms: list[dict[str, Any]],
        context_rows: list[dict[str, Any]],
        cancel_event: asyncio.Event | None,
    ) -> dict[str, Any] | None:
        valid_initiator_ids = [str(a["id"]) for a in valid_initiators]
        valid_target_ids = {str(a["id"]) for a in target_pool}
        valid_room_ids = {str(r["id"]) for r in rooms}

        system_prompt = (
            "判断用户最新消息是否明确委托某位在场角色去联系、转告或前往找另一位角色交流，"
            "而不是普通聊天、假设、回忆、询问建议、否定指令或直接向当前角色提问。"
            + ("当前处于手机群聊，仅当用户明确要求私下联系/私信或亲自前往某房间找人时才判定为 true。" if is_group_chat else "")
            + '只输出严格 JSON：{"directed":true或false,"confidence":0到1,"initiator_id":"ID",'
            '"target_id":"ID","transport":"auto|phone|in_person|move","destination_room_id":null或"ID","wake_target":false或true}。'
            "initiator_id 必须来自 available_initiators，target_id 必须来自 candidate_targets 且不能与 initiator_id 相同。"
            "仅当用户明确要求过去/前往找人时选 move；明确要求发消息/私信/微信时选 phone；否则选 auto。"
            "仅当用户明确要求叫醒熟睡目标时 wake_target 才为 true。"
        )
        prompt_payload = {
            "latest_user_message": cleaned,
            "available_initiators": [
                {"id": a["id"], "name": a["name"], "room_id": a["room_id"]}
                for a in valid_initiators
            ],
            "candidate_targets": [
                {"id": a["id"], "name": a["name"], "room_id": a["room_id"]}
                for a in target_pool
            ],
            "rooms": [{"id": r["id"], "name": r["name"]} for r in rooms],
            "recent_context": [
                {
                    "speaker": "用户" if m["sender_type"] == "user" else (m.get("sender_name") or m["sender_id"]),
                    "content": str(m.get("content") or "")[:160],
                }
                for m in reversed(context_rows)
            ],
        }
        try:
            obj, _, _ = await self._invoke_llm(
                purposes=("utility_default", "chat_main"),
                task="directed_scene_intent",
                system_prompt=system_prompt,
                user_prompt=json.dumps(prompt_payload, ensure_ascii=False),
                temperature=0.1,
                max_tokens=256,
                timeout_s=LLM_INTENT_TIMEOUT_S,
                outer_timeout_s=LLM_INTENT_OUTER_TIMEOUT_S,
                disable_thinking=True,
                strict_json=True,
                cancel_event=cancel_event,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.info("Directed-scene LLM fallback intent unavailable (%s); keeping normal chat", type(exc).__name__)
            return None

        self._check_cancel(cancel_event)

        if obj.get("directed") is not True:
            return None
        try:
            confidence = float(obj.get("confidence", 0))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(confidence) or confidence < 0.85:
            return None

        a_id = str(obj.get("initiator_id") or "").strip()
        b_id = str(obj.get("target_id") or "").strip()
        if a_id not in valid_initiator_ids or b_id not in valid_target_ids or a_id == b_id:
            return None

        transport = str(obj.get("transport") or "auto").strip()
        if transport not in VALID_TRANSPORTS:
            return None

        raw_dest = obj.get("destination_room_id")
        dest_room_id = (
            str(raw_dest).strip()
            if isinstance(raw_dest, str) and str(raw_dest).strip() in valid_room_ids
            else None
        )
        return {
            "initiator_id": a_id,
            "target_id": b_id,
            "transport": transport,
            "destination_room_id": dest_room_id,
            "wake_target": obj.get("wake_target") is True,
            "report_policy": "auto",
            "directive": cleaned,
        }

    # ------------------------------------------------------------------
    # Scene state updates, queries, and task tracking
    # ------------------------------------------------------------------

    async def _update(self, sid: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "status",
            "error",
            "report_status",
            "report_reason",
            "report_message_id",
            "room_id",
            "payload_json",
        }
        if not fields or not (fields.keys() <= allowed):
            raise ValueError(f"Unsupported directed_scenes update fields: {sorted(fields.keys())}")
        set_clause = ", ".join(f"{k} = ?" for k in fields)
        await self.db.execute_write(
            f"UPDATE directed_scenes SET {set_clause}, updated_at = ? WHERE scene_id = ?",
            (*fields.values(), utc_now_iso(), sid),
        )
        row = await self.db.fetchone("SELECT * FROM directed_scenes WHERE scene_id = ?", (sid,))
        if row is not None:
            scene_dict = dict(row)
            await self._broadcast_scene_updated(scene_dict)
            return scene_dict
        return None

    async def _enrich_public(self, rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        char_ids: set[str] = set()
        room_ids: set[str] = set()
        for r in rows:
            char_ids.add(str(r["initiator_id"]))
            char_ids.add(str(r["target_id"]))
            if r["room_id"]:
                room_ids.add(str(r["room_id"]))

        char_names: dict[str, str] = {}
        if char_ids:
            ph = ",".join("?" for _ in char_ids)
            crows = await self.db.fetchall(
                f"SELECT id, name FROM characters WHERE id IN ({ph})",
                tuple(char_ids),
            )
            char_names = {str(c["id"]): str(c["name"]) for c in crows}

        room_labels: dict[str, str] = {}
        if room_ids:
            ph = ",".join("?" for _ in room_ids)
            rrows = await self.db.fetchall(
                f"""
                SELECT r.id, r.name AS room_name, p.name AS place_name
                FROM rooms r
                LEFT JOIN town_places p ON p.id = r.place_id
                WHERE r.id IN ({ph})
                """,
                tuple(room_ids),
            )
            room_labels = {
                str(rr["id"]): _format_room_display_name(rr["place_name"], rr["room_name"])
                for rr in rrows
            }

        out: list[dict[str, Any]] = []
        for r in rows:
            item = {k: v for k, v in dict(r).items() if k != "payload_json"}
            item["wake_target"] = bool(item.get("wake_target"))
            item["initiator_name"] = char_names.get(str(r["initiator_id"]), "")
            item["target_name"] = char_names.get(str(r["target_id"]), "")
            item["room_name"] = room_labels.get(str(r["room_id"]), "") if r["room_id"] else ""
            item["trigger_mode"] = "user_directed"
            out.append(item)
        return out

    async def _messages(self, sid: str) -> list[dict[str, Any]]:
        rows = await self.db.fetchall(
            """
            SELECT id FROM timeline_messages
            WHERE json_extract(metadata_json, '$.directed_scene_id') = ?
              AND json_extract(metadata_json, '$.directed_role') IN ('initiator', 'target')
              AND recalled_at IS NULL
            ORDER BY seq ASC
            """,
            (sid,),
        )
        messages: list[dict[str, Any]] = []
        for r in rows:
            msg = await self.timeline_service.get_message(int(r["id"]))
            if msg is not None:
                messages.append(msg)
        return messages

    def _cleanup_scene_runtime_if_terminal(self, sid: str, status: str | None, report_status: str | None) -> None:
        if status not in TERMINAL_SCENE_STATUSES:
            return
        if status == "completed" and report_status == "pending":
            return
        active = self._active_tasks.get(sid)
        cur_task = asyncio.current_task()
        if active is not None and active is not cur_task and not active.done():
            return
        self._scene_cancel_events.pop(sid, None)
        lock = self._locks.get(sid)
        if lock is not None and not lock.locked():
            self._locks.pop(sid, None)

    def _launch_scene_task(self, sid: str) -> asyncio.Task[Any]:
        existing = self._active_tasks.get(sid)
        if existing is not None and not existing.done():
            return existing

        cancel_ev = self._scene_cancel_events.setdefault(sid, asyncio.Event())

        async def _runner() -> None:
            try:
                await self.resume_scene(sid, cancel_event=cancel_ev)
            except asyncio.CancelledError:
                logger.info("Directed scene background task cancelled: scene_id=%s", sid)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Unhandled error in directed scene background task: scene_id=%s err_type=%s",
                    sid,
                    type(exc).__name__,
                )
            finally:
                if self._active_tasks.get(sid) is asyncio.current_task():
                    self._active_tasks.pop(sid, None)
                with contextlib.suppress(Exception):
                    latest = await self.db.fetchone(
                        "SELECT status, report_status FROM directed_scenes WHERE scene_id = ?",
                        (sid,),
                    )
                    if latest is not None:
                        self._cleanup_scene_runtime_if_terminal(
                            sid,
                            str(latest["status"]),
                            str(latest["report_status"]),
                        )

        task = asyncio.create_task(_runner(), name=f"directed-scene-{sid}")
        self._active_tasks[sid] = task

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            if self._active_tasks.get(sid) is done_task:
                self._active_tasks.pop(sid, None)
            try:
                exc = done_task.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                logger.error(
                    "Directed scene task failed: scene_id=%s err_type=%s",
                    sid,
                    type(exc).__name__,
                )

        task.add_done_callback(_on_done)
        return task

    def _launch_report_task(self, sid: str) -> asyncio.Task[Any]:
        existing = self._active_tasks.get(sid)
        if existing is not None and not existing.done():
            return existing

        cancel_ev = self._scene_cancel_events.setdefault(sid, asyncio.Event())

        async def _runner() -> None:
            lock = self._locks.setdefault(sid, asyncio.Lock())
            if lock.locked():
                return
            status_after: str | None = None
            report_after: str | None = None
            try:
                async with lock:
                    row = await self.db.fetchone(
                        "SELECT * FROM directed_scenes WHERE scene_id = ?",
                        (sid,),
                    )
                    if row is None or row["status"] != "completed" or row["report_status"] != "pending":
                        return
                    await self._report(dict(row), cancel_ev)
                    latest = await self.db.fetchone(
                        "SELECT status, report_status FROM directed_scenes WHERE scene_id = ?",
                        (sid,),
                    )
                    if latest is not None:
                        status_after = str(latest["status"])
                        report_after = str(latest["report_status"])
            except asyncio.CancelledError:
                logger.info("Directed scene report compensation cancelled: scene_id=%s", sid)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Directed scene report compensation failed: scene_id=%s err_type=%s",
                    sid,
                    type(exc).__name__,
                )
            finally:
                if self._active_tasks.get(sid) is asyncio.current_task():
                    self._active_tasks.pop(sid, None)
                self._cleanup_scene_runtime_if_terminal(sid, status_after, report_after)

        task = asyncio.create_task(_runner(), name=f"directed-scene-report-{sid}")
        self._active_tasks[sid] = task

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            if self._active_tasks.get(sid) is done_task:
                self._active_tasks.pop(sid, None)
            try:
                exc = done_task.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                logger.error(
                    "Directed scene report task failed: scene_id=%s err_type=%s",
                    sid,
                    type(exc).__name__,
                )

        task.add_done_callback(_on_done)
        return task

    # ------------------------------------------------------------------
    # Message persistence & waking
    # ------------------------------------------------------------------

    async def _wake_character(self, actor: Mapping[str, Any], *, room_id: str | None) -> None:
        cid = str(actor["id"])
        cname = str(actor.get("name") or "")
        now = utc_now_iso()
        updated = False
        if self.rest_gate is not None:
            set_fn = getattr(self.rest_gate, "set_sleep_state", None)
            if callable(set_fn):
                res = set_fn(cid, "awake")
                if inspect.isawaitable(res):
                    await res
                updated = True
        if not updated:
            await self.db.execute_write(
                "UPDATE character_states SET sleep_state = 'awake', updated_at = ? WHERE character_id = ?",
                (now, cid),
            )
        await record_manual_wake_hold(
            self.db,
            cid,
            source="directed_scene_explicit_wake",
            now_iso=now,
        )
        payload: dict[str, Any] = {
            "character_id": cid,
            "character_name": cname,
            "sleep_state": "awake",
            "unread_count": 0,
            "unread_rooms": [],
            "unread_messages": [],
            "catching_up": False,
            "source": "directed_scene",
        }
        if room_id:
            payload["room_id"] = room_id
        await self._broadcast("character.woke_up", payload)

    async def _persist(
        self,
        scene: Mapping[str, Any],
        speaker: str,
        content: str,
        trace_id: str | None,
        *,
        thought_content: str | None = None,
        report: bool = False,
        peer_name: str = "",
        allow_external_push: bool = True,
        push_skip_reason: str = "",
    ) -> tuple[dict[str, Any], int | None, str]:
        """Atomically persist a peer dialogue turn or report message with strict state & isolation checks."""
        await self._source_valid(scene)
        sid = str(scene["scene_id"])
        initiator_id = str(scene["initiator_id"])
        target_id = str(scene["target_id"])
        partner_id = target_id if speaker == initiator_id else initiator_id
        transport = str(scene["transport"])

        has_dispatcher = bool(
            self.push_dispatcher is not None
            and callable(getattr(self.push_dispatcher, "dispatch", None))
        )
        record_id: int | None = None
        existing_report_mid: int | None = None
        channel = "phone"
        room_key = f"phone:dm:{speaker}"
        room: str | None = None
        visible: list[str] = [speaker]

        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT value_json FROM system_config WHERE key = 'active_world_id'"
            ) as cur:
                wr = await cur.fetchone()
            try:
                active_world = json.loads(wr[0]) if wr else "tide_town"
            except (TypeError, ValueError):
                active_world = "tide_town"
            if str(active_world or "tide_town") != str(scene["world_id"]):
                raise AppError("ERR_SCENE_WORLD", "场景世界已变化", status_code=409)

            scene_world_id = (
                str(scene["world_id"] or "").strip()
                or str(active_world or "tide_town").strip()
                or "tide_town"
            )
            scene_world_created_at = ""
            try:
                async with conn.execute(
                    "SELECT created_at FROM worlds WHERE id = ?",
                    (scene_world_id,),
                ) as cur:
                    world_row = await cur.fetchone()
                if world_row is not None and world_row["created_at"]:
                    scene_world_created_at = str(world_row["created_at"]).strip()
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc).lower():
                    logger.debug(
                        "worlds table unavailable during directed_scene _persist (world_id=%s): %s",
                        scene_world_id,
                        exc,
                    )
                else:
                    raise

            if scene.get("source_message_id") is not None:
                async with conn.execute(
                    "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                    (scene["source_message_id"],),
                ) as cur:
                    src = await cur.fetchone()
                if src is None or src[0] is not None:
                    raise AppError("ERR_SCENE_SOURCE", "发起消息已撤回", status_code=409)

            async with conn.execute(
                "SELECT status, report_message_id FROM directed_scenes WHERE scene_id = ?",
                (sid,),
            ) as cur:
                active_scene = await cur.fetchone()
            required_status = "completed" if report else "running"
            if active_scene is None or str(active_scene["status"]) != required_status:
                raise AppError("ERR_SCENE_CANCELLED", "场景已经结束或取消", status_code=409)

            sleep_gate_on = await is_sleep_gate_enabled(conn)

            # Verify speaker is enabled and live state is valid (no cross-channel input_epoch rejection!).
            async with conn.execute(
                """
                SELECT c.enabled, s.room_id, COALESCE(s.sleep_state, 'awake') AS sleep_state
                FROM characters c
                JOIN character_states s ON s.character_id = c.id
                WHERE c.id = ?
                """,
                (speaker,),
            ) as cur:
                actual = await cur.fetchone()
            if actual is None or not bool(actual["enabled"]):
                raise AppError("ERR_SCENE_CHARACTER", "发言角色已停用或不存在", status_code=409)
            if sleep_gate_on and str(actual["sleep_state"]).strip().lower() == "asleep":
                code = "ERR_SCENE_REPORT_ASLEEP" if report else "ERR_SCENE_STALE"
                raise AppError(code, "角色已入睡，未保存过时回复", status_code=409)

            live_user_room = await self._read_user_room_id(conn)
            now = utc_now_iso()

            if not report:
                # Verify partner is also still enabled.
                async with conn.execute(
                    """
                    SELECT c.enabled, s.room_id
                    FROM characters c
                    JOIN character_states s ON s.character_id = c.id
                    WHERE c.id = ?
                    """,
                    (partner_id,),
                ) as cur:
                    partner_live = await cur.fetchone()
                if partner_live is None or not bool(partner_live["enabled"]):
                    raise AppError("ERR_SCENE_CHARACTER", "对话目标角色已停用或不存在", status_code=409)

                role = "initiator" if speaker == initiator_id else "target"
                if transport == "phone":
                    channel = "phone"
                    room_key = f"phone:peer:{sid}"
                    room = None
                    visible = [initiator_id, target_id]
                    metadata: dict[str, Any] = {
                        "directed_scene_id": sid,
                        "directed_transport": "phone",
                        "directed_role": role,
                        "directed_peer_name": peer_name,
                        "directed_user_present": False,
                    }
                else:
                    target_room_id = str(scene["room_id"] or "")
                    if (
                        not target_room_id
                        or str(actual["room_id"] or "") != target_room_id
                        or str(partner_live["room_id"] or "") != target_room_id
                    ):
                        raise AppError("ERR_SCENE_LOCATION", "当面交流角色已不在同一房间", status_code=409)
                    channel = "in_person"
                    room_key = f"room:{target_room_id}"
                    room = target_room_id
                    visible = await self._audience(target_room_id, conn=conn, sleep_gate_on=sleep_gate_on)
                    user_in_room = bool(live_user_room and live_user_room == target_room_id)
                    metadata = {
                        "directed_scene_id": sid,
                        "directed_transport": transport,
                        "directed_role": role,
                        "directed_user_present": user_in_room,
                    }
            else:
                if active_scene["report_message_id"] is not None:
                    existing_report_mid = int(active_scene["report_message_id"])
                    async with conn.execute(
                        "SELECT id FROM proactive_records WHERE message_id = ? ORDER BY id DESC LIMIT 1",
                        (existing_report_mid,),
                    ) as cur:
                        rec_row = await cur.fetchone()
                    record_id = int(rec_row["id"]) if rec_row is not None else None
                    metadata = {"directed_scene_id": sid, "directed_report": True}
                else:
                    same_room = bool(live_user_room and str(actual["room_id"] or "") == live_user_room)
                    walking = (
                        self.transit_service.get_transit(speaker)
                        if self.transit_service is not None
                        else None
                    )
                    if same_room and not walking:
                        channel = "in_person"
                        room_key = f"room:{live_user_room}"
                        room = str(live_user_room)
                        visible = await self._audience(room, conn=conn, sleep_gate_on=sleep_gate_on)
                        if speaker not in visible:
                            visible.append(speaker)
                    else:
                        channel = "phone"
                        room_key = f"phone:dm:{speaker}"
                        room = None
                        visible = [speaker]
                    metadata = {
                        "directed_scene_id": sid,
                        "directed_report": True,
                    }

            if existing_report_mid is None:
                # P2-R3-02: Stamp immutable world provenance on every direct-SQL directed_scene write
                # (phone:peer:*, in_person room turns, and directed reports) so deleting directed_scenes
                # or rooms later never loses authoritative world ownership.
                metadata["world_id"] = scene_world_id
                if scene_world_created_at:
                    metadata["world_created_at"] = scene_world_created_at

                seq = await self.db.next_timeline_seq(conn)
                clean_thought = _clean_model_text(thought_content) or None
                cur = await conn.execute(
                    """
                    INSERT INTO timeline_messages
                      (seq, channel, room_key, room_id, sender_type, sender_id,
                       visible_char_ids_json, content, thought_content, attachments_json,
                       is_proactive, trace_id, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, 'character', ?, ?, ?, ?, '[]', ?, ?, ?, ?)
                    """,
                    (
                        seq,
                        channel,
                        room_key,
                        room,
                        speaker,
                        json.dumps(visible, ensure_ascii=False),
                        content,
                        clean_thought,
                        1 if report else 0,
                        trace_id,
                        json.dumps(metadata, ensure_ascii=False),
                        now,
                    ),
                )
                mid = int(cur.lastrowid)
                if report:
                    if channel == "phone":
                        if allow_external_push and has_dispatcher:
                            rec = await conn.execute(
                                """
                                INSERT INTO proactive_records
                                  (character_id, intent, dedupe_key, status, judge_result_json,
                                   message_id, delivery_channel, fallback_used, error_text,
                                   created_at, updated_at)
                                VALUES (?, 'directed_scene_report', ?, 'pending', NULL, ?, NULL, 0, NULL, ?, ?)
                                """,
                                (speaker, f"directed-scene-report:{sid}", mid, now, now),
                            )
                            record_id = int(rec.lastrowid or 0)
                            await conn.execute(
                                """
                                UPDATE directed_scenes
                                SET report_status = 'sent',
                                    report_message_id = ?,
                                    report_reason = '已保存到私聊，正在投递外部通知',
                                    updated_at = ?
                                WHERE scene_id = ?
                                """,
                                (mid, now, sid),
                            )
                        else:
                            reason_suffix = (
                                push_skip_reason
                                if not allow_external_push and push_skip_reason
                                else "未配置外部推送服务"
                            )
                            await conn.execute(
                                """
                                UPDATE directed_scenes
                                SET report_status = 'sent',
                                    report_message_id = ?,
                                    report_reason = ?,
                                    updated_at = ?
                                WHERE scene_id = ?
                                """,
                                (mid, f"已保存到私聊（{reason_suffix}）", now, sid),
                            )
                    else:
                        await conn.execute(
                            """
                            UPDATE directed_scenes
                            SET report_status = 'sent',
                                report_message_id = ?,
                                report_reason = '已当面转告',
                                updated_at = ?
                            WHERE scene_id = ?
                            """,
                            (mid, now, sid),
                        )
            else:
                mid = existing_report_mid

        message = await self.timeline_service.get_message(mid)
        if message is None:
            raise AppError("ERR_SCENE_PERSIST", "消息持久化后读取失败", status_code=500)

        # Broadcasts after DB commit
        if report:
            if existing_report_mid is None:
                await self._broadcast(
                    "message.new",
                    {
                        "room_key": room_key,
                        "channel": channel,
                        "room_id": room,
                        "message": message,
                        "message_id": mid,
                        "seq": message["seq"],
                        "character_id": speaker,
                        "is_proactive": True,
                    },
                )
        elif channel == "in_person":
            await self._broadcast(
                "message.new",
                {
                    "room_key": room_key,
                    "channel": "in_person",
                    "room_id": room,
                    "message": message,
                    "message_id": mid,
                    "seq": message["seq"],
                    "character_id": speaker,
                    "is_proactive": False,
                },
            )

        fresh_row = await self.db.fetchone("SELECT * FROM directed_scenes WHERE scene_id = ?", (sid,))
        if fresh_row is not None:
            await self._broadcast_scene_updated(dict(fresh_row))

        return message, record_id, channel

    # ------------------------------------------------------------------
    # Scene creation & movement
    # ------------------------------------------------------------------

    async def create_scene(
        self,
        *,
        initiator_id: str,
        target_id: str,
        directive: str,
        destination_room_id: str | None = None,
        transport: str = "auto",
        wake_target: bool = False,
        report_policy: str = "auto",
        max_turns: int = DEFAULT_MAX_TURNS,
        source_message_id: int | None = None,
        source_room_key: str | None = None,
        run_async: bool = True,
        wait_timeout_s: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Validate, persist, and launch a directed character-to-character scene."""
        self._check_cancel(cancel_event)
        clean_directive = (directive or "").strip()
        if transport not in VALID_TRANSPORTS or report_policy not in VALID_REPORT_POLICIES:
            raise AppError("ERR_SCENE_ARGUMENT", "不支持的通信方式或汇报策略", status_code=400)
        if initiator_id == target_id or not (2 <= len(clean_directive) <= 2000):
            raise AppError("ERR_SCENE_ARGUMENT", "需要不同的角色和有效交流指令", status_code=400)

        world = await self._world()
        a = await self._actor(initiator_id, world)
        b = await self._actor(target_id, world)

        resolved_transport = transport
        room: str | None = None
        if transport == "auto":
            if a["room_id"] == b["room_id"] and not a["walking"] and not b["walking"]:
                resolved_transport = "in_person"
                room = str(a["room_id"])
            else:
                resolved_transport = "phone"
                room = None
        elif transport == "phone":
            # Explicit phone ALWAYS stays phone:peer:{scene_id}, even if A and B share a room.
            resolved_transport = "phone"
            room = None
        elif transport == "in_person":
            if a["room_id"] != b["room_id"] or a["walking"] or b["walking"]:
                raise AppError(
                    "ERR_SCENE_LOCATION",
                    "当面交流需要角色已经同房且未在移动中；异地请使用手机或前往",
                    status_code=409,
                )
            room = str(a["room_id"])
        elif transport == "move":
            room = (destination_room_id or "").strip() or str(b["room_id"])
            await self._room(room, world)
            if str(b["room_id"]) != room or b["walking"]:
                raise AppError(
                    "ERR_SCENE_LOCATION",
                    "目标角色不在指定地点，不能虚构已经见面",
                    status_code=409,
                )

        if source_message_id is not None:
            src = await self.db.fetchone(
                "SELECT * FROM timeline_messages WHERE id = ?",
                (source_message_id,),
            )
            if (
                src is None
                or str(src["sender_type"]) != "user"
                or src["recalled_at"] is not None
                or str(src["room_key"]) != str(source_room_key or "")
                or initiator_id not in _parse_str_list(src["visible_char_ids_json"])
            ):
                raise AppError("ERR_SCENE_SOURCE", "无法从此用户消息委托发起角色", status_code=409)

        clamped_turns = _clamp_max_turns(max_turns)
        sid = f"scene_{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()
        expiry = (
            datetime.now(timezone.utc) + timedelta(hours=DEFAULT_SCENE_TTL_HOURS)
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        payload_json = json.dumps(
            {"max_turns": clamped_turns, "wake_target": bool(wake_target)},
            ensure_ascii=False,
        )

        existing = False
        created_row: dict[str, Any] | None = None
        async with self.db.write_transaction() as conn:
            if source_message_id is not None:
                async with conn.execute(
                    "SELECT scene_id FROM directed_scenes WHERE source_message_id = ?",
                    (source_message_id,),
                ) as cur:
                    old = await cur.fetchone()
                if old is not None:
                    sid = str(old["scene_id"])
                    existing = True

            if not existing:
                async with conn.execute(
                    """
                    SELECT scene_id FROM directed_scenes
                    WHERE status IN ('running', 'waiting')
                      AND (expires_at IS NULL OR expires_at > ?)
                      AND (initiator_id IN (?, ?) OR target_id IN (?, ?))
                    """,
                    (now, initiator_id, target_id, initiator_id, target_id),
                ) as cur:
                    busy = await cur.fetchone()
                if busy is not None:
                    raise AppError(
                        "ERR_SCENE_BUSY",
                        "相关角色已有进行中或待回复的委托，请先结束或等待",
                        status_code=409,
                    )

                await conn.execute(
                    """
                    INSERT INTO directed_scenes
                      (scene_id, world_id, initiator_id, target_id, transport, room_id,
                       directive, status, report_status, report_policy, report_reason,
                       wake_target, source_message_id, source_room_key, report_message_id,
                       error, payload_json, created_at, updated_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'running', 'pending', ?, '', ?, ?, ?, NULL, '', ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        world,
                        initiator_id,
                        target_id,
                        resolved_transport,
                        room,
                        clean_directive,
                        report_policy,
                        1 if wake_target else 0,
                        source_message_id,
                        source_room_key,
                        payload_json,
                        now,
                        now,
                        expiry,
                    ),
                )
                created_row = {
                    "scene_id": sid,
                    "world_id": world,
                    "initiator_id": initiator_id,
                    "target_id": target_id,
                    "transport": resolved_transport,
                    "room_id": room,
                    "status": "running",
                    "report_status": "pending",
                }

        task: asyncio.Task[Any] | None = None
        if not existing:
            if created_row is not None:
                await self._broadcast_scene_updated(created_row)
            task = self._launch_scene_task(sid)
        else:
            task = self._active_tasks.get(sid)

        if not run_async and task is not None:
            eff_wait = self._wait_timeout_s if wait_timeout_s is None else max(0.5, float(wait_timeout_s))
            if cancel_event is not None:
                scene_cancel = self._scene_cancel_events.get(sid)

                async def _wait_with_caller_cancel() -> None:
                    if cancel_event.is_set():
                        if scene_cancel is not None:
                            scene_cancel.set()
                        task.cancel()
                        raise asyncio.CancelledError("Caller cancelled synchronous scene wait")
                    cancel_watcher = asyncio.create_task(cancel_event.wait())
                    try:
                        done, _ = await asyncio.wait(
                            {task, cancel_watcher},
                            timeout=eff_wait,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if cancel_watcher in done and cancel_event.is_set():
                            if scene_cancel is not None:
                                scene_cancel.set()
                            if not task.done():
                                task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await task
                            raise asyncio.CancelledError("Caller cancelled synchronous scene wait")
                        if task not in done:
                            logger.warning(
                                "Directed scene wait timed out after %.1fs: scene_id=%s",
                                eff_wait,
                                sid,
                            )
                    finally:
                        if not cancel_watcher.done():
                            cancel_watcher.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await cancel_watcher

                await _wait_with_caller_cancel()
            else:
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=eff_wait)
                except asyncio.TimeoutError:
                    logger.warning(
                        "Directed scene wait timed out after %.1fs: scene_id=%s",
                        eff_wait,
                        sid,
                    )

        return await self.get_scene(sid)

    async def _prepare_move(
        self,
        scene: Mapping[str, Any],
        a: dict[str, Any],
        b: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        """Move initiator A to target room cleanly using source='peer_interaction'."""
        sid = str(scene["scene_id"])
        rid = str(scene["room_id"] or "")
        if not rid:
            raise AppError("ERR_SCENE_ROOM", "缺少目的地房间", status_code=409)
        if str(a["room_id"]) == rid and not a["walking"]:
            return
        if self.transit_service is None:
            raise AppError("ERR_SCENE_MOVE", "移动服务不可用，未能前往目的地", status_code=503)

        schedule_updated = False
        if self.schedule_service is not None:
            tz = await self._tz()
            now_local = datetime.now(timezone.utc).astimezone(tz)
            date_str = now_local.date().isoformat()
            bucket = (now_local.minute // 15) * 15
            slot = await self.db.fetchone(
                """
                SELECT * FROM schedule_slots
                WHERE character_id = ? AND local_date = ? AND hour = ?
                  AND start_minute <= ? AND start_minute + duration_minutes > ?
                """,
                (a["id"], date_str, now_local.hour, now_local.minute, now_local.minute),
            )
            if slot is not None:
                if slot["locked_by_user"]:
                    raise AppError("ERR_SCENE_SCHEDULE", "当前日程已被锁定，未覆盖日程", status_code=409)
                async with self.db.write_transaction() as conn:
                    res = await self.schedule_service.upsert_hour_segment(
                        conn,
                        a["id"],
                        date_str,
                        now_local.hour,
                        bucket,
                        15,
                        {
                            "room_id": rid,
                            "activity": f"前往与{b['name']}交流",
                            "detail_note": str(scene["directive"])[:500],
                            "companion_with": [b["id"]],
                            "source": "peer_interaction",
                            "status": "modified",
                            "locked_by_user": False,
                            "execution_receipt": None,
                        },
                        respect_locked=True,
                    )
                    if res.get("skipped_reason"):
                        raise AppError("ERR_SCENE_SCHEDULE", "日程冲突，未开始前往", status_code=409)
                schedule_updated = True
            else:
                logger.info(
                    "Directed scene %s: no active schedule_slot for %s; allowing direct peer_interaction walk",
                    sid,
                    a["id"],
                )

        self._check_cancel(cancel_event)
        transit_payload = await self.transit_service.start_walk(
            a["id"],
            a["room_id"],
            rid,
            target_activity=f"前往与{b['name']}交流",
            target_sleep_state=a["sleep_state"],
            target_activity_basis="confirmed",
            source="peer_interaction",
        )
        if isinstance(transit_payload, Mapping) and transit_payload.get("superseded"):
            logger.info(
                "Directed scene %s move superseded/cancelled for %s (reason=%s)",
                sid,
                a["id"],
                transit_payload.get("reason"),
            )
            raise AppError("ERR_SCENE_MOVE", "角色行程已被改道或取消，未前往目的地", status_code=409)
        if transit_payload is None:
            now_iso = utc_now_iso()
            async with self.db.write_transaction() as conn:
                await conn.execute(
                    """
                    UPDATE character_states
                    SET room_id = ?, activity_text = ?, activity_basis = 'confirmed', updated_at = ?
                    WHERE character_id = ?
                    """,
                    (rid, f"前往与{b['name']}交流", now_iso, a["id"]),
                )
            await self._broadcast(
                "character.moved",
                {
                    "character_id": a["id"],
                    "character_name": a["name"],
                    "from_room_id": a["room_id"],
                    "to_room_id": rid,
                    "final_room_id": rid,
                    "activity_text": f"前往与{b['name']}交流",
                    "sleep_state": a["sleep_state"],
                    "reason": "peer_interaction",
                    "via_walk": False,
                },
            )
        else:
            loop = asyncio.get_running_loop()
            my_walk_id = (
                str(transit_payload.get("walk_id") or "").strip()
                if isinstance(transit_payload, Mapping)
                else ""
            )
            my_owner_token = (
                str(transit_payload.get("owner_token") or "").strip()
                if isinstance(transit_payload, Mapping)
                else ""
            )
            raw_duration_ms = (
                transit_payload.get("duration_ms")
                if isinstance(transit_payload, Mapping)
                else None
            )
            try:
                duration_s = float(raw_duration_ms or 0) / 1000.0
            except (TypeError, ValueError):
                duration_s = 0.0
            if duration_s > 0.0 and math.isfinite(duration_s):
                move_wait_s = max(self._move_timeout_s, duration_s + 15.0)
            else:
                move_wait_s = self._move_timeout_s
            deadline = loop.time() + move_wait_s
            while True:
                cur_transit = self.transit_service.get_transit(a["id"])
                if not cur_transit:
                    break
                cur_wid = (
                    str(cur_transit.get("walk_id") or "").strip()
                    if isinstance(cur_transit, Mapping)
                    else ""
                )
                cur_owner = (
                    str(cur_transit.get("owner_token") or "").strip()
                    if isinstance(cur_transit, Mapping)
                    else ""
                )
                walk_replaced = bool(my_walk_id and cur_wid and cur_wid != my_walk_id)
                owner_taken_over = bool(my_owner_token and cur_owner and cur_owner != my_owner_token)
                if walk_replaced or owner_taken_over:
                    logger.info(
                        "Directed scene %s aborted move wait (taken_over=%s rerouted=%s): char=%s my_walk_id=%s cur_walk_id=%s",
                        sid,
                        owner_taken_over,
                        walk_replaced,
                        a["id"],
                        my_walk_id,
                        cur_wid,
                    )
                    raise AppError("ERR_SCENE_MOVE", "角色行程已被新安排接管或改道，停止前往", status_code=409)

                if self._closed or (cancel_event is not None and cancel_event.is_set()):
                    await self._cancel_walk_safe(
                        a["id"],
                        reason="directed_scene_cancelled",
                        expected_walk_id=my_walk_id or None,
                        expected_owner_token=my_owner_token or None,
                    )
                    raise asyncio.CancelledError("Directed scene cancelled while walking")

                status_row = await self.db.fetchone(
                    "SELECT status FROM directed_scenes WHERE scene_id = ?",
                    (sid,),
                )
                if status_row is None or str(status_row["status"]) != "running":
                    await self._cancel_walk_safe(
                        a["id"],
                        reason="directed_scene_cancelled",
                        expected_walk_id=my_walk_id or None,
                        expected_owner_token=my_owner_token or None,
                    )
                    raise AppError("ERR_SCENE_CANCELLED", "场景已取消，停止移动", status_code=409)

                if loop.time() > deadline:
                    await self._cancel_walk_safe(
                        a["id"],
                        reason="directed_scene_move_timeout",
                        expected_walk_id=my_walk_id or None,
                        expected_owner_token=my_owner_token or None,
                    )
                    raise AppError("ERR_SCENE_MOVE", "前往超时，已取消移动", status_code=409)

                if cancel_event is not None:
                    try:
                        await asyncio.wait_for(cancel_event.wait(), timeout=0.15)
                        await self._cancel_walk_safe(
                            a["id"],
                            reason="directed_scene_cancelled",
                            expected_walk_id=my_walk_id or None,
                            expected_owner_token=my_owner_token or None,
                        )
                        raise asyncio.CancelledError("Directed scene cancelled while walking")
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(0.15)

        current = await self._actor(a["id"], str(scene["world_id"]))
        if str(current["room_id"]) != rid:
            raise AppError("ERR_SCENE_MOVE", "尚未到达目的地", status_code=409)
        if schedule_updated:
            await self._broadcast("schedule.updated", {"character_id": a["id"], "source": "directed_scene"})

    async def _record_in_person_receipts(self, scene: Mapping[str, Any]) -> None:
        if str(scene["transport"]) == "phone" or self.schedule_service is None:
            return
        now_local = datetime.now(timezone.utc).astimezone(await self._tz())
        date_str, hour, bucket = now_local.date().isoformat(), now_local.hour, (now_local.minute // 15) * 15
        actors = [
            await self._actor(str(cid), str(scene["world_id"]))
            for cid in (scene["initiator_id"], scene["target_id"])
        ]
        changed: list[str] = []
        async with self.db.write_transaction() as conn:
            sleep_gate_on = await is_sleep_gate_enabled(conn)
            for actor, partner in ((actors[0], actors[1]), (actors[1], actors[0])):
                async with conn.execute(
                    "SELECT room_id, COALESCE(sleep_state, 'awake') AS sleep_state FROM character_states WHERE character_id = ?",
                    (actor["id"],),
                ) as cur:
                    live = await cur.fetchone()
                if live is None or str(live["room_id"] or "") != str(scene["room_id"] or ""):
                    continue
                if sleep_gate_on and str(live["sleep_state"]).strip().lower() == "asleep":
                    continue
                async with conn.execute(
                    """
                    SELECT * FROM schedule_slots
                    WHERE character_id = ? AND local_date = ? AND hour = ?
                      AND start_minute <= ? AND start_minute + duration_minutes > ?
                    """,
                    (actor["id"], date_str, hour, now_local.minute, now_local.minute),
                ) as cur:
                    old = await cur.fetchone()
                if old is None or old["locked_by_user"]:
                    continue
                fields = {
                    "room_id": scene["room_id"],
                    "activity": f"与{partner['name']}当面交流",
                    "detail_note": str(scene["directive"])[:400],
                    "companion_with": [partner["id"]],
                    "source": "peer_interaction",
                    "status": "completed",
                    "locked_by_user": False,
                    "execution_receipt": f"角色交流已完成：{scene['scene_id']}",
                }
                written = await self.schedule_service.upsert_hour_segment(
                    conn,
                    actor["id"],
                    date_str,
                    hour,
                    bucket,
                    15,
                    fields,
                    respect_locked=True,
                )
                if written.get("skipped_reason"):
                    continue
                now_iso = utc_now_iso()
                await conn.execute(
                    """
                    INSERT INTO schedule_revisions
                      (character_id, local_date, hour, start_minute, duration_minutes,
                       before_json, after_json, reason, trigger_type, trigger_message_id,
                       trace_id, created_at)
                    VALUES (?, ?, ?, ?, 15, ?, ?, ?, 'peer_interaction', ?, ?, ?)
                    """,
                    (
                        actor["id"],
                        date_str,
                        hour,
                        bucket,
                        json.dumps(dict(old), ensure_ascii=False),
                        json.dumps(fields, ensure_ascii=False),
                        "用户委托的角色间交流已发生",
                        scene.get("source_message_id"),
                        scene["scene_id"],
                        now_iso,
                    ),
                )
                await conn.execute(
                    "UPDATE character_states SET activity_text = ?, activity_basis = 'confirmed', updated_at = ? WHERE character_id = ?",
                    (fields["activity"], now_iso, actor["id"]),
                )
                changed.append(str(actor["id"]))

        for cid in changed:
            await self._broadcast(
                "schedule.updated",
                {"character_id": cid, "source": "directed_scene", "scene_id": scene["scene_id"]},
            )
            await self._broadcast("character.state_updated", {"character_id": cid})

    # ------------------------------------------------------------------
    # Scene execution loop (strict sleep gate + zero directive leak to B)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_turn_prompts(
        *,
        scene: Mapping[str, Any],
        speaker: Mapping[str, Any],
        partner: Mapping[str, Any],
        is_initiator: bool,
        history: list[dict[str, Any]],
        names_by_id: dict[str, str],
        turn_index: int,
        max_turns: int,
    ) -> tuple[str, str]:
        transport = str(scene["transport"])
        transport_label = _transport_human_label(transport)
        persona = str(speaker.get("persona_text") or "").strip()[:2400]
        short_bio = str(speaker.get("short_bio") or "").strip()[:400]
        self_location = _format_room_display_name(speaker.get("place_name"), speaker.get("room_name"))

        persona_lines: list[str] = [f"你正在扮演角色「{speaker['name']}」。"]
        if short_bio:
            persona_lines.append(f"简介：{short_bio}")
        if persona:
            persona_lines.append(f"人设：\n{persona}")

        if is_initiator:
            role_rule = (
                f"你受他人所托，现在通过{transport_label}与同伴「{partner['name']}」沟通。"
                "自然围绕托付的事项开口与回应，不要生硬背诵原话，也不要替对方发言。"
            )
        else:
            role_rule = (
                f"同伴「{partner['name']}」正在通过{transport_label}与你交谈。"
                "你只知道对方实际对你说过的话和自身真实状态，完全不知道对方背后受谁所托。"
                "严格按自身人设和此刻所处位置自然回应，不要替对方发言。"
            )

        system_prompt = (
            "\n".join(persona_lines)
            + "\n\n"
            + role_rule
            + "\n规则：\n"
            + "1. 严格遵守本角色人设和实时状态；手机沟通不得描写当面触碰或瞬移。\n"
            + "2. 只按本角色真实所在位置回答，不编造未发生的移动、换衣或系统动作。\n"
            + '3. 只输出严格 JSON：{"thought":"此刻真实简短的内心想法","content":"本角色自然的一句或多句回复","continue":true或false}。\n'
            + "4. 话题聊完或已得到明确答复时将 continue 设为 false；不要输出任何 XML/控制标签或角色名前缀。"
        )

        clean_history = [
            {
                "speaker": names_by_id.get(str(m.get("sender_id") or ""), str(m.get("sender_id") or "")),
                "content": str(m.get("content") or ""),
            }
            for m in history
        ]

        # Strictly concise human-readable payload (NO world_id/input_epoch/coords, NO directive for target B!)
        user_payload: dict[str, Any] = {
            "transport": transport_label,
            "self": {
                "name": speaker["name"],
                "location": self_location,
                "activity": str(speaker.get("activity_text") or ""),
            },
            "partner": {"name": partner["name"]},
            "history": clean_history,
            "turn_index": turn_index,
            "max_turns": max_turns,
        }
        if is_initiator:
            user_payload["directive"] = str(scene["directive"])

        return system_prompt, json.dumps(user_payload, ensure_ascii=False)

    async def resume_scene(
        self,
        sid: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        lock = self._locks.setdefault(sid, asyncio.Lock())
        if lock.locked():
            return

        final_status: str | None = None
        final_report_status: str | None = None

        async with lock:
            row = await self.db.fetchone("SELECT * FROM directed_scenes WHERE scene_id = ?", (sid,))
            if row is None or str(row["status"]) not in ("running", "waiting"):
                if row is not None:
                    final_status = str(row["status"])
                    final_report_status = str(row["report_status"])
                return
            scene = dict(row)
            eff_cancel = cancel_event or self._scene_cancel_events.get(sid)
            payload_meta = _parse_json_dict(scene.get("payload_json"))
            max_turns = _clamp_max_turns(payload_meta.get("max_turns", DEFAULT_MAX_TURNS))
            wake_target = bool(scene.get("wake_target")) or bool(payload_meta.get("wake_target"))

            try:
                self._check_cancel(eff_cancel)
                raw_exp = scene.get("expires_at")
                if isinstance(raw_exp, str) and raw_exp.strip() and raw_exp.strip() <= utc_now_iso():
                    await self._update(
                        sid,
                        status="failed",
                        error="委托过期，未虚构完成",
                        report_status="withheld",
                        report_reason="委托已过期",
                    )
                    final_status, final_report_status = "failed", "withheld"
                    return

                await self._source_valid(scene)
                a = await self._actor(str(scene["initiator_id"]), str(scene["world_id"]))
                b = await self._actor(str(scene["target_id"]), str(scene["world_id"]))

                # Check sleep gate BEFORE moving A and BEFORE turn 0!
                sleep_gate_on = await is_sleep_gate_enabled(self.db)
                if sleep_gate_on:
                    if a["sleep_state"] == "asleep":
                        await self._update(
                            sid,
                            status="waiting",
                            error=f"{a['name']}正在熟睡，等待醒来后继续",
                        )
                        return
                    if b["sleep_state"] == "asleep":
                        if wake_target:
                            await self._wake_character(b, room_id=str(b["room_id"] or "") or None)
                            b = await self._actor(str(b["id"]), str(scene["world_id"]))
                        else:
                            await self._update(
                                sid,
                                status="waiting",
                                error=f"{b['name']}正在熟睡，等待醒来后再联系",
                            )
                            return

                if str(scene["status"]) != "running" or scene.get("error"):
                    await self._update(sid, status="running", error="")
                    scene["status"] = "running"

                if str(scene["transport"]) == "move":
                    await self._prepare_move(scene, a, b, cancel_event=eff_cancel)

                existing_msgs = await self._messages(sid)
                for index in range(len(existing_msgs), max_turns):
                    self._check_cancel(eff_cancel)
                    await self._source_valid(scene)
                    a = await self._actor(str(scene["initiator_id"]), str(scene["world_id"]))
                    b = await self._actor(str(scene["target_id"]), str(scene["world_id"]))

                    is_initiator = index % 2 == 0
                    speaker = a if is_initiator else b
                    partner = b if is_initiator else a

                    sleep_gate_on = await is_sleep_gate_enabled(self.db)
                    if sleep_gate_on and speaker["sleep_state"] == "asleep":
                        if not is_initiator and wake_target:
                            await self._wake_character(b, room_id=str(b["room_id"] or "") or None)
                            b = await self._actor(str(b["id"]), str(scene["world_id"]))
                            speaker = b
                        else:
                            await self._update(
                                sid,
                                status="waiting",
                                error=f"{speaker['name']}正在熟睡，等待醒来后继续",
                            )
                            return

                    if str(scene["transport"]) != "phone" and (
                        str(a["room_id"]) != str(scene["room_id"])
                        or str(b["room_id"]) != str(scene["room_id"])
                        or a["walking"]
                        or b["walking"]
                    ):
                        raise AppError("ERR_SCENE_LOCATION", "当面交流地点已变化，停止过时场景", status_code=409)

                    history = await self._messages(sid)
                    names_by_id = {str(a["id"]): str(a["name"]), str(b["id"]): str(b["name"])}
                    sys_prompt, user_prompt = self._build_turn_prompts(
                        scene=scene,
                        speaker=speaker,
                        partner=partner,
                        is_initiator=is_initiator,
                        history=history,
                        names_by_id=names_by_id,
                        turn_index=index,
                        max_turns=max_turns,
                    )

                    response, extracted_thought, trace_id = await self._invoke_llm(
                        purposes=("backstage", "utility_default", "chat_main"),
                        task="directed_scene_turn",
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        character_id=str(speaker["id"]),
                        scene_id=sid,
                        temperature=0.65,
                        timeout_s=LLM_TURN_TIMEOUT_S,
                        outer_timeout_s=LLM_TURN_OUTER_TIMEOUT_S,
                        disable_thinking=False,
                        strict_json=False,
                        cancel_event=eff_cancel,
                    )

                    self._check_cancel(eff_cancel)

                    # Sanitize FIRST, then validate non-empty!
                    raw_content = response.get("content")
                    cleaned_content = _clean_model_text(raw_content) if isinstance(raw_content, str) else ""
                    if not cleaned_content or len(cleaned_content) > 3000:
                        raise AppError("ERR_SCENE_OUTPUT", "角色回复为空或过长", status_code=502)

                    raw_thought = response.get("thought")
                    thought_str = (
                        _clean_model_text(raw_thought)
                        if isinstance(raw_thought, str) and raw_thought.strip()
                        else extracted_thought
                    ) or None

                    await self._persist(
                        scene,
                        str(speaker["id"]),
                        cleaned_content,
                        trace_id,
                        thought_content=thought_str,
                        peer_name=str(partner["name"]),
                    )

                    if index >= 1 and response.get("continue") is False:
                        break

                updated_scene = await self._update(sid, status="completed", error="")
                if updated_scene is not None:
                    scene = updated_scene
                try:
                    await self._record_in_person_receipts(scene)
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "Directed scene schedule receipt failed: scene_id=%s err_type=%s",
                        sid,
                        type(exc).__name__,
                    )
                    await self._update(sid, error="对话已保存，但日程回执未能同步")

                await self._report(scene, eff_cancel)
            except asyncio.CancelledError:
                latest = await self.db.fetchone(
                    "SELECT status, report_status FROM directed_scenes WHERE scene_id = ?",
                    (sid,),
                )
                if latest is not None and str(latest["status"]) in ("running", "waiting"):
                    await asyncio.shield(
                        self._update(
                            sid,
                            status="cancelled",
                            error="交流被中断，已保留现有记录",
                            report_status="withheld",
                            report_reason="交流已取消",
                        )
                    )
                final_status, final_report_status = "cancelled", "withheld"
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Directed scene %s stopped: err_type=%s", sid, type(exc).__name__)
                latest = await self.db.fetchone(
                    "SELECT status, report_status FROM directed_scenes WHERE scene_id = ?",
                    (sid,),
                )
                if latest is not None and str(latest["status"]) not in ("cancelled", "completed"):
                    err_msg = str(getattr(exc, "message", "角色交流失败，已保留现有记录"))[:300]
                    await self._update(
                        sid,
                        status="failed",
                        error=err_msg,
                        report_status="withheld",
                        report_reason="交流未能完成",
                    )
                    final_status, final_report_status = "failed", "withheld"
                elif latest is not None:
                    final_status = str(latest["status"])
                    final_report_status = str(latest["report_status"])
            finally:
                if final_status is None:
                    latest = await self.db.fetchone(
                        "SELECT status, report_status FROM directed_scenes WHERE scene_id = ?",
                        (sid,),
                    )
                    if latest is not None:
                        final_status = str(latest["status"])
                        final_report_status = str(latest["report_status"])

        self._cleanup_scene_runtime_if_terminal(sid, final_status, final_report_status)

    # ------------------------------------------------------------------
    # Authentic persona reporting + external push gating
    # ------------------------------------------------------------------

    async def _check_external_push_gate(
        self,
        *,
        character_id: str,
        report_room_key: str,
        source_room_key: str | None,
    ) -> tuple[bool, str]:
        """Enforce proactive master toggle, character toggle, quiet hours, user DND, and active-chat check."""
        raw_cfg = await self.db.get_config(PROACTIVE_CONFIG_KEY, {})
        cfg = dict(DEFAULT_PROACTIVE_CONFIG)
        char_enabled: dict[str, bool] = {}
        if isinstance(raw_cfg, dict):
            for k, v in raw_cfg.items():
                if k == "character_enabled" and isinstance(v, dict):
                    char_enabled = {str(ck): bool(cv) for ck, cv in v.items()}
                elif k in cfg:
                    cfg[k] = v

        if not bool(cfg.get("enabled", True)):
            return False, "系统主动消息总开关已关闭"
        if not bool(char_enabled.get(character_id, True)):
            return False, "该角色主动消息开关已关闭"

        now_utc = datetime.now(timezone.utc)
        tz = await self._tz()
        local_now = now_utc.astimezone(tz)
        if is_in_quiet_hours(
            local_now,
            str(cfg.get("quiet_start") or "23:30"),
            str(cfg.get("quiet_end") or "08:00"),
        ):
            return False, "当前处于夜间静音时段"

        silence_raw = await self.db.get_config(USER_REST_SILENCE_KEY, None)
        silence_until_str: str | None = None
        if isinstance(silence_raw, dict):
            silence_until_str = silence_raw.get("until")
        elif isinstance(silence_raw, str):
            silence_until_str = silence_raw
        silence_dt = _parse_iso_utc(silence_until_str)
        if silence_dt is not None and now_utc < silence_dt:
            return False, "当前处于免打扰休息时段"

        # Active chat check: if user is currently online on Web in this exact DM (or room is busy),
        # in-app WS message.new delivers immediately without buzzing the user's phone externally.
        if self.turn_orchestrator is not None:
            busy_fn = getattr(self.turn_orchestrator, "is_room_busy", None)
            if callable(busy_fn):
                try:
                    if busy_fn(report_room_key):
                        return False, "当前正在该会话活跃聊天"
                except Exception:
                    pass

        web_online = 0
        apk_online = 0
        if self.ws_hub is not None:
            count_fn = getattr(self.ws_hub, "active_count", None)
            if callable(count_fn):
                try:
                    web_online = int(count_fn(client_type="web"))
                    apk_online = int(count_fn(client_type="android_apk"))
                except TypeError:
                    try:
                        web_online = int(count_fn("web"))
                        apk_online = int(count_fn("android_apk"))
                    except Exception:
                        pass
                except Exception:
                    pass

        if web_online > 0 and apk_online == 0 and source_room_key == report_room_key:
            return False, "网页端当前在线且位于该会话"

        return True, ""

    def _spawn_push_task(
        self,
        *,
        sid: str,
        record_id: int,
        character_id: str,
        character_name: str,
        message_id: int,
        content: str,
        room_key: str,
    ) -> asyncio.Task[Any]:
        async def _deliver() -> None:
            try:
                result = await self.push_dispatcher.dispatch(
                    record_id=record_id,
                    character_id=character_id,
                    character_name=character_name,
                    message_id=message_id,
                    content=content,
                    intent="directed_scene_report",
                    room_key=room_key,
                )
                if self._closed:
                    return
                if result.ok:
                    reason = {
                        "native_ws": "已保存到私聊，Android 推送已确认",
                        "ntfy": "已保存到私聊，并通过 ntfy 发出通知",
                        "web_only": "已保存到私聊，并通知在线网页端",
                        "in_app_only": "已保存到私聊，未启用外部推送通道",
                    }.get(str(result.delivery_channel), "已保存到私聊并发送主动通知")
                    await self._update(sid, report_status="sent", report_reason=reason)
                else:
                    ch_label = {
                        "ntfy": "ntfy 通知失败",
                        "native_ws": "Android 推送未确认",
                    }.get(str(result.delivery_channel), "主动推送失败")
                    status_match = (
                        re.search(r"ntfy HTTP ([1-5][0-9]{2})", result.error or "")
                        if result.delivery_channel == "ntfy"
                        else None
                    )
                    if status_match:
                        ch_label += f"（HTTP {status_match.group(1)}）"
                    await self._update(
                        sid,
                        report_status="failed",
                        report_reason=f"消息已保存到私聊；{ch_label}",
                    )
            except asyncio.CancelledError:
                logger.info("Directed scene external push task cancelled: scene_id=%s", sid)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Directed scene external push failed: scene_id=%s err_type=%s",
                    sid,
                    type(exc).__name__,
                )
                if not self._closed:
                    await self._finish_report_error(
                        sid,
                        record_id,
                        "消息已保存到私聊，但外部通知分发出错",
                    )

        task = asyncio.create_task(_deliver(), name=f"directed-scene-push-{sid}")
        self._push_tasks.add(task)
        task.add_done_callback(self._push_tasks.discard)
        return task

    async def flush_push_tasks(self, timeout: float = 5.0) -> None:
        """Await all in-flight external push tasks (used for graceful shutdown & deterministic tests)."""
        if not self._push_tasks:
            return
        pending = list(self._push_tasks)
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("DirectedSceneService.flush_push_tasks timed out after %.1fs", timeout)

    async def _user_witnessed_in_person_scene(self, scene: Mapping[str, Any]) -> bool:
        if str(scene["transport"]) == "phone":
            return False
        scene_room_id = str(scene.get("room_id") or "").strip()
        if not scene_room_id:
            return False

        # Check live user room right now (no double json.loads!)
        live_user_room = await self._read_user_room_id()
        if live_user_room and live_user_room == scene_room_id:
            return True

        # Check whether user was in the room during any persisted turn of this scene
        row = await self.db.fetchone(
            """
            SELECT 1 FROM timeline_messages
            WHERE json_extract(metadata_json, '$.directed_scene_id') = ?
              AND json_extract(metadata_json, '$.directed_user_present') = 1
              AND recalled_at IS NULL
            LIMIT 1
            """,
            (scene["scene_id"],),
        )
        return row is not None

    async def _load_user_profile(self) -> tuple[str, str]:
        cfg = await self.db.get_config("user_persona", {"name": "你", "description": ""})
        if isinstance(cfg, dict):
            name = str(cfg.get("name") or "").strip() or "你"
            desc = str(cfg.get("description") or "").strip()[:300]
            return name, desc
        if isinstance(cfg, str) and cfg.strip():
            return "你", cfg.strip()[:300]
        return "你", ""

    @staticmethod
    def _build_fallback_report(transport: str, target_name: str, last_target_answer: str) -> str:
        excerpt = last_target_answer[:80] + ("…" if len(last_target_answer) > 80 else "")
        if transport == "phone":
            return f"刚才给{target_name}发消息问过了，{target_name}说：「{excerpt}」"
        if transport == "move":
            return f"刚才过去找{target_name}聊过了，{target_name}说：「{excerpt}」"
        return f"刚才和{target_name}聊过了，{target_name}说：「{excerpt}」"

    async def _report(
        self,
        scene: Mapping[str, Any],
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        sid = str(scene["scene_id"])
        sender = str(scene["initiator_id"])
        record_id: int | None = None
        stage = "prepare"

        try:
            self._check_cancel(cancel_event)
            await self._source_valid(scene)

            state = await self.db.fetchone(
                "SELECT report_policy, report_message_id, report_status FROM directed_scenes WHERE scene_id = ?",
                (sid,),
            )
            if state is None:
                return
            if state["report_message_id"] is not None:
                if str(state["report_status"]) == "pending":
                    await self._update(sid, report_status="sent", report_reason="消息已保存")
                return

            policy = str(state["report_policy"] or scene.get("report_policy") or "auto").strip()
            if policy == "never":
                await self._update(
                    sid,
                    report_status="withheld",
                    report_reason="按策略无需转告",
                )
                return

            if await self._user_witnessed_in_person_scene(scene):
                await self._update(
                    sid,
                    report_status="withheld",
                    report_reason="你当时就在现场，已直接看到对话",
                )
                return

            a = await self._actor(sender, str(scene["world_id"]))
            sleep_gate_on = await is_sleep_gate_enabled(self.db)
            if sleep_gate_on and a["sleep_state"] == "asleep":
                await self._update(
                    sid,
                    report_status="pending",
                    report_reason="对方正在休息，醒来后再转告",
                )
                return

            history = await self._messages(sid)
            parties = await self.db.fetchall(
                "SELECT id, name FROM characters WHERE id IN (?, ?)",
                (sender, scene["target_id"]),
            )
            names = {str(r["id"]): str(r["name"]) for r in parties}
            target_name = names.get(str(scene["target_id"])) or "对方"

            target_replies = [
                " ".join(str(m.get("content") or "").split())
                for m in history
                if m and str(m.get("sender_id")) == str(scene["target_id"]) and str(m.get("content") or "").strip()
            ]
            if not target_replies:
                raise AppError(
                    "ERR_SCENE_REPORT_NO_ANSWER",
                    "没有可转述的对方回复，请查看交流记录",
                    status_code=409,
                )
            last_target_answer = target_replies[-1]

            user_name, user_desc = await self._load_user_profile()
            persona_text = str(a.get("persona_text") or "").strip()[:2400]
            short_bio = str(a.get("short_bio") or "").strip()[:400]
            transport = str(scene["transport"])
            transport_label = _transport_human_label(transport)

            persona_block_parts = [f"你是角色「{a['name']}」。"]
            if short_bio:
                persona_block_parts.append(f"角色简介：{short_bio}")
            if persona_text:
                persona_block_parts.append(f"角色人设：\n{persona_text}")
            if user_desc:
                persona_block_parts.append(f"你要联系的对象「{user_name}」简介：{user_desc}")

            rep_sys = (
                "\n".join(persona_block_parts)
                + f"\n\n你刚刚通过{transport_label}与同伴「{target_name}」沟通完毕。"
                f"现在请完全以「{a['name']}」的真实性格、语气和习惯，自然地向「{user_name}」转述刚才沟通过的结果。\n"
                "要求：\n"
                "1. 保持你真实的人设口吻与称呼习惯，像日常对话一样自然。\n"
                "2. 严禁出现「汇报」「小剧场」「系统」「委托」「任务」「用户」等破坏沉浸感的词。\n"
                f"3. 简明扼要，1~3 句话讲清楚「{target_name}」说了什么或目前的情况。\n"
                '只输出严格 JSON：{"content":"你要发出的自然消息"}。'
            )
            rep_prompt = json.dumps(
                {
                    "transport": transport_label,
                    "original_request": str(scene["directive"]),
                    "recipient_name": user_name,
                    "target_name": target_name,
                    "conversation": [
                        {
                            "speaker": names.get(str(m.get("sender_id") or ""), str(m.get("sender_id") or "")),
                            "content": str(m.get("content") or ""),
                        }
                        for m in history
                    ],
                },
                ensure_ascii=False,
            )

            rep_trace: str | None = None
            content = ""
            try:
                rep_res, _, rep_trace = await self._invoke_llm(
                    purposes=("backstage", "utility_default", "chat_main"),
                    task="directed_scene_report_narrate",
                    system_prompt=rep_sys,
                    user_prompt=rep_prompt,
                    character_id=sender,
                    scene_id=sid,
                    temperature=0.65,
                    timeout_s=LLM_TURN_TIMEOUT_S,
                    outer_timeout_s=LLM_TURN_OUTER_TIMEOUT_S,
                    disable_thinking=False,
                    strict_json=False,
                    cancel_event=cancel_event,
                )
                content = _clean_model_text(rep_res.get("content"))
            except asyncio.CancelledError:
                raise
            except Exception as narrate_err:  # noqa: BLE001
                logger.info(
                    "Directed scene report narration fallback for %s (%s)",
                    sid,
                    type(narrate_err).__name__,
                )

            if not content:
                content = self._build_fallback_report(transport, target_name, last_target_answer)
                rep_trace = None

            stage = "save"
            self._check_cancel(cancel_event)

            report_dm_key = f"phone:dm:{sender}"
            allow_push, push_skip_reason = await self._check_external_push_gate(
                character_id=sender,
                report_room_key=report_dm_key,
                source_room_key=scene.get("source_room_key"),
            )

            message, record_id, report_channel = await self._persist(
                scene,
                sender,
                content,
                rep_trace,
                report=True,
                allow_external_push=allow_push,
                push_skip_reason=push_skip_reason,
            )

            stage = "push"
            if (
                report_channel == "phone"
                and allow_push
                and record_id is not None
                and self.push_dispatcher is not None
                and callable(getattr(self.push_dispatcher, "dispatch", None))
            ):
                self._spawn_push_task(
                    sid=sid,
                    record_id=record_id,
                    character_id=sender,
                    character_name=names.get(sender) or str(a.get("name") or "角色"),
                    message_id=int(message["id"]),
                    content=str(message["content"]),
                    room_key=str(message["room_key"]),
                )
        except asyncio.CancelledError:
            await asyncio.shield(
                self._finish_report_error(sid, record_id, "转告投递中断，请查看发起角色的私聊或交流记录")
            )
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Directed scene %s report %s failed (%s)",
                sid,
                stage,
                getattr(exc, "code", type(exc).__name__),
            )
            reason = (
                exc.message
                if isinstance(exc, AppError)
                else {
                    "prepare": "未能读取已保存的对话，无法生成转告",
                    "save": "转告未能写入私聊，请查看交流记录",
                    "push": "转告已保存到私聊，但通知分发出错",
                }.get(stage, "转告投递失败")
            )
            await self._finish_report_error(sid, record_id, reason)

    async def _finish_report_error(self, sid: str, record_id: int | None, reason: str) -> None:
        if record_id is not None:
            await self.db.execute_write(
                """
                UPDATE proactive_records
                SET status = 'failed', error_text = ?, updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (reason, utc_now_iso(), record_id),
            )
        await self._update(sid, report_status="failed", report_reason=reason)

    # ------------------------------------------------------------------
    # Public read / cancel / cleanup APIs
    # ------------------------------------------------------------------

    async def get_scene(self, sid: str) -> dict[str, Any]:
        world = await self._world()
        row = await self.db.fetchone(
            "SELECT * FROM directed_scenes WHERE scene_id = ? AND world_id = ?",
            (sid, world),
        )
        if row is None:
            raise AppError("ERR_SCENE_NOT_FOUND", "找不到当前世界中的场景", status_code=404)
        scene = dict(row)
        enriched = (await self._enrich_public([scene]))[0]
        report_msg = (
            await self.timeline_service.get_message(int(scene["report_message_id"]))
            if scene.get("report_message_id") is not None
            else None
        )
        enriched["messages"] = await self._messages(sid)
        enriched["report_message"] = report_msg
        return enriched

    async def list_scenes(
        self,
        limit: int = 30,
        *,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        world = await self._world()
        clamped_limit = max(1, min(100, int(limit)))
        if status is not None:
            clean_status = str(status).strip()
            if clean_status not in VALID_SCENE_STATUSES:
                raise AppError(
                    "ERR_SCENE_ARGUMENT",
                    f"无效的场景状态筛选：{status}",
                    status_code=400,
                )
            rows = await self.db.fetchall(
                """
                SELECT * FROM directed_scenes
                WHERE world_id = ? AND status = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (world, clean_status, clamped_limit),
            )
        else:
            rows = await self.db.fetchall(
                """
                SELECT * FROM directed_scenes
                WHERE world_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (world, clamped_limit),
            )
        return await self._enrich_public([dict(r) for r in rows])

    async def cancel_scene(self, sid: str) -> dict[str, Any]:
        world = await self._world()
        row = await self.db.fetchone(
            "SELECT * FROM directed_scenes WHERE scene_id = ? AND world_id = ?",
            (sid, world),
        )
        if row is None:
            raise AppError("ERR_SCENE_NOT_FOUND", "找不到当前世界中的场景", status_code=404)
        if str(row["status"]) not in ("waiting", "running"):
            return await self.get_scene(sid)

        now = utc_now_iso()
        updated_row: dict[str, Any] | None = None
        async with self.db.write_transaction() as conn:
            cur = await conn.execute(
                """
                UPDATE directed_scenes
                SET status = 'cancelled',
                    report_status = 'withheld',
                    report_reason = '用户结束了场景',
                    error = '用户结束场景',
                    updated_at = ?
                WHERE scene_id = ? AND world_id = ? AND status IN ('waiting', 'running')
                """,
                (now, sid, world),
            )
            if int(cur.rowcount or 0) > 0:
                async with conn.execute(
                    "SELECT * FROM directed_scenes WHERE scene_id = ?",
                    (sid,),
                ) as sel:
                    fresh = await sel.fetchone()
                    if fresh is not None:
                        updated_row = dict(fresh)

        if updated_row is not None:
            ev = self._scene_cancel_events.get(sid)
            if ev is not None:
                ev.set()
            task = self._active_tasks.get(sid)
            cur_task = asyncio.current_task()
            if task is not None and task is not cur_task and not task.done():
                task.cancel()
            if str(updated_row["transport"]) == "move":
                await self._cancel_walk_safe(str(updated_row["initiator_id"]), reason="directed_scene_cancelled")
            await self._broadcast_scene_updated(updated_row)
            self._cleanup_scene_runtime_if_terminal(sid, "cancelled", "withheld")

        return await self.get_scene(sid)

    async def _cancel_matching_scenes(
        self,
        *,
        where_sql: str,
        params: tuple[Any, ...],
        reason: str,
    ) -> int:
        now = utc_now_iso()
        cancelled_rows: list[dict[str, Any]] = []
        async with self.db.write_transaction() as conn:
            async with conn.execute(
                f"SELECT scene_id FROM directed_scenes WHERE status IN ('waiting', 'running') AND ({where_sql})",
                params,
            ) as cur:
                matches = await cur.fetchall()
            sids = [str(r["scene_id"]) for r in matches]
            if not sids:
                return 0
            ph = ",".join("?" for _ in sids)
            await conn.execute(
                f"""
                UPDATE directed_scenes
                SET status = 'cancelled',
                    report_status = 'withheld',
                    report_reason = ?,
                    error = ?,
                    updated_at = ?
                WHERE scene_id IN ({ph}) AND status IN ('waiting', 'running')
                """,
                (reason, reason, now, *sids),
            )
            async with conn.execute(
                f"SELECT * FROM directed_scenes WHERE scene_id IN ({ph})",
                tuple(sids),
            ) as cur:
                cancelled_rows = [dict(r) for r in await cur.fetchall()]

        cur_task = asyncio.current_task()
        for row in cancelled_rows:
            sid = str(row["scene_id"])
            ev = self._scene_cancel_events.get(sid)
            if ev is not None:
                ev.set()
            task = self._active_tasks.get(sid)
            if task is not None and task is not cur_task and not task.done():
                task.cancel()
            if str(row["transport"]) == "move":
                await self._cancel_walk_safe(str(row["initiator_id"]), reason="directed_scene_cancelled")
            await self._broadcast_scene_updated(row)
            self._cleanup_scene_runtime_if_terminal(sid, "cancelled", "withheld")

        return len(cancelled_rows)

    async def cancel_scenes_for_character(
        self,
        char_id: str,
        reason: str = "角色状态变更",
    ) -> int:
        """Atomically cancel all active (waiting/running) scenes involving `char_id`."""
        cid = str(char_id or "").strip()
        if not cid:
            return 0
        return await self._cancel_matching_scenes(
            where_sql="initiator_id = ? OR target_id = ?",
            params=(cid, cid),
            reason=reason,
        )

    async def cancel_scenes_for_world(
        self,
        world_id: str,
        reason: str = "世界状态变更",
    ) -> int:
        """Atomically cancel all active (waiting/running) scenes belonging to `world_id`."""
        wid = str(world_id or "").strip()
        if not wid:
            return 0
        return await self._cancel_matching_scenes(
            where_sql="world_id = ?",
            params=(wid,),
            reason=reason,
        )

    # ------------------------------------------------------------------
    # Recovery, read-only prechecked polling, and clean shutdown
    # ------------------------------------------------------------------

    async def _can_resume_waiting_scene(self, scene: Mapping[str, Any]) -> bool:
        """Read-only readiness check preventing running<->waiting DB/WS ping-pong storms."""
        sid = str(scene["scene_id"])
        if sid in self._active_tasks:
            return False
        lock = self._locks.get(sid)
        if lock is not None and lock.locked():
            return False

        # If source message was recalled, allow resume_scene to close it cleanly.
        src_mid = scene.get("source_message_id")
        if src_mid is not None:
            src_row = await self.db.fetchone(
                "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                (src_mid,),
            )
            if src_row is None or src_row["recalled_at"] is not None:
                return True

        try:
            a = await self._actor(str(scene["initiator_id"]), str(scene["world_id"]))
            b = await self._actor(str(scene["target_id"]), str(scene["world_id"]))
        except AppError:
            # Actor disabled/removed: let resume_scene cleanly fail it.
            return True

        sleep_gate_on = await is_sleep_gate_enabled(self.db)
        payload_meta = _parse_json_dict(scene.get("payload_json"))
        wake_target = bool(scene.get("wake_target")) or bool(payload_meta.get("wake_target"))

        if sleep_gate_on:
            if a["sleep_state"] == "asleep":
                return False
            if b["sleep_state"] == "asleep" and not wake_target:
                return False

        if str(scene["transport"]) != "phone" and b["walking"]:
            return False

        return True

    async def poll_once(self) -> int:
        """Run one poll tick: batch-expire stale waiting scenes, resume only ready waiting scenes & pending reports."""
        if self._closed:
            return 0

        world = await self._world()
        now_iso = utc_now_iso()
        launched = 0

        waiting_rows = await self.db.fetchall(
            """
            SELECT * FROM directed_scenes
            WHERE status = 'waiting' AND world_id = ?
            ORDER BY created_at ASC
            """,
            (world,),
        )

        expired_sids: list[str] = []
        active_waiting: list[dict[str, Any]] = []
        for r in waiting_rows:
            item = dict(r)
            raw_exp = item.get("expires_at")
            if isinstance(raw_exp, str) and raw_exp.strip() and raw_exp.strip() <= now_iso:
                expired_sids.append(str(item["scene_id"]))
            else:
                active_waiting.append(item)

        if expired_sids:
            expired_rows: list[dict[str, Any]] = []
            async with self.db.write_transaction() as conn:
                ph = ",".join("?" for _ in expired_sids)
                await conn.execute(
                    f"""
                    UPDATE directed_scenes
                    SET status = 'failed',
                        report_status = 'withheld',
                        report_reason = '委托超时未完成',
                        error = '委托过期，未虚构完成',
                        updated_at = ?
                    WHERE scene_id IN ({ph}) AND status = 'waiting'
                    """,
                    (now_iso, *expired_sids),
                )
                async with conn.execute(
                    f"SELECT * FROM directed_scenes WHERE scene_id IN ({ph})",
                    tuple(expired_sids),
                ) as cur:
                    expired_rows = [dict(r) for r in await cur.fetchall()]
            for erow in expired_rows:
                await self._broadcast_scene_updated(erow)
                self._cleanup_scene_runtime_if_terminal(
                    str(erow["scene_id"]),
                    str(erow["status"]),
                    str(erow["report_status"]),
                )

        for item in active_waiting:
            if await self._can_resume_waiting_scene(item):
                self._launch_scene_task(str(item["scene_id"]))
                launched += 1

        # Compensate completed scenes whose report was deferred while initiator was asleep.
        pending_reports = await self.db.fetchall(
            """
            SELECT * FROM directed_scenes
            WHERE status = 'completed'
              AND report_status = 'pending'
              AND report_message_id IS NULL
              AND world_id = ?
            ORDER BY created_at ASC
            """,
            (world,),
        )
        if pending_reports:
            sleep_gate_on = await is_sleep_gate_enabled(self.db)
            for pr in pending_reports:
                sid = str(pr["scene_id"])
                if sid in self._active_tasks:
                    continue
                lock = self._locks.get(sid)
                if lock is not None and lock.locked():
                    continue
                try:
                    a = await self._actor(str(pr["initiator_id"]), world)
                except AppError:
                    continue
                if sleep_gate_on and a["sleep_state"] == "asleep":
                    continue
                self._launch_report_task(sid)
                launched += 1

        return launched

    async def recover(self, *, disable_scheduler: bool = False) -> None:
        """Recover after restart: fail interrupted running scenes, schedule orphan pending reports, start poller."""
        now_iso = utc_now_iso()
        await self.db.execute_write(
            """
            UPDATE directed_scenes
            SET status = 'failed',
                error = '服务重启中断交流，已保留现有记录',
                report_status = 'withheld',
                report_reason = '服务重启中断',
                updated_at = ?
            WHERE status = 'running'
            """,
            (now_iso,),
        )

        # Schedule async report compensation for completed scenes with pending reports.
        world = await self._world()
        orphans = await self.db.fetchall(
            """
            SELECT scene_id FROM directed_scenes
            WHERE status = 'completed'
              AND report_status = 'pending'
              AND world_id = ?
            ORDER BY created_at ASC
            """,
            (world,),
        )
        for row in orphans:
            self._launch_report_task(str(row["scene_id"]))

        if not disable_scheduler and self._worker is None and not self._closed:
            self._worker = asyncio.create_task(self._poll(), name="directed-scene-waiting")

    async def _poll(self) -> None:
        while not self._closed:
            await asyncio.sleep(self._poll_interval_s)
            if self._closed:
                break
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Directed scene poll tick failed: err_type=%s", type(exc).__name__)

    async def shutdown(self) -> None:
        """Stop poller and cancel/drain all active scene and external push tasks cleanly."""
        self._closed = True
        for ev in list(self._scene_cancel_events.values()):
            ev.set()

        tasks_to_cancel: list[asyncio.Task[Any]] = []
        if self._worker is not None and not self._worker.done():
            self._worker.cancel()
            tasks_to_cancel.append(self._worker)
        self._worker = None

        cur_task = asyncio.current_task()
        for task in list(self._active_tasks.values()):
            if task is not cur_task and not task.done():
                task.cancel()
                tasks_to_cancel.append(task)
        for task in list(self._push_tasks):
            if task is not cur_task and not task.done():
                task.cancel()
                tasks_to_cancel.append(task)

        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

        self._active_tasks.clear()
        self._push_tasks.clear()
        self._scene_cancel_events.clear()
        self._locks.clear()
