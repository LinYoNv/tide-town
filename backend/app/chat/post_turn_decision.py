"""Room-level Post-Turn bundled decision gateway (0ms TTFT, single forward pass).

Evaluates all active post-turn subdomains (schedule revision, pure-text wardrobe/gift,
auto chat image confirmation, memory curation, and semantic emotion attribution) in a
single background ``decision_default`` request after character replies are persisted.

Design guarantees:
- 0ms impact on main chat TTFT: strictly invoked from post-turn background tasks.
- Dedicated background concurrency semaphore (``asyncio.Semaphore(4)``) isolated from
  the hot-path ``air_judge`` traffic, plus bounded timeout (default ``6.0s``).
- Zero-cost early return when ``decision_client`` is absent, has no active
  ``decision_default`` route, or no subdomain question is activated.
- Strict cross-character privacy isolation: ``state`` ONLY includes recent messages
  commonly visible to EVERY character in the target set (capped at 4 messages).
- Strict recall (``recalled_at IS NULL``) and ``input_epoch`` race fences checked both
  before and after the decision call.
- Never raises to callers: timeouts and upstream errors log a clear WARNING and return
  ``None`` so downstream hooks gracefully fall back to their existing logic.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.config import AppError
from app.llm.decision_client import DecisionAnswer, DecisionQuestion
from app.prompt.composer import (
    check_msg_world_ownership,
    extract_msg_authoritative_room_id,
    extract_msg_directed_scene_ids,
    filter_messages_by_active_world,
    is_ordinary_shared_phone_message,
    load_directed_scene_world_map,
    load_room_world_map,
    resolve_active_world_context,
)
from app.world.state_service import classify_emotion_target

logger = logging.getLogger(__name__)

POST_TURN_DECISION_MAX_CONCURRENCY: int = 4
DEFAULT_POST_TURN_DECISION_TIMEOUT_S: float = 6.0
POST_TURN_MAX_RECENT_MESSAGES: int = 4
POST_TURN_MAX_WARDROBE_CHOICES: int = 20

# Decision thresholds calibrated for high recall on schedule/wardrobe and low false-positive on image/curation.
POST_TURN_SCHEDULE_REVISE_THRESHOLD: float = 0.42
POST_TURN_SCHEDULE_OUTFIT_THRESHOLD: float = 0.50
POST_TURN_WARDROBE_CHANGE_THRESHOLD: float = 0.45
POST_TURN_WARDROBE_GIFT_THRESHOLD: float = 0.50
POST_TURN_WARDROBE_PLAIN_SWITCH_THRESHOLD: float = 0.70
POST_TURN_IMAGE_GEN_THRESHOLD: float = 0.55
POST_TURN_CURATION_THRESHOLD: float = 0.60

POST_TURN_STATUS_OK: str = "ok"
POST_TURN_STATUS_UNCONFIGURED: str = "unconfigured"
POST_TURN_STATUS_UPSTREAM_FAILED: str = "upstream_failed"
POST_TURN_STATUS_STALE_OR_RECALLED: str = "stale_or_recalled"

VALID_SCHEDULE_TIMINGS: frozenset[str] = frozenset({"none", "immediate", "future", "both"})
VALID_IMAGE_MODES: frozenset[str] = frozenset({"selfie", "scene"})
VALID_CURATION_KINDS: frozenset[str] = frozenset(
    {"none", "correct_or_flip", "set_taboo", "explicit_pin"}
)
VALID_EMOTION_CATEGORIES: frozenset[str] = frozenset(
    {
        "neutral",
        "third_party_vent",
        "user_self_deprecation",
        "apology",
        "user_care",
        "direct_to_char_negative",
        "direct_to_char_positive",
        "playful_teasing",
    }
)
VALID_EMOTION_INTENSITIES: frozenset[str] = frozenset({"mild", "moderate", "strong"})

_ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DECISION_ROUTE_UNCONFIGURED_CODES: frozenset[str] = frozenset(
    {"ERR_DECISION_ROUTE_UNCONFIGURED", "ERR_PROTOCOL_PURPOSE_MISMATCH"}
)
_CATEGORY_ZH: dict[str, str] = {
    "outdoor": "外出装",
    "homewear": "居家服",
    "sleepwear": "睡衣",
    "formal": "礼服",
    "special": "特别装",
    "accessory": "配饰",
}

# Dedicated background semaphore so post-turn decisions never starve hot-path air_judge calls.
_POST_TURN_SEMAPHORE: asyncio.Semaphore = asyncio.Semaphore(POST_TURN_DECISION_MAX_CONCURRENCY)


# ---------------------------------------------------------------------------
# Authoritative Wave 2 Verdicts & Bundle Dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PostTurnScheduleVerdict:
    should_revise_schedule: bool
    revision_timing: str  # "none" | "immediate" | "future" | "both"
    should_revise_outfit: bool
    noul_schedule: float | None = None
    noul_outfit: float | None = None
    trace_id: str | None = None


@dataclass(slots=True)
class PostTurnWardrobeVerdict:
    has_outfit_change: bool
    has_text_gift: bool
    matched_item_id: str | None = None
    matched_confidence: float | None = None
    is_plain_switch: bool = False
    noul_change: float | None = None
    noul_gift: float | None = None
    trace_id: str | None = None
    outfit_snapshots: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass(slots=True)
class PostTurnImageVerdict:
    should_generate: bool
    image_mode: str | None = None  # "selfie" | "scene"
    target_char_id: str | None = None  # char_id | "group_scene" | None
    noul_generate: float | None = None
    trace_id: str | None = None


@dataclass(slots=True)
class PostTurnCurationVerdict:
    needs_curation: bool
    curation_kind: str  # "none" | "correct_or_flip" | "set_taboo" | "explicit_pin"
    noul_curate: float | None = None
    trace_id: str | None = None


@dataclass(slots=True)
class PostTurnEmotionVerdict:
    category: str  # "neutral" | "third_party_vent" | "user_self_deprecation" | "apology" | "user_care" | "direct_to_char_negative" | "direct_to_char_positive" | "playful_teasing"
    intensity: str = "moderate"  # "mild" | "moderate" | "strong"
    trace_id: str | None = None


@dataclass(slots=True)
class PostTurnDecisionBundle:
    trace_id: str | None = None
    schedule_by_char: dict[str, PostTurnScheduleVerdict] = field(default_factory=dict)
    wardrobe: PostTurnWardrobeVerdict | None = None
    image: PostTurnImageVerdict | None = None
    curation: PostTurnCurationVerdict | None = None
    emotion_by_char: dict[str, PostTurnEmotionVerdict] = field(default_factory=dict)
    status: str = POST_TURN_STATUS_OK
    aborted_stale: bool = False


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _dedupe_ids(items: Sequence[str] | None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items or ():
        cid = str(raw or "").strip()
        if cid and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _compact_text(text: Any, max_chars: int) -> str:
    collapsed = " ".join(str(text or "").split()).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max(1, max_chars - 1)].rstrip() + "…"


def _parse_visible_ids(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple, set)):
        return [str(v).strip() for v in raw if str(v or "").strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v or "").strip()]
        except (TypeError, ValueError):
            return None
    return None


async def has_active_decision_route_safe(
    decision_client: Any,
    purpose: str = "decision_default",
) -> bool:
    """Safely check whether ``decision_client`` has an active decision route (0ms when None)."""
    if decision_client is None:
        return False
    if not callable(getattr(decision_client, "decide", None)):
        return False

    has_fn = getattr(decision_client, "has_active_decision_route", None)
    if callable(has_fn):
        try:
            res = has_fn(purpose)
            if inspect.isawaitable(res):
                res = await res
            return bool(res)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Decision route active check failed via has_active_decision_route(%s) err_type=%s",
                purpose,
                type(exc).__name__,
            )
            return False

    resolve_fn = getattr(decision_client, "resolve_decision_route", None)
    if callable(resolve_fn):
        try:
            resolved = resolve_fn(purpose)
            if inspect.isawaitable(resolved):
                resolved = await resolved
        except AppError as exc:
            if exc.code not in _DECISION_ROUTE_UNCONFIGURED_CODES:
                logger.warning(
                    "Decision route resolution failed via resolve_decision_route(%s) code=%s err_type=%s",
                    purpose,
                    exc.code,
                    type(exc).__name__,
                )
            return False
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Decision route resolution failed via resolve_decision_route(%s) err_type=%s",
                purpose,
                type(exc).__name__,
            )
            return False
        if resolved is None:
            return False
        if isinstance(resolved, Mapping) and resolved.get("enabled") is False:
            return False
        return True

    # Minimal duck-typed test mock exposing decide() without route-inspection helpers.
    return True


def _filter_common_visible_messages(
    messages: Sequence[dict[str, Any]] | None,
    target_char_ids: list[str],
    *,
    exclude_message_id: int | None = None,
    limit: int | None = POST_TURN_MAX_RECENT_MESSAGES,
) -> list[dict[str, Any]]:
    """Enforce recalled_at IS NULL and strict common-visibility intersection across target_char_ids."""
    if not messages:
        return []
    safe_limit = (
        max(1, min(int(limit), POST_TURN_MAX_RECENT_MESSAGES))
        if limit is not None
        else None
    )
    required = _dedupe_ids(target_char_ids)
    kept: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("recalled_at") is not None:
            continue
        msg_id = msg.get("id")
        if exclude_message_id is not None and msg_id is not None:
            try:
                if int(msg_id) == int(exclude_message_id):
                    continue
            except (TypeError, ValueError):
                pass
        raw_vis = (
            msg.get("visible_char_ids")
            if "visible_char_ids" in msg
            else msg.get("visible_char_ids_json")
        )
        parsed_vis = _parse_visible_ids(raw_vis)
        if required:
            if parsed_vis is None:
                if len(required) >= 2:
                    logger.warning(
                        "Filtered message id=%s missing visible_char_ids from multi-character "
                        "post-turn decision state (fail-closed, required=%s)",
                        msg_id,
                        required,
                    )
                    continue
            else:
                vis_set = set(parsed_vis)
                if not all(cid in vis_set for cid in required):
                    logger.warning(
                        "Filtered non-shared message id=%s from post-turn decision state "
                        "(required=%s actual=%s)",
                        msg_id,
                        required,
                        sorted(vis_set),
                    )
                    continue
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        kept.append(msg)
    return kept[-safe_limit:] if safe_limit is not None else kept


async def _load_common_visible_recent_messages(
    db: Any,
    *,
    room_key: str,
    target_char_ids: list[str],
    exclude_message_id: int | None = None,
    limit: int = POST_TURN_MAX_RECENT_MESSAGES,
) -> list[dict[str, Any]]:
    """Load up to 4 non-recalled active-world recent messages commonly visible to EVERY character in target_char_ids."""
    clean_targets = _dedupe_ids(target_char_ids)
    if db is None or not room_key or not clean_targets:
        return []
    safe_limit = max(1, min(int(limit), POST_TURN_MAX_RECENT_MESSAGES))
    base_conditions = ["tm.room_key = ?", "tm.recalled_at IS NULL"]
    base_params: list[Any] = [room_key]
    if exclude_message_id is not None:
        base_conditions.append("tm.id != ?")
        base_params.append(int(exclude_message_id))
    for cid in clean_targets:
        base_conditions.append(
            "EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?)"
        )
        base_params.append(cid)

    active_world_id, active_world_created_at = await resolve_active_world_context(db)
    page_size = max(16, safe_limit * 4)
    cursor_before_seq: int | None = None
    out_desc: list[dict[str, Any]] = []

    while True:
        page_conditions = list(base_conditions)
        page_params = list(base_params)
        if cursor_before_seq is not None:
            page_conditions.append("tm.seq < ?")
            page_params.append(cursor_before_seq)
        page_params.append(page_size)

        try:
            rows = await db.fetchall(
                f"""
                SELECT tm.id, tm.seq, tm.channel, tm.room_id, tm.room_key,
                       tm.sender_type, tm.sender_id,
                       tm.visible_char_ids_json, tm.content, tm.metadata_json,
                       c.name AS sender_name
                FROM timeline_messages tm
                LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
                WHERE {" AND ".join(page_conditions)}
                ORDER BY tm.seq DESC
                LIMIT ?
                """,
                page_params,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed loading common-visible recent messages for post-turn decision (room_key=%s err_type=%s)",
                room_key,
                type(exc).__name__,
            )
            return []

        if not rows:
            break

        room_ids: set[str] = set()
        scene_ids: set[str] = set()
        if active_world_id:
            for row in rows:
                row_probe = {
                    "channel": row["channel"],
                    "room_id": row["room_id"],
                    "room_key": row["room_key"],
                    "metadata_json": row["metadata_json"],
                }
                if not is_ordinary_shared_phone_message(row_probe, authoritative_db=True):
                    rid = extract_msg_authoritative_room_id(row_probe)
                    if rid:
                        room_ids.add(rid)
                sids, _ = extract_msg_directed_scene_ids(row_probe, authoritative_db=True)
                scene_ids.update(sids)

        room_world_map = await load_room_world_map(db, room_ids) if room_ids else {}
        scene_world_map = (
            await load_directed_scene_world_map(db, scene_ids) if scene_ids else {}
        )

        for row in rows:
            row_vis = set(_parse_visible_ids(row["visible_char_ids_json"]) or ())
            if not all(cid in row_vis for cid in clean_targets):
                logger.warning(
                    "Filtered DB message id=%s failing post-turn common visibility check "
                    "(required=%s actual=%s)",
                    row["id"],
                    clean_targets,
                    sorted(row_vis),
                )
                continue
            if active_world_id:
                row_dict = {
                    "id": int(row["id"]),
                    "channel": row["channel"],
                    "room_id": row["room_id"],
                    "room_key": row["room_key"],
                    "metadata_json": row["metadata_json"],
                }
                ok_world, world_reason = check_msg_world_ownership(
                    row_dict,
                    target_world_id=active_world_id,
                    target_world_created_at=active_world_created_at,
                    room_world_map=room_world_map,
                    scene_world_map=scene_world_map,
                    authoritative_db=True,
                )
                if not ok_world:
                    logger.info(
                        "Filtered cross-world/orphan DB message id=%s seq=%s from post-turn decision context "
                        "(room_key=%s active_world_id=%s reason=%s)",
                        row["id"],
                        row["seq"],
                        room_key,
                        active_world_id,
                        world_reason,
                    )
                    continue
            content = str(row["content"] or "")
            if not content.strip():
                continue
            out_desc.append(
                {
                    "id": int(row["id"]),
                    "seq": int(row["seq"]),
                    "channel": str(row["channel"] or ""),
                    "room_id": row["room_id"],
                    "room_key": str(row["room_key"] or room_key),
                    "sender_type": str(row["sender_type"] or ""),
                    "sender_id": str(row["sender_id"] or ""),
                    "sender_name": str(row["sender_name"] or ""),
                    "visible_char_ids": sorted(row_vis),
                    "content": content,
                    "metadata_json": row["metadata_json"],
                }
            )
            if len(out_desc) >= safe_limit:
                break

        if len(out_desc) >= safe_limit or len(rows) < page_size:
            break
        oldest_seq = int(rows[-1]["seq"])
        if cursor_before_seq is not None and oldest_seq >= cursor_before_seq:
            break
        cursor_before_seq = oldest_seq

    return list(reversed(out_desc))[-safe_limit:]


async def _check_recall_and_epoch_fences(
    db: Any,
    *,
    trigger_message_id: int | None,
    expected_epochs: Mapping[str, int] | None,
    room_key: str,
    stage: str,
) -> str:
    """Verify neither message recall nor character input_epoch advancement invalidated this turn.

    Returns ``"ok"``, ``"stale_or_recalled"``, or ``"error"``.
    """
    if db is None:
        return "ok"

    if trigger_message_id is not None:
        try:
            row = await db.fetchone(
                "SELECT recalled_at FROM timeline_messages WHERE id = ?",
                (int(trigger_message_id),),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Post-turn decision recall fence check failed (%s, room_key=%s trigger_msg=%s err_type=%s)",
                stage,
                room_key,
                trigger_message_id,
                type(exc).__name__,
            )
            return "error"
        if row is None or row["recalled_at"] is not None:
            logger.info(
                "Post-turn decision aborted (%s): trigger_message_id=%s recalled/missing (room_key=%s)",
                stage,
                trigger_message_id,
                room_key,
            )
            return "stale_or_recalled"

    if expected_epochs:
        clean_epochs: dict[str, int] = {}
        for raw_cid, raw_ep in expected_epochs.items():
            cid = str(raw_cid or "").strip()
            if cid and raw_ep is not None:
                clean_epochs[cid] = int(raw_ep)
        if clean_epochs:
            char_ids = list(clean_epochs.keys())
            placeholders = ",".join("?" for _ in char_ids)
            try:
                rows = await db.fetchall(
                    f"SELECT character_id, input_epoch FROM character_states WHERE character_id IN ({placeholders})",
                    char_ids,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Post-turn decision input_epoch fence check failed (%s, room_key=%s err_type=%s)",
                    stage,
                    room_key,
                    type(exc).__name__,
                )
                return "error"
            current_epochs = {str(r["character_id"]): int(r["input_epoch"]) for r in rows}
            for cid, exp_ep in clean_epochs.items():
                cur_ep = current_epochs.get(cid, 0)
                if cur_ep != exp_ep:
                    logger.info(
                        "Post-turn decision aborted (%s): stale input_epoch for char=%s "
                        "expected=%d current=%d (room_key=%s)",
                        stage,
                        cid,
                        exp_ep,
                        cur_ep,
                        room_key,
                    )
                    return "stale_or_recalled"

    return "ok"


def _validate_ascii_questions(questions: Mapping[str, DecisionQuestion]) -> None:
    for qid, q in questions.items():
        if not _ASCII_KEY_RE.fullmatch(qid):
            raise ValueError(f"Post-turn decision question key is not valid ASCII: {qid!r}")
        if isinstance(q.criteria, Mapping):
            for opt_key in q.criteria.keys():
                if not _ASCII_KEY_RE.fullmatch(str(opt_key)):
                    raise ValueError(
                        f"Post-turn decision choice key {opt_key!r} for question {qid!r} is not valid ASCII"
                    )


def _extract_answer_fields(raw_ans: Any) -> tuple[float | None, str | None, dict[str, float] | None, float | None]:
    """Normalize a ``DecisionAnswer`` or dict answer into ``(noul, choice, probabilities, confidence)``."""
    if raw_ans is None:
        return None, None, None, None
    if isinstance(raw_ans, DecisionAnswer):
        noul = raw_ans.noul
        choice = raw_ans.choice
        probs = raw_ans.probabilities if isinstance(raw_ans.probabilities, dict) else None
        conf = raw_ans.confidence
        return noul, choice, probs, conf
    if isinstance(raw_ans, Mapping):
        raw_noul = raw_ans.get("noul")
        noul = float(raw_noul) if isinstance(raw_noul, (int, float)) and not isinstance(raw_noul, bool) else None
        raw_choice = raw_ans.get("choice")
        choice = str(raw_choice).strip() if raw_choice is not None else None
        raw_probs = raw_ans.get("probabilities")
        probs = (
            {str(k): float(v) for k, v in raw_probs.items() if isinstance(v, (int, float))}
            if isinstance(raw_probs, Mapping)
            else None
        )
        raw_conf = raw_ans.get("confidence")
        conf = float(raw_conf) if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool) else None
        return noul, choice, probs, conf
    return (
        getattr(raw_ans, "noul", None),
        getattr(raw_ans, "choice", None),
        getattr(raw_ans, "probabilities", None) if isinstance(getattr(raw_ans, "probabilities", None), dict) else None,
        getattr(raw_ans, "confidence", None),
    )


def _resolve_choice_confidence(
    choice: str | None,
    probabilities: dict[str, float] | None,
    confidence: float | None,
) -> float | None:
    if choice and isinstance(probabilities, dict):
        prob = probabilities.get(choice)
        if isinstance(prob, (int, float)) and not isinstance(prob, bool):
            return max(0.0, min(1.0, float(prob)))
    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        return max(0.0, min(1.0, float(confidence)))
    return None


def _build_compact_post_turn_state(
    *,
    room_key: str,
    channel: str,
    user_text: str,
    reply_items: list[dict[str, Any]],
    recent_messages: list[dict[str, Any]],
    char_names: dict[str, str],
    target_char_ids: list[str],
    wardrobe_option_lines: list[str],
) -> str:
    channel_label = "手机消息" if channel == "phone" or room_key.startswith("phone:") else "当面房间对话"
    lines: list[str] = [
        f"【对话通道】{channel_label}（{room_key or 'unknown'}）",
    ]
    if target_char_ids:
        roster = "、".join(f"{char_names.get(cid) or cid}" for cid in target_char_ids)
        lines.append(f"【本轮涉及角色】{roster}")

    if recent_messages:
        lines.append("【近期共同可见对话（最多4条）】")
        for msg in recent_messages[-POST_TURN_MAX_RECENT_MESSAGES:]:
            stype = str(msg.get("sender_type") or "").strip().lower()
            if stype == "user":
                speaker = "用户"
            else:
                sid = str(msg.get("sender_id") or "").strip()
                speaker = str(msg.get("sender_name") or char_names.get(sid) or sid or "角色")
            lines.append(f"- {speaker}: {_compact_text(msg.get('content'), 160)}")

    lines.append(f"【本轮用户发言】\n{_compact_text(user_text, 500) or '（无文本）'}")

    if reply_items:
        lines.append("【本轮角色回复】")
        for item in reply_items:
            cid = str(item.get("character_id") or "").strip()
            cname = str(item.get("character_name") or char_names.get(cid) or cid)
            lines.append(f"- {cname}: {_compact_text(item.get('content'), 320)}")

    if wardrobe_option_lines:
        lines.append("【单角色可用衣橱条目（不含配饰）】")
        lines.extend(wardrobe_option_lines)

    return "\n".join(lines)


def _build_schedule_decision_questions(
    idx: int,
    cname: str,
    *,
    has_pending_promise: bool,
) -> dict[str, DecisionQuestion]:
    if has_pending_promise:
        rev_instructions = (
            f"结合本轮对话与角色「{cname}」的回复，判断「{cname}」是否确实需要修改日程、移动去向或登记/取消/变更未来约定提醒"
            "（满足以下任一情形即应给高分：① 存在明确的答应前往、改期、提前/推迟或行程变化，"
            "或当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝；"
            "② 用户提出在稍后或某事完成后由角色主动发消息叫/喊/提醒自己"
            "（例如「煮好饭发消息叫我下楼」「半小时后提醒我吃药」「9点喊我看电视」），"
            "且角色已答应，即使暂不立刻换房间，也必须判定为需要修订日程/登记未来安排；"
            f"③ 该角色「{cname}」当前存在待履行的提醒约定，若用户明确要求取消/不用再叫或改期，"
            "也必须判定为需要修订（高分），以便及时撤销或更新旧提醒。"
            "若只是随口闲聊、提起过去去过的地方、撒娇赖着不走、角色明确拒绝或未涉及行程与既有提醒变更，应给低分）。"
        )
        timing_instructions = (
            f"若角色「{cname}」需要修改日程、移动去向或登记/取消/变更稍后主动发消息叫/提醒用户的未来约定，"
            "变动的时间范围属于哪一类？（注意：① 当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝时，"
            "属于 immediate，绝不可误判为 none（若同时伴随未来安排或提醒则选 both）；"
            "② 若角色已答应稍后或某事完成后发消息叫/提醒用户，"
            "即使暂不立刻换房间，也不要选 none，应选 future 或 both；"
            f"③ 该角色「{cname}」当前存在待履行的提醒约定，若用户明确要求取消/不用再叫或改期，"
            "也必须判定为需要修订，不要选 none，应选 future，若同时伴随当前立刻换房或行动则选 both）"
        )
        timing_criteria = {
            "none": "无需修改日程、地点或变更/取消既有提醒约定（纯闲聊/过去回忆/口头玩笑/撒娇赖着不走/未确认）",
            "immediate": (
                "仅需立刻改变当前时段活动、马上前往新房间，"
                "或当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝"
            ),
            "future": (
                "仅需安排或修改稍后/今晚/明天等未来时段，或登记/取消/改期稍后主动发消息叫或提醒用户的未来约定"
                "（含用户取消或不用再叫既有待履行提醒，当前暂不立刻换房间）"
            ),
            "both": (
                "同时涉及当前立刻变动（如立刻开始做事、换房或同房同行前往另一房间）以及后续未来时段安排或登记/取消/改期稍后提醒约定"
            ),
        }
    else:
        rev_instructions = (
            f"结合本轮对话与角色「{cname}」的回复，判断「{cname}」是否确实需要修改日程、移动去向或登记未来约定提醒"
            "（满足以下任一情形即应给高分：① 存在明确的答应前往、改期、提前/推迟或行程变化，"
            "或当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝；"
            "② 用户提出在稍后或某事完成后由角色主动发消息叫/喊/提醒自己"
            "（例如「煮好饭发消息叫我下楼」「半小时后提醒我吃药」「9点喊我看电视」），"
            "且角色已答应，即使暂不立刻换房间，也必须判定为需要修订日程/登记未来安排。"
            "若只是随口闲聊、提起过去去过的地方、撒娇赖着不走、用户明确拒绝提醒或角色尚未答应/拒绝同行，应给低分）。"
        )
        timing_instructions = (
            f"若角色「{cname}」需要修改日程、移动去向或登记稍后主动发消息叫/提醒用户的未来约定，"
            "变动的时间范围属于哪一类？（注意：① 当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝时，"
            "属于 immediate，绝不可误判为 none（若同时伴随未来安排或提醒则选 both）；"
            "② 若角色已答应稍后或某事完成后发消息叫/提醒用户，"
            "即使暂不立刻换房间，也不要选 none，应选 future 或 both）"
        )
        timing_criteria = {
            "none": "无需修改日程、地点或未来提醒约定（纯闲聊/过去回忆/口头玩笑/撒娇赖着不走/未答应/明确拒绝提醒）",
            "immediate": (
                "仅需立刻改变当前时段活动、马上前往新房间，"
                "或当面同房聊中用户正带着/抱着/牵着/拉着角色此刻一同前往另一房间且角色未拒绝"
            ),
            "future": (
                "仅需安排或修改稍后/今晚/明天等未来时段，或登记稍后/某事完成后主动发消息叫/提醒用户的未来约定"
                "（当前暂不立刻换房间）"
            ),
            "both": (
                "同时涉及当前立刻变动（如立刻开始做事、换房或同房同行前往另一房间）以及后续未来时段安排或稍后主动发消息叫/提醒用户的约定"
            ),
        }

    return {
        f"sched_rev_{idx}": DecisionQuestion(
            type="noul",
            instructions=rev_instructions,
        ),
        f"sched_timing_{idx}": DecisionQuestion(
            type="choice",
            instructions=timing_instructions,
            criteria=timing_criteria,
        ),
        f"sched_outfit_{idx}": DecisionQuestion(
            type="noul",
            instructions=(
                f"判断本轮对话是否明确约定修改角色「{cname}」在日程上的每日穿搭计划"
                "（非顺口夸赞衣服或讨论天气）。"
            ),
        ),
    }


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


async def evaluate_post_turn_decisions(
    decision_client: Any,
    *,
    db: Any = None,
    room_key: str = "",
    channel: str = "",
    user_text: str = "",
    reply_items: Sequence[dict[str, Any]] | None = None,
    recent_messages: Sequence[dict[str, Any]] | None = None,
    target_char_ids: Sequence[str] | None = None,
    char_names: Mapping[str, str] | None = None,
    schedule_candidate_char_ids: Sequence[str] | None = None,
    pending_promise_char_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
    check_wardrobe_text: bool = False,
    single_char_wardrobe_items: Sequence[dict[str, Any]] | None = None,
    check_image: bool = False,
    image_enabled: bool = False,
    check_curation: bool = False,
    emotion_candidate_char_ids: Sequence[str] | None = None,
    trigger_message_id: int | None = None,
    expected_epochs: Mapping[str, int] | None = None,
    timeout_s: float | None = None,
) -> PostTurnDecisionBundle | None:
    """Evaluate all active post-turn subdomains in ONE background decision forward pass.

    Returns:
    - ``PostTurnDecisionBundle(status="ok", aborted_stale=False, ...)`` on success;
    - ``PostTurnDecisionBundle(status="stale_or_recalled", aborted_stale=True)`` when a pre-call
      or post-call recall / ``input_epoch`` fence trips so callers abort the entire stale fan-out
      rather than mistaking it for an upstream failure;
    - ``None`` when unconfigured, when no subdomain question is activated, or when an upstream
      timeout/error occurs (allowing callers to seamlessly fall back to native hook logic).
    """
    if decision_client is None:
        return None
    if not await has_active_decision_route_safe(decision_client, "decision_default"):
        return None

    clean_replies: list[dict[str, Any]] = []
    for item in reply_items or ():
        if not isinstance(item, dict):
            continue
        if item.get("recalled_at") is not None:
            continue
        cid = str(item.get("character_id") or item.get("sender_id") or "").strip()
        content = str(item.get("content") or "").strip()
        if cid and content:
            clean_replies.append(
                {
                    "character_id": cid,
                    "character_name": str(item.get("character_name") or ""),
                    "content": content,
                }
            )

    name_map: dict[str, str] = {
        str(k).strip(): str(v).strip()
        for k, v in (char_names or {}).items()
        if str(k or "").strip()
    }
    for item in clean_replies:
        if item["character_id"] and item["character_name"] and item["character_id"] not in name_map:
            name_map[item["character_id"]] = item["character_name"]

    sched_chars = _dedupe_ids(schedule_candidate_char_ids)
    pending_promise_chars: frozenset[str] = frozenset(
        cid
        for raw in (pending_promise_char_ids or ())
        if (cid := str(raw or "").strip())
    )
    raw_emo_chars = _dedupe_ids(emotion_candidate_char_ids)
    # Defense-in-depth: 0ms code_or_error protection is NEVER overridden by semantic emotion classification.
    is_code_or_error = bool(
        user_text.strip() and classify_emotion_target(user_text).category == "code_or_error"
    )
    emo_chars = [] if is_code_or_error else raw_emo_chars

    eff_wardrobe = bool(check_wardrobe_text)
    eff_image = bool(check_image and image_enabled)
    eff_curation = bool(check_curation)

    all_target_chars = _dedupe_ids(
        [
            *(target_char_ids or ()),
            *sched_chars,
            *emo_chars,
            *(r["character_id"] for r in clean_replies),
        ]
    )

    # Assemble questions strictly on demand (zero questions for inactive subdomains).
    questions: dict[str, DecisionQuestion] = {}
    active_subdomains: list[str] = []

    # 1. Schedule revision subdomain
    sched_key_map: list[tuple[int, str]] = []
    active_pending_promise_chars: list[str] = []
    if sched_chars:
        active_subdomains.append("schedule")
        for idx, cid in enumerate(sched_chars):
            cname = name_map.get(cid) or cid
            has_pending = cid in pending_promise_chars
            if has_pending:
                active_pending_promise_chars.append(cid)
            sched_key_map.append((idx, cid))
            questions.update(
                _build_schedule_decision_questions(
                    idx,
                    cname,
                    has_pending_promise=has_pending,
                )
            )

    # 2. Pure-text wardrobe / gift subdomain
    wardrobe_key_to_item_id: dict[str, str] = {}
    wardrobe_option_lines: list[str] = []
    if eff_wardrobe:
        active_subdomains.append("wardrobe_text")
        questions["outfit_change"] = DecisionQuestion(
            type="noul",
            instructions=(
                "判断本轮纯文本对话中，角色是否**确实已经当下换装、穿脱外套/鞋袜、增减配饰或衣物状态发生真实变化**"
                "（若只是夸衣服好看、讨论穿衣风格、约定以后买/明天穿，必须给低分）。"
            ),
        )
        questions["text_gift"] = DecisionQuestion(
            type="noul",
            instructions=(
                "判断用户在本轮纯文本对话中，是否明确赠送或买了一件新的真实服饰/配饰给角色收入衣橱"
                "（非讨论已有衣物或开玩笑）。"
            ),
        )
        # Single-character compact wardrobe match for 0-LLM plain switch fast path.
        if len(all_target_chars) <= 1 and single_char_wardrobe_items:
            criteria_items: dict[str, str] = {}
            for raw_item in single_char_wardrobe_items:
                if len(wardrobe_key_to_item_id) >= POST_TURN_MAX_WARDROBE_CHOICES:
                    break
                if not isinstance(raw_item, dict):
                    continue
                if raw_item.get("archived"):
                    continue
                category = str(raw_item.get("category") or "").strip().lower()
                if category == "accessory":
                    continue
                item_id = str(raw_item.get("id") or "").strip()
                item_name = str(raw_item.get("name") or "").strip()
                if not item_id or not item_name:
                    continue
                opt_key = f"w{len(wardrobe_key_to_item_id)}"
                wardrobe_key_to_item_id[opt_key] = item_id
                cat_label = _CATEGORY_ZH.get(category, category or "服饰")
                short_desc = _compact_text(raw_item.get("description") or "", 48)
                label = f"{item_name}（{cat_label}）"
                if short_desc:
                    label = f"{label}：{short_desc}"
                criteria_items[opt_key] = label
                wardrobe_option_lines.append(f"- {opt_key}: {label}")
            if wardrobe_key_to_item_id:
                criteria_items["none"] = "未换装、属于衣橱外新穿搭、或仅微调配饰/局部穿脱"
                questions["matched_item"] = DecisionQuestion(
                    type="choice",
                    instructions=(
                        "如果角色确实换上了衣橱目录中已有的一套主服饰，选择最精确对应的条目键；"
                        "若未换装、穿的是新衣服或无法确定，选择 none。"
                    ),
                    criteria=criteria_items,
                )
                questions["is_plain_switch"] = DecisionQuestion(
                    type="noul",
                    instructions=(
                        "如果角色换上了 matched_item 对应的已有衣橱整套服饰，判断是否属于**单纯整套换装**"
                        "（即没有额外增减特殊配饰、没有披外套/脱鞋等局部混搭，也没有微湿/凌乱等特殊衣物状态备注）。"
                    ),
                )

    # 3. Auto chat image confirmation subdomain (STRICTLY only when image_enabled=True)
    image_target_key_to_cid: dict[str, str] = {}
    if eff_image:
        active_subdomains.append("image")
        questions["img_gen"] = DecisionQuestion(
            type="noul",
            instructions=(
                "判断用户本轮是否**真心希望立刻看到角色发一张自拍/照片或生成一幅当前场景配图**"
                "（若用户明确拒绝如「别发自拍/不用画/别拍照」、只是抽象讨论拍照话题、或日常修辞如「拍拍头/拍马屁」，必须给极低分）。"
            ),
        )
        questions["img_mode"] = DecisionQuestion(
            type="choice",
            instructions="若需要生成图片，画面模式更符合自拍还是场景图？",
            criteria={
                "selfie": "角色单人自拍、对镜穿搭展示、发一张自己的照片给用户看",
                "scene": "第三人称场景插画、双人或多人同框互动画面、环境与氛围构图",
            },
        )
        unique_reply_chars = _dedupe_ids([r["character_id"] for r in clean_replies])
        if len(unique_reply_chars) >= 2:
            img_target_criteria: dict[str, str] = {}
            for idx, cid in enumerate(unique_reply_chars):
                opt_key = f"c{idx}"
                image_target_key_to_cid[opt_key] = cid
                cname = name_map.get(cid) or cid
                img_target_criteria[opt_key] = f"聚焦单人角色「{cname}」"
            img_target_criteria["group_scene"] = "多人同框或整体房间场景画面"
            questions["img_target"] = DecisionQuestion(
                type="choice",
                instructions="若需要生成图片，本张图片的主体聚焦哪位角色，还是多人同框场景？",
                criteria=img_target_criteria,
            )

    # 4. One-sentence memory curation subdomain
    if eff_curation:
        active_subdomains.append("curation")
        questions["mem_curate"] = DecisionQuestion(
            type="noul",
            instructions=(
                "判断本轮用户发言是否包含**需要立刻修正、更新或牢记的长期个人信息/偏好/禁忌**"
                "（例如纠正角色记错的事实、明确宣告喜好改变如「我早就不喝咖啡改喝茶了」、"
                "要求以后别再提某禁忌话题、或显式要求记住某件重要约定/事实；普通日常闲聊与玩笑应给极低分）。"
            ),
        )
        questions["curate_kind"] = DecisionQuestion(
            type="choice",
            instructions="若需要实时长期记忆纠偏，属于哪一种类型？",
            criteria={
                "none": "无需修改长期记忆（普通闲聊、一次性吐槽或玩笑）",
                "correct_or_flip": "纠正角色记错的事实，或用户长期偏好/习惯发生明确翻转",
                "set_taboo": "用户明确表示介意、不想再提或要求以后避开某个话题",
                "explicit_pin": "用户明确要求角色牢记某项重要事实、称呼、纪念日或长期约定",
            },
        )

    # 5. Semantic emotion attribution subdomain (never active on code_or_error)
    emo_key_map: list[tuple[int, str]] = []
    if emo_chars:
        active_subdomains.append("emotion")
        for idx, cid in enumerate(emo_chars):
            cname = name_map.get(cid) or cid
            emo_key_map.append((idx, cid))
            questions[f"emo_{idx}"] = DecisionQuestion(
                type="choice",
                instructions=(
                    f"判断用户本轮发言对角色「{cname}」的真实情绪指向"
                    "（注意区分撒娇反话打趣如「你真坏/大笨蛋/讨厌死你啦」应归为 playful_teasing，"
                    "不要误判为 direct_to_char_negative；吐槽老板/同事/路人/天气归为 third_party_vent）。"
                ),
                criteria={
                    "neutral": "普通日常对话、提问、闲聊，无明显情感冲击",
                    "third_party_vent": "向角色吐槽第三方（老板/同事/路人/工作/设备等）或转述他人话语，并非针对角色",
                    "user_self_deprecation": "用户自嘲、自我否定或流露低落情绪，需要安慰而非伤害角色",
                    "apology": "用户向角色道歉、认错、哄角色消气",
                    "user_care": "用户关心照顾角色身体/冷暖/休息/情绪，表达体贴安抚",
                    "direct_to_char_negative": "用户真心对角色表达不满、指责、厌烦、冷漠或人身攻击",
                    "direct_to_char_positive": "用户真诚夸赞、表达喜欢、感谢、想念或亲昵示好",
                    "playful_teasing": "亲昵撒娇、开玩笑、反话调侃、嘴硬打趣（表面说坏/笨/讨厌实则亲近）",
                },
            )
            questions[f"emo_int_{idx}"] = DecisionQuestion(
                type="choice",
                instructions=f"用户本轮对角色「{cname}」的情绪强度属于轻度、中度还是强烈？",
                criteria={
                    "mild": "轻微、随口带过或淡淡的语气",
                    "moderate": "正常明确的情绪表达",
                    "strong": "非常浓烈、郑重、反复强调或极具感染力的情绪",
                },
            )

    if not questions:
        return None

    _validate_ascii_questions(questions)

    # Pre-call recall & input_epoch fences
    pre_fence_status = await _check_recall_and_epoch_fences(
        db,
        trigger_message_id=trigger_message_id,
        expected_epochs=expected_epochs,
        room_key=room_key,
        stage="pre_call",
    )
    if pre_fence_status == "stale_or_recalled":
        return PostTurnDecisionBundle(
            status=POST_TURN_STATUS_STALE_OR_RECALLED,
            aborted_stale=True,
        )
    if pre_fence_status != "ok":
        return None

    # Resolve common-visible active-world recent messages (max 4, strict visibility & world isolation)
    if recent_messages is not None:
        candidate_recent = _filter_common_visible_messages(
            recent_messages,
            all_target_chars,
            exclude_message_id=trigger_message_id,
            limit=None,
        )
        if db is not None and candidate_recent:
            candidate_recent = await filter_messages_by_active_world(
                db,
                candidate_recent,
                context_label="post_turn_decision",
            )
        shared_recent = candidate_recent[-POST_TURN_MAX_RECENT_MESSAGES:]
    else:
        shared_recent = await _load_common_visible_recent_messages(
            db,
            room_key=room_key,
            target_char_ids=all_target_chars,
            exclude_message_id=trigger_message_id,
            limit=POST_TURN_MAX_RECENT_MESSAGES,
        )

    state_text = _build_compact_post_turn_state(
        room_key=room_key,
        channel=channel,
        user_text=user_text,
        reply_items=clean_replies,
        recent_messages=shared_recent,
        char_names=name_map,
        target_char_ids=all_target_chars,
        wardrobe_option_lines=wardrobe_option_lines,
    )

    # T41/T50/T62: Capture pre-decision outfit snapshots strictly BEFORE invoking decision_client.decide()
    # so concurrent manual outfit changes during unified decision evaluation are never overwritten.
    # On any snapshot read error, fail closed with UNAVAILABLE_OUTFIT_FINGERPRINT instead of omitting
    # the character (which would allow late re-read of a post-manual outfit as baseline).
    pre_outfit_snapshots: dict[str, dict[str, str]] = {}
    if eff_wardrobe and db is not None and all_target_chars:
        _unavailable_fp = "__snapshot_unavailable__"
        try:
            from app.world import wardrobe_store as _wardrobe_store_mod

            _compute_outfit_fp = _wardrobe_store_mod.compute_outfit_fingerprint
            _get_cur_outfit = _wardrobe_store_mod.get_current_outfit
            _unavailable_fp = str(
                getattr(_wardrobe_store_mod, "UNAVAILABLE_OUTFIT_FINGERPRINT", _unavailable_fp)
                or _unavailable_fp
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Pre-decision outfit snapshot import failed in evaluate_post_turn_decisions "
                "(room_key=%s err_type=%s); marking %d char(s) snapshot unavailable",
                room_key,
                type(exc).__name__,
                len(all_target_chars),
            )
            for _cid in all_target_chars:
                pre_outfit_snapshots[_cid] = {
                    "updated_at": "",
                    "fingerprint": _unavailable_fp,
                }
        else:
            for _cid in all_target_chars:
                try:
                    _cur_out = await _get_cur_outfit(db, _cid)
                    pre_outfit_snapshots[_cid] = {
                        "updated_at": str(_cur_out.get("updated_at") or "") if _cur_out is not None else "",
                        "fingerprint": _compute_outfit_fp(_cur_out),
                    }
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "Pre-decision outfit snapshot read failed in evaluate_post_turn_decisions "
                        "(room_key=%s char=%s err_type=%s); failing closed",
                        room_key,
                        _cid,
                        type(exc).__name__,
                    )
                    pre_outfit_snapshots[_cid] = {
                        "updated_at": "",
                        "fingerprint": _unavailable_fp,
                    }

    eff_timeout = max(
        0.2,
        float(DEFAULT_POST_TURN_DECISION_TIMEOUT_S if timeout_s is None else timeout_s),
    )
    deadline = time.monotonic() + eff_timeout
    manifest: dict[str, Any] = {
        "component": "post_turn_decision",
        "task": "post_turn_bundle",
        "room_key": room_key,
        "channel": channel,
        "subdomains": list(active_subdomains),
        "target_char_ids": list(all_target_chars),
        "question_keys": list(questions.keys()),
    }
    if active_pending_promise_chars:
        manifest["pending_promise_char_ids"] = list(active_pending_promise_chars)
    single_char_id = all_target_chars[0] if len(all_target_chars) == 1 else None

    # Re-verify recall & input_epoch fences strictly AFTER async recent-message / outfit-snapshot
    # reads and IMMEDIATELY BEFORE dispatching `decision_client.decide()` so a newer turn arriving
    # during context loading aborts cleanly with zero wasted decision HTTP call.
    pre_dispatch_fence = await _check_recall_and_epoch_fences(
        db,
        trigger_message_id=trigger_message_id,
        expected_epochs=expected_epochs,
        room_key=room_key,
        stage="pre_dispatch",
    )
    if pre_dispatch_fence == "stale_or_recalled":
        return PostTurnDecisionBundle(
            status=POST_TURN_STATUS_STALE_OR_RECALLED,
            aborted_stale=True,
        )
    if pre_dispatch_fence != "ok":
        return None

    decide_fn = decision_client.decide
    sig = inspect.signature(decide_fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    acquired = False
    decision_result: Any = None
    try:
        sem_wait = max(0.05, deadline - time.monotonic())
        await asyncio.wait_for(_POST_TURN_SEMAPHORE.acquire(), timeout=sem_wait)
        acquired = True

        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            logger.warning(
                "Post-turn decision skipped after semaphore wait exhausted timeout (%.2fs): room_key=%s",
                eff_timeout,
                room_key,
            )
            return None

        candidate_kwargs: dict[str, Any] = {
            "purpose": "decision_default",
            "state": state_text,
            "questions": questions,
            "timeout_s": remaining,
            "manifest": manifest,
            "character_id": single_char_id,
            "task": "post_turn_bundle",
        }
        call_kwargs = (
            candidate_kwargs
            if has_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        )
        outer_timeout = remaining + min(0.15, remaining * 0.25)
        decision_result = await asyncio.wait_for(decide_fn(**call_kwargs), timeout=outer_timeout)
    except asyncio.TimeoutError:
        logger.warning(
            "Post-turn decision timed out after %.2fs (room_key=%s subdomains=%s); "
            "falling back to native hook logic",
            eff_timeout,
            room_key,
            active_subdomains,
        )
        return None
    except AppError as exc:
        if exc.code in _DECISION_ROUTE_UNCONFIGURED_CODES:
            logger.info(
                "Post-turn decision route unconfigured at call time (code=%s, room_key=%s); "
                "falling back to native hook logic",
                exc.code,
                room_key,
            )
            return None
        logger.warning(
            "Post-turn decision failed with AppError code=%s (room_key=%s subdomains=%s err_type=%s); "
            "falling back to native hook logic",
            exc.code,
            room_key,
            active_subdomains,
            type(exc).__name__,
        )
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Post-turn decision failed unexpectedly (err_type=%s, room_key=%s subdomains=%s); "
            "falling back to native hook logic",
            type(exc).__name__,
            room_key,
            active_subdomains,
        )
        return None
    finally:
        if acquired:
            _POST_TURN_SEMAPHORE.release()

    # Post-call recall & input_epoch fences: discard stale verdicts and signal caller to abort fan-out
    post_fence_status = await _check_recall_and_epoch_fences(
        db,
        trigger_message_id=trigger_message_id,
        expected_epochs=expected_epochs,
        room_key=room_key,
        stage="post_call",
    )
    if post_fence_status == "stale_or_recalled":
        return PostTurnDecisionBundle(
            status=POST_TURN_STATUS_STALE_OR_RECALLED,
            aborted_stale=True,
        )
    if post_fence_status != "ok":
        return None

    raw_answers = (
        decision_result.get("answers")
        if isinstance(decision_result, Mapping)
        else getattr(decision_result, "answers", None)
    )
    if not isinstance(raw_answers, Mapping):
        logger.warning(
            "Post-turn decision returned invalid answers container (room_key=%s type=%s); returning None",
            room_key,
            type(raw_answers).__name__,
        )
        return None

    trace_id_raw = (
        decision_result.get("trace_id")
        if isinstance(decision_result, Mapping)
        else getattr(decision_result, "trace_id", None)
    )
    trace_id = str(trace_id_raw).strip() if trace_id_raw else None

    bundle = PostTurnDecisionBundle(trace_id=trace_id)

    # Parse 1. Schedule verdicts
    for idx, cid in sched_key_map:
        noul_sched, _, _, _ = _extract_answer_fields(raw_answers.get(f"sched_rev_{idx}"))
        _, raw_timing, _, _ = _extract_answer_fields(raw_answers.get(f"sched_timing_{idx}"))
        noul_outfit, _, _, _ = _extract_answer_fields(raw_answers.get(f"sched_outfit_{idx}"))

        norm_timing = raw_timing if raw_timing in VALID_SCHEDULE_TIMINGS else "none"
        should_rev = bool(
            noul_sched is not None
            and noul_sched >= POST_TURN_SCHEDULE_REVISE_THRESHOLD
            and norm_timing != "none"
        )
        eff_timing = norm_timing if should_rev else "none"
        should_outfit = bool(
            noul_outfit is not None and noul_outfit >= POST_TURN_SCHEDULE_OUTFIT_THRESHOLD
        )
        bundle.schedule_by_char[cid] = PostTurnScheduleVerdict(
            should_revise_schedule=should_rev,
            revision_timing=eff_timing,
            should_revise_outfit=should_outfit,
            noul_schedule=noul_sched,
            noul_outfit=noul_outfit,
            trace_id=trace_id,
        )

    # Parse 2. Wardrobe text verdict
    if eff_wardrobe:
        noul_change, _, _, _ = _extract_answer_fields(raw_answers.get("outfit_change"))
        noul_gift, _, _, _ = _extract_answer_fields(raw_answers.get("text_gift"))
        has_change = bool(
            noul_change is not None and noul_change >= POST_TURN_WARDROBE_CHANGE_THRESHOLD
        )
        has_gift = bool(
            noul_gift is not None and noul_gift >= POST_TURN_WARDROBE_GIFT_THRESHOLD
        )
        matched_item_id: str | None = None
        matched_confidence: float | None = None
        is_plain_switch = False
        if has_change and wardrobe_key_to_item_id:
            _, raw_item_choice, item_probs, item_conf = _extract_answer_fields(
                raw_answers.get("matched_item")
            )
            if raw_item_choice and raw_item_choice in wardrobe_key_to_item_id:
                matched_item_id = wardrobe_key_to_item_id[raw_item_choice]
                matched_confidence = _resolve_choice_confidence(
                    raw_item_choice, item_probs, item_conf
                )
                noul_plain, _, _, _ = _extract_answer_fields(raw_answers.get("is_plain_switch"))
                is_plain_switch = bool(
                    noul_plain is not None
                    and noul_plain >= POST_TURN_WARDROBE_PLAIN_SWITCH_THRESHOLD
                )
        bundle.wardrobe = PostTurnWardrobeVerdict(
            has_outfit_change=has_change,
            has_text_gift=has_gift,
            matched_item_id=matched_item_id,
            matched_confidence=matched_confidence,
            is_plain_switch=is_plain_switch,
            noul_change=noul_change,
            noul_gift=noul_gift,
            trace_id=trace_id,
            outfit_snapshots=dict(pre_outfit_snapshots),
        )

    # Parse 3. Image verdict
    if eff_image:
        noul_img, _, _, _ = _extract_answer_fields(raw_answers.get("img_gen"))
        _, raw_mode, _, _ = _extract_answer_fields(raw_answers.get("img_mode"))
        should_gen = bool(noul_img is not None and noul_img >= POST_TURN_IMAGE_GEN_THRESHOLD)
        eff_mode = raw_mode if raw_mode in VALID_IMAGE_MODES else None
        resolved_target: str | None = None
        if should_gen and image_target_key_to_cid:
            _, raw_target_choice, _, _ = _extract_answer_fields(raw_answers.get("img_target"))
            if raw_target_choice == "group_scene":
                resolved_target = "group_scene"
            elif raw_target_choice in image_target_key_to_cid:
                resolved_target = image_target_key_to_cid[raw_target_choice]
        bundle.image = PostTurnImageVerdict(
            should_generate=should_gen,
            image_mode=eff_mode if should_gen else None,
            target_char_id=resolved_target,
            noul_generate=noul_img,
            trace_id=trace_id,
        )

    # Parse 4. Curation verdict
    if eff_curation:
        noul_cur, _, _, _ = _extract_answer_fields(raw_answers.get("mem_curate"))
        _, raw_kind, _, _ = _extract_answer_fields(raw_answers.get("curate_kind"))
        norm_kind = raw_kind if raw_kind in VALID_CURATION_KINDS else "none"
        needs_cur = bool(
            noul_cur is not None
            and noul_cur >= POST_TURN_CURATION_THRESHOLD
            and norm_kind != "none"
        )
        bundle.curation = PostTurnCurationVerdict(
            needs_curation=needs_cur,
            curation_kind=norm_kind if needs_cur else "none",
            noul_curate=noul_cur,
            trace_id=trace_id,
        )

    # Parse 5. Emotion verdicts
    for idx, cid in emo_key_map:
        _, raw_cat, _, _ = _extract_answer_fields(raw_answers.get(f"emo_{idx}"))
        _, raw_int, _, _ = _extract_answer_fields(raw_answers.get(f"emo_int_{idx}"))
        if raw_cat in VALID_EMOTION_CATEGORIES:
            norm_int = raw_int if raw_int in VALID_EMOTION_INTENSITIES else "moderate"
            bundle.emotion_by_char[cid] = PostTurnEmotionVerdict(
                category=raw_cat,
                intensity=norm_int,
                trace_id=trace_id,
            )

    logger.info(
        "Post-turn bundled decision completed: room_key=%s trace_id=%s subdomains=%s "
        "sched=%d wardrobe=%s image=%s curate=%s emo=%d",
        room_key,
        trace_id,
        active_subdomains,
        len(bundle.schedule_by_char),
        bundle.wardrobe.has_outfit_change if bundle.wardrobe is not None else None,
        bundle.image.should_generate if bundle.image is not None else None,
        bundle.curation.needs_curation if bundle.curation is not None else None,
        len(bundle.emotion_by_char),
    )
    return bundle


__all__ = [
    "DEFAULT_POST_TURN_DECISION_TIMEOUT_S",
    "POST_TURN_CURATION_THRESHOLD",
    "POST_TURN_DECISION_MAX_CONCURRENCY",
    "POST_TURN_IMAGE_GEN_THRESHOLD",
    "POST_TURN_MAX_RECENT_MESSAGES",
    "POST_TURN_SCHEDULE_OUTFIT_THRESHOLD",
    "POST_TURN_SCHEDULE_REVISE_THRESHOLD",
    "POST_TURN_STATUS_OK",
    "POST_TURN_STATUS_STALE_OR_RECALLED",
    "POST_TURN_STATUS_UNCONFIGURED",
    "POST_TURN_STATUS_UPSTREAM_FAILED",
    "POST_TURN_WARDROBE_CHANGE_THRESHOLD",
    "POST_TURN_WARDROBE_GIFT_THRESHOLD",
    "POST_TURN_WARDROBE_PLAIN_SWITCH_THRESHOLD",
    "VALID_CURATION_KINDS",
    "VALID_EMOTION_CATEGORIES",
    "VALID_EMOTION_INTENSITIES",
    "VALID_IMAGE_MODES",
    "VALID_SCHEDULE_TIMINGS",
    "PostTurnCurationVerdict",
    "PostTurnDecisionBundle",
    "PostTurnEmotionVerdict",
    "PostTurnImageVerdict",
    "PostTurnScheduleVerdict",
    "PostTurnWardrobeVerdict",
    "evaluate_post_turn_decisions",
    "has_active_decision_route_safe",
]
