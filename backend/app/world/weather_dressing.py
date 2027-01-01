"""Deterministic weather-driven layering for free-dressing characters (0 LLM).

The rules here only ever move ONE slot: ``outerwear``. Everything else (what the
character wears underneath, manual locks, AI dressing switches) is respected and never
touched. Every decision is a pure function of the current outfit snapshot, the current
weather snapshot and the persisted ``weather_dressing_state`` row, so the same inputs
always produce the same action.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Mapping

from app.db.database import Database, utc_now_iso
from app.world import free_dressing
from app.world.wardrobe_state import free_layers_readiness
from app.world.weather_codes import normalize_wmo_code
from app.world.weather_service import snapshot_is_fresh

logger = logging.getLogger(__name__)

ACTION_NONE = ""
ACTION_EQUIP_OUTERWEAR = "equip_outerwear"
ACTION_REMOVE_OUTERWEAR = "remove_outerwear"
ACTION_RESTORE_OUTERWEAR = "restore_outerwear"

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

#: Hard warm threshold — above this the outerwear comes off regardless of history.
REMOVE_FEELS_LIKE_C = 22.0
#: "Warmer than when we started, and warm enough" second removal path.
REMOVE_DELTA_C = 5.0
REMOVE_DELTA_MIN_FEELS_C = 19.0

#: Hard cold threshold — restored whenever the character is outdoors/departing.
RESTORE_FEELS_LIKE_C = 17.0
#: "Colder than when we took it off" second restore path.
RESTORE_DELTA_C = 5.0
RESTORE_DELTA_MAX_FEELS_C = 20.0
#: Strong wind restore path.
RESTORE_WIND_KMH = 25.0
RESTORE_WIND_MAX_FEELS_C = 20.0
#: Rain/snow restore path, capped so a 31°C summer shower never brings back a coat.
RESTORE_PRECIPITATION_MAX_FEELS_C = 26.0

#: Anti-flapping cooldown between two consecutive actions.
COOLDOWN_SECONDS = 5400


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _state_from_row(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "character_id": str(row["character_id"]),
        "outfit_fingerprint": str(row["outfit_fingerprint"] or ""),
        "outerwear_removed_by_weather": bool(row["outerwear_removed_by_weather"]),
        "baseline_feels_like_c": (
            float(row["baseline_feels_like_c"])
            if row["baseline_feels_like_c"] is not None
            else None
        ),
        "last_action": str(row["last_action"] or ""),
        "last_action_at": str(row["last_action_at"] or ""),
        "last_weather_sample_at": str(row["last_weather_sample_at"] or ""),
        "manual_hold": bool(row["manual_hold"]),
        "updated_at": str(row["updated_at"] or ""),
    }


async def get_weather_dressing_state(db: Database, character_id: str) -> dict[str, Any] | None:
    row = await db.fetchone(
        "SELECT * FROM weather_dressing_state WHERE character_id = ?",
        (character_id,),
    )
    return _state_from_row(row)


async def upsert_weather_dressing_state(
    db: Database,
    character_id: str,
    *,
    outfit_fingerprint: str | None = None,
    outerwear_removed_by_weather: bool | None = None,
    baseline_feels_like_c: float | None = None,
    clear_baseline: bool = False,
    last_action: str | None = None,
    last_action_at: str | None = None,
    last_weather_sample_at: str | None = None,
    manual_hold: bool | None = None,
) -> dict[str, Any]:
    """UPSERT the per-character weather dressing state, touching only provided fields."""
    existing = await get_weather_dressing_state(db, character_id)
    merged = dict(existing or {})
    merged.setdefault("outfit_fingerprint", "")
    merged.setdefault("outerwear_removed_by_weather", False)
    merged.setdefault("baseline_feels_like_c", None)
    merged.setdefault("last_action", "")
    merged.setdefault("last_action_at", "")
    merged.setdefault("last_weather_sample_at", "")
    merged.setdefault("manual_hold", False)
    merged.setdefault("character_id", character_id)
    merged["updated_at"] = utc_now_iso()

    if outfit_fingerprint is not None:
        merged["outfit_fingerprint"] = str(outfit_fingerprint)
    if outerwear_removed_by_weather is not None:
        merged["outerwear_removed_by_weather"] = bool(outerwear_removed_by_weather)
    if clear_baseline:
        merged["baseline_feels_like_c"] = None
    elif baseline_feels_like_c is not None:
        merged["baseline_feels_like_c"] = float(baseline_feels_like_c)
    if last_action is not None:
        merged["last_action"] = str(last_action)
    if last_action_at is not None:
        merged["last_action_at"] = str(last_action_at)
    if last_weather_sample_at is not None:
        merged["last_weather_sample_at"] = str(last_weather_sample_at)
    if manual_hold is not None:
        merged["manual_hold"] = bool(manual_hold)

    await db.execute_write(
        """
        INSERT INTO weather_dressing_state
          (character_id, outfit_fingerprint, outerwear_removed_by_weather, baseline_feels_like_c,
           last_action, last_action_at, last_weather_sample_at, manual_hold, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(character_id) DO UPDATE SET
          outfit_fingerprint = excluded.outfit_fingerprint,
          outerwear_removed_by_weather = excluded.outerwear_removed_by_weather,
          baseline_feels_like_c = excluded.baseline_feels_like_c,
          last_action = excluded.last_action,
          last_action_at = excluded.last_action_at,
          last_weather_sample_at = excluded.last_weather_sample_at,
          manual_hold = excluded.manual_hold,
          updated_at = excluded.updated_at
        """,
        (
            character_id,
            merged["outfit_fingerprint"],
            int(bool(merged["outerwear_removed_by_weather"])),
            merged["baseline_feels_like_c"],
            merged["last_action"],
            merged["last_action_at"],
            merged["last_weather_sample_at"],
            int(bool(merged["manual_hold"])),
            merged["updated_at"],
        ),
    )
    return merged


async def mark_manual_outfit_event(
    db: Database,
    character_id: str,
    *,
    outfit_fingerprint: str = "",
    manual_hold: bool = True,
) -> dict[str, Any]:
    """Reset weather ownership after the user/manual path changed the outfit.

    Any weather-driven outerwear removal is forgotten (the user now owns the look), and a
    manual hold prevents the weather system from putting the coat back on its own.
    """
    return await upsert_weather_dressing_state(
        db,
        character_id,
        outfit_fingerprint=outfit_fingerprint,
        outerwear_removed_by_weather=False,
        clear_baseline=True,
        last_action="",
        last_action_at="",
        last_weather_sample_at="",
        manual_hold=manual_hold,
    )


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class WeatherSituation:
    """The subset of the weather snapshot the deterministic rules need."""

    is_day: bool | None = None
    weather_code: int | None = None
    is_precipitation: bool = False
    wind_kmh: float | None = None


@dataclass(slots=True)
class DressingContext:
    """Everything the rules are allowed to look at."""

    free_dressing_enabled: bool = False
    ai_dressing_enabled: bool = False
    locked: bool = False
    manual_hold: bool = False
    is_sleeping_or_bathing: bool = False
    is_hot_chat_or_busy: bool = False
    is_outdoor_or_departing: bool = False
    weather: WeatherSituation = field(default_factory=WeatherSituation)
    weather_age_seconds: float | None = None
    weather_fresh: bool = False
    observed_at: str = ""
    feels_like_c: float | None = None
    baseline_feels_like_c: float | None = None
    outerwear_removed_by_weather: bool = False
    state_outfit_fingerprint: str = ""
    current_outfit_fingerprint: str = ""
    last_action: str = ""
    last_action_at: str = ""
    last_weather_sample_at: str = ""
    now: datetime = field(default_factory=_utc_now)


@dataclass(slots=True)
class DressingDecision:
    action: str = ACTION_NONE
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return bool(self.action)


# ---------------------------------------------------------------------------
# Pure rules
# ---------------------------------------------------------------------------


def _precipitating(context: DressingContext) -> bool:
    return bool(context.weather.is_precipitation)


def _wants_remove(context: DressingContext) -> bool:
    feels = context.feels_like_c
    if feels is None:
        return False
    if feels >= REMOVE_FEELS_LIKE_C:
        return True
    baseline = context.baseline_feels_like_c
    if baseline is not None and feels >= REMOVE_DELTA_MIN_FEELS_C and (feels - baseline) >= REMOVE_DELTA_C:
        return True
    return False


def _wants_restore(context: DressingContext) -> tuple[bool, str]:
    feels = context.feels_like_c
    if feels is None:
        return False, ""
    outdoor = context.is_outdoor_or_departing

    if feels <= RESTORE_FEELS_LIKE_C and outdoor:
        return True, "cold_outdoors"
    baseline = context.baseline_feels_like_c
    if baseline is not None and feels <= RESTORE_DELTA_MAX_FEELS_C and (baseline - feels) >= RESTORE_DELTA_C:
        return True, "colder_than_baseline"
    wind = context.weather.wind_kmh
    if wind is not None and wind >= RESTORE_WIND_KMH and feels <= RESTORE_WIND_MAX_FEELS_C and outdoor:
        return True, "windy_outdoors"
    if _precipitating(context) and feels <= RESTORE_PRECIPITATION_MAX_FEELS_C and outdoor:
        return True, "precipitation_outdoors"
    return False, ""


def decide_outerwear_action(
    layers: Any,
    context: DressingContext,
) -> DressingDecision:
    """Return the single outerwear action to perform for this snapshot (or none).

    ``layers`` is a ``free_dressing.Layers``-like object exposing ``pieces`` and
    ``removed`` (slot names). Pure function: no I/O.
    """
    if not context.free_dressing_enabled or not context.ai_dressing_enabled:
        return DressingDecision(reason="ai_dressing_off")
    if context.locked:
        return DressingDecision(reason="outfit_locked")
    if context.is_sleeping_or_bathing or context.is_hot_chat_or_busy:
        return DressingDecision(reason="character_busy")
    if not context.weather_fresh:
        return DressingDecision(reason="weather_not_fresh")
    if context.feels_like_c is None:
        return DressingDecision(reason="no_feels_like")

    if layers is None:
        return DressingDecision(reason="no_free_layers")

    pieces = list(getattr(layers, "pieces", []) or [])
    removed = set(getattr(layers, "removed", []) or [])
    outerwear = next((piece for piece in pieces if getattr(piece, "slot", None) == "outerwear"), None)

    if outerwear is None:
        return DressingDecision(reason="no_outerwear_piece")

    outerwear_worn = "outerwear" not in removed

    if outerwear_worn:
        if context.manual_hold:
            return DressingDecision(reason="manual_hold")
        if _wants_restore(context)[0] or not _wants_remove(context):
            return DressingDecision(reason="comfortable")

        # Removing the coat must leave a valid outfit behind — never strip the only layer.
        reduced = free_dressing.Layers(
            pieces=pieces,
            removed=[*sorted(removed | {"outerwear"})],
        )
        if free_layers_readiness(_layers_outfit(reduced)) != "complete":
            return DressingDecision(reason="would_be_underdressed")

        return _confirm_action(context, ACTION_REMOVE_OUTERWEAR, "warm_enough")

    # --- outerwear currently removed -----------------------------------------
    if (
        not context.outerwear_removed_by_weather
        or context.state_outfit_fingerprint != context.current_outfit_fingerprint
        or context.manual_hold
    ):
        return DressingDecision(reason="not_our_removal")

    wanted, why = _wants_restore(context)
    if not wanted:
        return DressingDecision(reason="still_mild")

    removed_outerwear = outerwear.model_dump()
    if _outerwear_score(removed_outerwear, context) is None:
        return DressingDecision(reason="no_suitable_outerwear")

    if _precipitating(context) and context.is_outdoor_or_departing:
        return DressingDecision(action=ACTION_RESTORE_OUTERWEAR, reason=why, details={"emergency": True})
    return _confirm_action(context, ACTION_RESTORE_OUTERWEAR, why)


def _confirm_action(context: DressingContext, action: str, reason: str) -> DressingDecision:
    """Only consecutive eligible observations of the same outfit count."""
    if _in_cooldown(context):
        return DressingDecision(reason="cooldown")
    observed = _parse_time(context.observed_at)
    if observed is None:
        return DressingDecision(reason="missing_observation")
    # Rain on departure waives the second sample, never the cooldown for a new coat.
    if action == ACTION_EQUIP_OUTERWEAR and context.is_outdoor_or_departing and _precipitating(context):
        return DressingDecision(action=action, reason="precipitation_outdoors", details={"emergency": True})
    previous = _parse_time(context.last_weather_sample_at)
    if previous is None or context.state_outfit_fingerprint != context.current_outfit_fingerprint:
        return DressingDecision(reason="recording_first_sample")
    if observed <= previous:
        return DressingDecision(reason="awaiting_second_sample")
    return DressingDecision(action=action, reason=reason)


def _layers_outfit(layers: Any) -> dict[str, Any]:
    """Project a ``Layers`` object into the minimal outfit dict the readiness helper reads."""
    pieces = [
        {"slot": getattr(piece, "slot", "")}
        for piece in (getattr(layers, "pieces", []) or [])
    ]
    return {
        "state_note": "",
        "free_layers": {
            "pieces": pieces,
            "removed": list(getattr(layers, "removed", []) or []),
        },
    }


def _parse_time(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _in_cooldown(context: DressingContext) -> bool:
    last = _parse_time(context.last_action_at)
    return last is not None and (context.now - last).total_seconds() < COOLDOWN_SECONDS


# ---------------------------------------------------------------------------
# Execution entry point
# ---------------------------------------------------------------------------


def _situation_from_snapshot(snapshot: Mapping[str, Any] | None) -> WeatherSituation:
    if not isinstance(snapshot, Mapping) or not snapshot:
        return WeatherSituation()
    current = snapshot.get("current") if isinstance(snapshot.get("current"), Mapping) else {}
    code = current.get("weather_code")
    info = normalize_wmo_code(code if isinstance(code, int) else None)
    return WeatherSituation(
        is_day=current.get("is_day"),
        weather_code=info.code,
        is_precipitation=info.condition in ("rain", "snow", "thunderstorm"),
        wind_kmh=current.get("wind_kmh"),
    )


def _feels_like_from_snapshot(snapshot: Mapping[str, Any] | None) -> float | None:
    if not isinstance(snapshot, Mapping) or not snapshot:
        return None
    current = snapshot.get("current") if isinstance(snapshot.get("current"), Mapping) else {}
    value = current.get("feels_like_c")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


async def _record_sample(db: Database, character_id: str, fingerprint: str, sample: str) -> None:
    """Never transfer ownership or release a manual hold from a stale observation."""
    async with db.write_transaction() as conn:
        now = utc_now_iso()
        cursor = await conn.execute(
            """UPDATE weather_dressing_state
               SET outfit_fingerprint = ?, last_weather_sample_at = ?, updated_at = ?
               WHERE character_id = ? AND manual_hold = 0
                 AND (outfit_fingerprint = ? OR outerwear_removed_by_weather = 0)""",
            (fingerprint, sample, now, character_id, fingerprint),
        )
        if sample and not cursor.rowcount:
            await conn.execute(
                """INSERT INTO weather_dressing_state
                   (character_id, outfit_fingerprint, last_weather_sample_at, updated_at)
                   VALUES (?, ?, ?, ?) ON CONFLICT(character_id) DO NOTHING""",
                (character_id, fingerprint, sample, now),
            )


def _manual_hold(current: dict | None, state: dict) -> bool:
    return bool(state.get("manual_hold") or (
        current and current.get("source") == "manual" and current.get("allow_weather") is not True
    ))


async def _evaluate_layers(
    db: Database, character_id: str, current_outfit: dict | None, state: dict,
    snapshot: Mapping[str, Any], *, now: datetime, is_outdoor_or_departing: bool,
    is_sleeping_or_bathing: bool = False, is_hot_chat_or_busy: bool = False,
) -> tuple[DressingContext, DressingDecision, dict | None]:
    """Read-only decision shared by preview and scheduler after both dressing switches pass."""
    from app.world.wardrobe_store import compute_outfit_fingerprint

    layers = free_dressing.layers_of(current_outfit)
    observed_at = str(snapshot.get("observed_at") or "")
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    fetched = _parse_time(snapshot.get("fetched_at"))
    age = (now - fetched).total_seconds() if fetched else None
    fresh = snapshot_is_fresh(snapshot, now=now)

    context = DressingContext(
        free_dressing_enabled=True,
        ai_dressing_enabled=True,
        locked=bool(current_outfit and current_outfit.get("locked_by_user")),
        manual_hold=_manual_hold(current_outfit, state),
        is_sleeping_or_bathing=is_sleeping_or_bathing,
        is_hot_chat_or_busy=is_hot_chat_or_busy,
        is_outdoor_or_departing=is_outdoor_or_departing,
        weather=_situation_from_snapshot(snapshot),
        weather_age_seconds=age,
        weather_fresh=fresh,
        observed_at=observed_at,
        feels_like_c=_feels_like_from_snapshot(snapshot),
        baseline_feels_like_c=state.get("baseline_feels_like_c"),
        outerwear_removed_by_weather=bool(state.get("outerwear_removed_by_weather")),
        state_outfit_fingerprint=str(state.get("outfit_fingerprint") or ""),
        current_outfit_fingerprint=compute_outfit_fingerprint(current_outfit),
        last_action=str(state.get("last_action") or ""),
        last_action_at=str(state.get("last_action_at") or ""),
        last_weather_sample_at=str(state.get("last_weather_sample_at") or ""),
        now=now,
    )

    decision = decide_outerwear_action(layers, context)
    pick = None
    if decision.reason == "no_outerwear_piece":
        decision, pick = await _pick_outerwear(db, character_id, layers, context)
    return context, decision, pick


async def maybe_adjust_character_weather_layers(
    db: Database,
    wardrobe_service: Any,
    character_id: str,
    *,
    is_outdoor_or_departing: bool = False,
    is_sleeping_or_bathing: bool = False,
    is_hot_chat_or_busy: bool = False,
    snapshot: Mapping[str, Any] | None = None,
    preview: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Silently add/remove the outerwear layer for a character (0 LLM, silent 1A).

    Returns ``{"action": ..., "reason": ..., "applied": bool}``. Never raises for CAS
    conflicts — a concurrent outfit change simply aborts this adjustment.
    """
    from app.world import weather_service
    from app.world.wardrobe_store import parse_current_outfit_json

    result: dict[str, Any] = {"action": ACTION_NONE, "reason": "", "applied": False}

    prefs = await free_dressing.preferences(db, character_id)
    if not prefs.get("free_dressing") or not prefs.get("ai_dressing"):
        result["reason"] = "ai_dressing_off"
        return result

    if snapshot is None:
        view = await weather_service.get_effective_weather_view(db, allow_refresh=False)
        snapshot = view.get("snapshot")
    elif not (await weather_service.get_weather_config(db))["enabled"]:
        # The scheduler may have captured its snapshot before the user switched weather off.
        snapshot = None
    if not isinstance(snapshot, Mapping) or not snapshot:
        result["reason"] = "no_weather"
        return result

    row = await db.fetchone(
        "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
        (character_id,),
    )
    current_outfit = parse_current_outfit_json(row["current_outfit_json"]) if row else None
    state = await get_weather_dressing_state(db, character_id) or {}

    context, decision, pick = await _evaluate_layers(
        db, character_id, current_outfit, state, snapshot, now=now or _utc_now(),
        is_outdoor_or_departing=is_outdoor_or_departing,
        is_sleeping_or_bathing=is_sleeping_or_bathing, is_hot_chat_or_busy=is_hot_chat_or_busy,
    )
    result["reason"] = decision.reason
    if preview:
        result["action"] = decision.action
        result["feels_like"] = context.feels_like_c
        return result

    if not decision.changed:
        if decision.reason == "recording_first_sample" or decision.details.get("record_sample"):
            await _record_sample(db, character_id, context.current_outfit_fingerprint, context.observed_at)
        elif context.last_weather_sample_at and decision.reason not in ("awaiting_second_sample", "not_departing"):
            await _record_sample(db, character_id, context.current_outfit_fingerprint, "")
        return result

    if pick:
        remove_slots = []
        restore_slots = []
    elif decision.action == ACTION_REMOVE_OUTERWEAR:
        remove_slots = ["outerwear"]
        restore_slots: list[str] = []
    else:
        remove_slots = []
        restore_slots = ["outerwear"]

    new_layers = await free_dressing.resolve_ai_layers(
        db,
        character_id,
        current_outfit,
        remove_slots=remove_slots,
        restore_slots=restore_slots,
        **({"equip_piece_ids": [pick["id"]]} if pick else {}),
    )
    if pick and (not new_layers or not any(p.slot == "outerwear" for p in new_layers.active())):
        result["reason"] = "skipped_wardrobe_changed"
        return result
    if new_layers is None:
        result["reason"] = "layer_resolution_failed"
        return result

    fields = free_dressing.compose_fields(new_layers.active()) or {}
    expected_fp = context.current_outfit_fingerprint

    update = {
        "baseline_feels_like_c": context.feels_like_c if decision.action == ACTION_REMOVE_OUTERWEAR else None,
        "last_action": decision.action,
        "last_action_at": context.now.astimezone(timezone.utc).isoformat(),
    }
    if pick:
        update["wardrobe_pick"] = pick
    apply_fn = getattr(wardrobe_service, "apply_weather_layer_adjustment", None)
    if callable(apply_fn):
        applied = await apply_fn(
            character_id,
            free_layers=new_layers.model_dump(),
            expected_fingerprint=expected_fp,
            weather_dressing_update=update,
            source="weather_adjust",
            name="自由穿搭",
            **(fields or {"description": "", "visual_tags": ""}),
        )
    else:
        from app.world.wardrobe_store import wear_outfit_if_unchanged

        applied = await wear_outfit_if_unchanged(
            db,
            character_id,
            free_layers=new_layers.model_dump(),
            expected_fingerprint=expected_fp,
            weather_dressing_update=update,
            forbid_override_if_locked=True,
            respect_ai_dressing_guard=True,
            source="weather_adjust",
            category=str((current_outfit or {}).get("category") or "outdoor"),
            local_date=str((current_outfit or {}).get("local_date") or ""),
            name="自由穿搭",
            state_note="",
            **({"description": fields["description"], "visual_tags": fields["visual_tags"]} if fields else {"description": "", "visual_tags": ""}),
        )

    status = str((applied or {}).get("status") or "") if isinstance(applied, Mapping) else ""
    result["applied"] = status == "applied"
    if not result["applied"]:
        result["reason"] = status or "not_applied"
        return result

    result["action"] = decision.action
    return result


__all__ = [
    "ACTION_NONE",
    "ACTION_EQUIP_OUTERWEAR",
    "ACTION_REMOVE_OUTERWEAR",
    "ACTION_RESTORE_OUTERWEAR",
    "COOLDOWN_SECONDS",
    "DressingContext",
    "DressingDecision",
    "WeatherSituation",
    "decide_outerwear_action",
    "describe_weather_status",
    "get_weather_dressing_state",
    "mark_manual_outfit_event",
    "maybe_adjust_character_weather_layers",
    "upsert_weather_dressing_state",
]


_NEGATED_TRAIT = re.compile(
    r"(?:不具备|没有|并不|不|非|无|没)(?:太|很|够|是)?(?:防水|厚重?|保暖|轻薄|薄|轻便)"
    r"|\b(?:not|non)[ -]+(?:waterproof|heavy|warm|lightweight)\b"
)


def _outerwear_score(piece: Mapping[str, Any], context: DressingContext) -> tuple | None:
    text = " ".join(str(piece.get(key) or "") for key in ("name", "description", "visual_tags"))
    text = _NEGATED_TRAIT.sub(" ", text.lower().replace("_", " "))
    rain = any(word in text for word in ("防水", "雨衣", "冲锋衣", "raincoat", "waterproof", "rain jacket"))
    light = any(word in text for word in ("薄", "轻便", "lightweight", "light jacket"))
    heavy_warm = any(word in text for word in (
        "羽绒", "厚", "棉服", "棉袄", "羊毛", "wool", "down jacket", "puffer", "winter coat",
        "heavy coat", "overcoat", "parka", "fleece",
    )) or ("保暖" in text and not light)
    feels = context.feels_like_c
    if feels is None or (feels >= 18 and (heavy_warm or not (light or rain))):
        return None
    piece_id = piece.get("id", "")  # Removed outfit pieces have no collection ID.
    if feels < 12:
        return heavy_warm, rain and _precipitating(context), not light, piece_id
    if feels < 18:
        return rain, not heavy_warm and not light, not heavy_warm, piece_id
    return rain and _precipitating(context), light, piece_id


async def _pick_outerwear(db, cid, layers, context):
    """Observe cold at home, but only take a saved coat on departure."""
    from app.world.map_service import get_active_world_id

    if context.manual_hold:
        return DressingDecision(reason="manual_hold"), None
    if free_layers_readiness(_layers_outfit(layers)) != "complete":
        return DressingDecision(reason="incomplete"), None
    # Test the weather as if departing, without relaxing the indoor restore rules.
    if not _wants_restore(replace(context, is_outdoor_or_departing=True))[0]:
        return DressingDecision(reason="comfortable"), None
    home = await db.fetchone(
        """SELECT 1 FROM character_states s JOIN rooms r ON r.id=s.room_id
           JOIN worlds w ON w.home_place_id=r.place_id
           WHERE s.character_id=? AND r.enabled=1 AND w.id=?""", (cid, await get_active_world_id(db)))
    if not home:
        return DressingDecision(reason="away"), None
    confirmation = _confirm_action(context, ACTION_EQUIP_OUTERWEAR, "cold_departure")
    if not context.is_outdoor_or_departing:
        # Preserve the first eligible observation: the next one may arrive just before departure.
        record = confirmation.reason == "recording_first_sample"
        return DressingDecision(reason="not_departing", details={"record_sample": record}), None

    coats = [p for p in await free_dressing.collection(db, cid) if p["slot"] == "outerwear"]
    if not coats:
        return DressingDecision(reason="empty_wardrobe"), None

    ranked = [(score, coat) for coat in coats if (score := _outerwear_score(coat, context)) is not None]
    if not ranked:
        return DressingDecision(reason="no_suitable_outerwear"), None
    _, pick = max(ranked, key=lambda item: item[0])
    return confirmation, pick


_STATUS = {
    "no_suitable_outerwear": "收藏里暂无适合当前温度的外套",
    "ai_dressing_off": "请开启自主穿搭", "outfit_locked": "穿搭已锁定",
    "manual_hold": "手动保护中，可重新穿上草稿时允许天气调节",
    "character_busy": "角色正在休息或忙碌", "weather_not_fresh": "天气观测已过期",
    "no_weather": "暂无天气数据", "no_feels_like": "缺少体感温度",
    "no_free_layers": "当前套装没有分层，请先拆到草稿并穿上",
    "incomplete": "请补齐基础穿搭", "comfortable": "暂时无需调整",
    "would_be_underdressed": "脱下外套后基础穿搭不完整",
    "still_mild": "暂不需要穿回外套", "not_our_removal": "手动脱下的外套不会自动穿回",
    "not_departing": "仅在家准备出门时可取新外套", "away": "已在外，无法取家中的外套",
    "empty_wardrobe": "请先收藏独立外套单品", "cooldown": "调整冷却中",
    "missing_observation": "缺少观测时间", "recording_first_sample": "等待首次符合条件的调度采样",
    "awaiting_second_sample": "等待第二次天气观测",
}


async def describe_weather_status(db, cid, current):
    """Read-only preview. Never refresh the provider, record samples or write clothes."""
    from app.world import weather_service
    from app.world.background_life import weather_activity_flags
    from app.world.map_service import get_active_world_id

    if not (await weather_service.get_weather_config(db))["enabled"]:
        return "真实天气未开启，请在设置中启用"
    row = await db.fetchone(
        """SELECT c.enabled, s.character_id, s.room_id, s.activity_text, s.busy_until, s.sleep_state,
                  CASE WHEN p.id IS NOT NULL THEN r.room_role END AS room_role, p.category
           FROM characters c LEFT JOIN character_states s ON s.character_id=c.id
           LEFT JOIN rooms r ON r.id=s.room_id AND r.enabled=1
           LEFT JOIN town_places p ON p.id=r.place_id AND p.enabled=1 AND p.world_id=?
           WHERE c.id=?""", (await get_active_world_id(db), cid))
    if row and not row["enabled"]:
        return "角色已停用"
    if not row or not row["character_id"]:
        return "暂无角色状态"
    prefs = await free_dressing.preferences(db, cid)
    if not prefs["free_dressing"]:
        return "请开启自由穿搭"
    if not prefs["ai_dressing"]:
        return _STATUS["ai_dressing_off"]
    if current and current.get("locked_by_user"):
        return _STATUS["outfit_locked"]
    if not current or not current.get("free_layers"):
        return _STATUS["no_free_layers"]
    state = await get_weather_dressing_state(db, cid) or {}
    if _manual_hold(current, state):
        return _STATUS["manual_hold"]
    now = _utc_now()
    busy, outside = await weather_activity_flags(db, cid, row, dict(row), now)
    if busy:
        return _STATUS["character_busy"]
    view = await weather_service.get_effective_weather_view(db, allow_refresh=False)
    snapshot = view.get("snapshot")
    if not snapshot or view["mode"] not in ("real", "override"):
        return _STATUS["no_weather"]
    if not view.get("is_fresh"):
        return _STATUS["weather_not_fresh"]
    if view["mode"] == "override":
        snapshot = {**snapshot, "fetched_at": now.isoformat(), "observed_at": now.isoformat()}
    context, decision, _ = await _evaluate_layers(
        db, cid, current, state, snapshot, now=now, is_outdoor_or_departing=outside,
    )
    temp = context.feels_like_c
    prefix = f"体感 {temp:g}℃ · " if temp is not None else ""
    if decision.changed:
        return prefix + "符合调节条件，等待空闲时调度"
    return prefix + _STATUS.get(decision.reason, "等待下次调度")
