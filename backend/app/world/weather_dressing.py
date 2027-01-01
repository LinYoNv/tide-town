"""Deterministic weather-driven layering for free-dressing characters (0 LLM).

The rules here only ever move ONE slot: ``outerwear``. Everything else (what the
character wears underneath, manual locks, AI dressing switches) is respected and never
touched. Every decision is a pure function of the current outfit snapshot, the current
weather snapshot and the persisted ``weather_dressing_state`` row, so the same inputs
always produce the same action.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from app.db.database import Database, utc_now_iso
from app.world import free_dressing
from app.world.wardrobe_state import free_layers_readiness
from app.world.weather_codes import normalize_wmo_code
from app.world.weather_service import snapshot_is_fresh

logger = logging.getLogger(__name__)

ACTION_NONE = ""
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
    has_outerwear = any(getattr(piece, "slot", None) == "outerwear" for piece in pieces)

    if not has_outerwear:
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
            """UPDATE weather_dressing_state SET last_weather_sample_at = ?, updated_at = ?
               WHERE character_id = ? AND outfit_fingerprint = ? AND manual_hold = 0""",
            (sample, now, character_id, fingerprint),
        )
        if sample and not cursor.rowcount:
            await conn.execute(
                """INSERT INTO weather_dressing_state
                   (character_id, outfit_fingerprint, last_weather_sample_at, updated_at)
                   VALUES (?, ?, ?, ?) ON CONFLICT(character_id) DO NOTHING""",
                (character_id, fingerprint, sample, now),
            )


async def maybe_adjust_character_weather_layers(
    db: Database,
    wardrobe_service: Any,
    character_id: str,
    *,
    is_outdoor_or_departing: bool = False,
    is_sleeping_or_bathing: bool = False,
    is_hot_chat_or_busy: bool = False,
    snapshot: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Silently add/remove the outerwear layer for a character (0 LLM, silent 1A).

    Returns ``{"action": ..., "reason": ..., "applied": bool}``. Never raises for CAS
    conflicts — a concurrent outfit change simply aborts this adjustment.
    """
    from app.world import weather_service
    from app.world.wardrobe_store import (
        compute_outfit_fingerprint,
        parse_current_outfit_json,
    )

    result: dict[str, Any] = {"action": ACTION_NONE, "reason": "", "applied": False}

    prefs = await free_dressing.preferences(db, character_id)
    if not prefs.get("free_dressing") or not prefs.get("ai_dressing"):
        result["reason"] = "ai_dressing_off"
        return result

    if snapshot is None:
        snapshot = await weather_service.get_weather_snapshot(db, allow_refresh=False)
    elif not (await weather_service.get_weather_config(db))["enabled"]:
        # The scheduler may have captured its snapshot before the user switched weather off.
        snapshot = None
    if not isinstance(snapshot, Mapping) or not snapshot:
        result["reason"] = "no_weather"
        return result

    observed_at = str(snapshot.get("observed_at") or "")
    reference_now = now or _utc_now()
    if reference_now.tzinfo is None:
        reference_now = reference_now.replace(tzinfo=timezone.utc)
    fetched = _parse_time(snapshot.get("fetched_at"))
    age = (reference_now - fetched).total_seconds() if fetched else None
    fresh = snapshot_is_fresh(snapshot, now=reference_now)

    row = await db.fetchone(
        "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
        (character_id,),
    )
    current_outfit = parse_current_outfit_json(row["current_outfit_json"]) if row else None
    layers = free_dressing.layers_of(current_outfit)
    state = await get_weather_dressing_state(db, character_id) or {}

    context = DressingContext(
        free_dressing_enabled=bool(prefs.get("free_dressing")),
        ai_dressing_enabled=bool(prefs.get("ai_dressing")),
        locked=bool(current_outfit and current_outfit.get("locked_by_user")),
        manual_hold=bool(state.get("manual_hold")),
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
        now=reference_now,
    )

    decision = decide_outerwear_action(layers, context)
    result["reason"] = decision.reason

    if not decision.changed:
        if decision.reason == "recording_first_sample":
            await _record_sample(db, character_id, context.current_outfit_fingerprint, observed_at)
        elif context.last_weather_sample_at and decision.reason != "awaiting_second_sample":
            await _record_sample(db, character_id, context.current_outfit_fingerprint, "")
        return result

    if decision.action == ACTION_REMOVE_OUTERWEAR:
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
    )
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
    "ACTION_REMOVE_OUTERWEAR",
    "ACTION_RESTORE_OUTERWEAR",
    "COOLDOWN_SECONDS",
    "DressingContext",
    "DressingDecision",
    "WeatherSituation",
    "decide_outerwear_action",
    "get_weather_dressing_state",
    "mark_manual_outfit_event",
    "maybe_adjust_character_weather_layers",
    "upsert_weather_dressing_state",
]
