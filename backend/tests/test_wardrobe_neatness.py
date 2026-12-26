"""Targeted unit & SQLite integration tests for pre-departure clothing neatness, config, assets, and AI state_note tracking.

Tests cover:
1. ``config.py``: ``DEFAULT_DRESS_TIDY_SECONDS`` / ``DEFAULT_DRESS_CHANGE_SECONDS`` env parsing,
   ``0.0`` disable, and invalid/non-finite fallback.
2. ``wardrobe_assets.py``: expanded ``_OUTFIT_PROCESSING_RE`` & high-precision ``has_explicit_outfit_state_cue``
   covering post-intimacy/daily disheveled, undressed, bath towel, wet, and redressing phrases.
3. ``wardrobe_ai.py``:
   - ``process_chat_outfit_turn`` prompt guidance for recording/clearing ``state_note``;
   - ``custom_change`` preserving ``wardrobe_item_id`` / ``category`` / ``description`` / ``visual_tags`` /
     ``accessories_text`` / ``locked_by_user`` when updating or explicitly clearing ``state_note``;
   - Gate 1.5 (``pre_decision`` and standalone ``decision_client``) never falsely skipping explicit
     disheveled/undressed/redressing turns while still skipping plain compliments.
4. ``wardrobe_neatness.py``:
   - ``is_home_place`` for Tide Town and custom worlds (including ``general``-role rooms inside a home);
   - Early exits (``same_room``, ``disabled``, ``no_outfit``, ``bath_exempt``);
   - Tiered classification (A: ``undressed`` -> ``dress_up``; B: ``disheveled`` -> ``tidy`` / upgraded
     ``change_outdoor``; C: unlocked ``sleepwear`` going external -> ``change_outdoor``, indoor clean allowed;
     D: bounded ``<= 2.5s`` fail-open ``decision_client`` fallback);
   - Negation & false-positive guardrails (already dressed / neat / no longer messy / hair-only wet);
   - Fast-summon duration caps, seasonal/weather-aware wardrobe selection, ``default_outfit`` fallback;
   - ``apply_outfit_neatness_plan`` atomic persistence (respects DB v16 CHECK, preserves ``locked_by_user``,
     idempotency after apply, race guard against mid-dressing manual outfit swap, optional WS broadcast);
   - Strict privacy log hygiene (no raw ``state_note``/``description``/``name`` leaked in logs).
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from app.config import (
    DEFAULT_DRESS_CHANGE_SECONDS,
    DEFAULT_DRESS_TIDY_SECONDS,
    MAX_DRESS_SECONDS,
    Settings,
)
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.llm.client import LLMResult
from app.llm.decision_client import DecisionAnswer, DecisionResult
from app.world.wardrobe_ai import process_chat_outfit_turn, resolve_chat_outfit_attribution
from app.world.wardrobe_assets import (
    OUTFIT_LOG_SOURCES,
    has_explicit_outfit_state_cue,
    needs_outfit_processing,
)
from app.world.wardrobe_neatness import (
    DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS,
    OutfitNeatnessPlan,
    apply_chat_reply_outfit_signal,
    apply_outfit_neatness_plan,
    apply_outfit_neatness_plan_detailed,
    evaluate_departure_neatness,
    is_home_place,
)
from app.world.wardrobe_store import (
    compute_outfit_fingerprint,
    create_wardrobe_item,
    delete_wardrobe_item,
    get_current_outfit,
    get_wardrobe_item,
    list_outfit_logs,
    set_outfit_lock,
    update_town_weather,
    wear_outfit,
    wear_outfit_if_unchanged,
)


# ---------------------------------------------------------------------------
# Helpers & Stubs
# ---------------------------------------------------------------------------


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class _StubChatLLM:
    """[STUB] Deterministic text LLM for process_chat_outfit_turn tests."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | Any,
        character_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": messages,
                "manifest": manifest,
                "character_id": character_id,
                "params": params,
            }
        )
        payload = self._payloads.pop(0) if self._payloads else {"changes": [], "gift": {"is_clothing_gift": False}}
        return LLMResult(
            content=json.dumps(payload, ensure_ascii=False),
            thought_content="",
            raw_reasoning="",
            model_id="stub-text-model",
            provider_id="stub-provider",
            trace_id=f"tr_llm_{len(self.calls)}",
            latency_ms=5,
        )


class _StubDecisionClient:
    """[STUB] Deterministic DecisionClient supporting normal replies, errors, and delays."""

    def __init__(
        self,
        *,
        active: bool = True,
        answers: dict[str, DecisionAnswer] | None = None,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.active = active
        self.answers = dict(answers or {})
        self.error = error
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []

    async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
        return self.active

    async def decide(
        self,
        *,
        purpose: str,
        state: str,
        questions: dict[str, Any],
        timeout_s: float | None = None,
        character_id: str | None = None,
        task: str | None = None,
    ) -> DecisionResult:
        self.calls.append(
            {
                "purpose": purpose,
                "state": state,
                "questions": questions,
                "timeout_s": timeout_s,
                "character_id": character_id,
                "task": task,
            }
        )
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return DecisionResult(
            answers=dict(self.answers),
            model_id="stub-decision",
            provider_id="stub-dec-provider",
            protocol="decision_systemone",
            trace_id=f"tr_dec_{len(self.calls)}",
        )


async def _init_db(tmp_path: Path) -> tuple[Settings, Database]:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    try:
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (
                    id, name, short_bio, persona_text,
                    default_routine_json, enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    "char_demo",
                    "角色甲",
                    "测试角色简介",
                    "测试角色人设文本",
                    json.dumps({"default_outfit": "米白色针织毛衣配浅蓝牛仔裤"}, ensure_ascii=False),
                    now,
                    now,
                ),
            )
    except Exception:
        await db.close()
        raise
    return settings, db


def _geo(room_id: str, place_id: str, room_role: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"room_id": room_id, "place_id": place_id}
    if room_role is not None:
        out["room_role"] = room_role
    return out


# ---------------------------------------------------------------------------
# 1. Config Parsing Tests
# ---------------------------------------------------------------------------


def test_config_dress_seconds_defaults_and_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RP_TOWN_DRESS_TIDY_SECONDS", raising=False)
    monkeypatch.delenv("RP_TOWN_DRESS_CHANGE_SECONDS", raising=False)
    cfg_default = Settings()
    assert cfg_default.dress_tidy_seconds == DEFAULT_DRESS_TIDY_SECONDS == 10.0
    assert cfg_default.dress_change_seconds == DEFAULT_DRESS_CHANGE_SECONDS == 18.0

    monkeypatch.setenv("RP_TOWN_DRESS_TIDY_SECONDS", "7.5")
    monkeypatch.setenv("RP_TOWN_DRESS_CHANGE_SECONDS", "14")
    cfg_custom = Settings()
    assert cfg_custom.dress_tidy_seconds == 7.5
    assert cfg_custom.dress_change_seconds == 14.0

    monkeypatch.setenv("RP_TOWN_DRESS_TIDY_SECONDS", "0")
    monkeypatch.setenv("RP_TOWN_DRESS_CHANGE_SECONDS", "0.0")
    cfg_zero = Settings()
    assert cfg_zero.dress_tidy_seconds == 0.0
    assert cfg_zero.dress_change_seconds == 0.0

    for bad in ("-3", "nan", "inf", "abc", "", str(MAX_DRESS_SECONDS + 1)):
        monkeypatch.setenv("RP_TOWN_DRESS_TIDY_SECONDS", bad)
        monkeypatch.setenv("RP_TOWN_DRESS_CHANGE_SECONDS", bad)
        cfg_bad = Settings()
        assert cfg_bad.dress_tidy_seconds == DEFAULT_DRESS_TIDY_SECONDS
        assert cfg_bad.dress_change_seconds == DEFAULT_DRESS_CHANGE_SECONDS

    monkeypatch.setenv("RP_TOWN_DRESS_TIDY_SECONDS", str(MAX_DRESS_SECONDS))
    monkeypatch.setenv("RP_TOWN_DRESS_CHANGE_SECONDS", str(MAX_DRESS_SECONDS))
    cfg_cap = Settings()
    assert cfg_cap.dress_tidy_seconds == MAX_DRESS_SECONDS
    assert cfg_cap.dress_change_seconds == MAX_DRESS_SECONDS


# ---------------------------------------------------------------------------
# 2. Wardrobe Assets Regex & State-Cue Gating Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase",
    [
        "你现在衣服不整，先理一下吧",
        "她脸红红的，衣衫不整地靠在床边",
        "刚洗完澡只裹着浴巾",
        "外面下大雨，浑身湿透了",
        "衬衫扣子解开了两颗，领口散开着",
        "肩带滑落下来了",
        "裙摆撩起，半褪着外衣",
        "把衣服整理好、系好扣子再出门吧",
        "她赶紧穿回外套拉好拉链",
        "没穿衣服呢，别推门",
    ],
)
def test_wardrobe_assets_processing_and_state_cue_matches(phrase: str) -> None:
    matched, _reason = needs_outfit_processing(phrase, [], False)
    assert matched is True
    assert has_explicit_outfit_state_cue(phrase, []) is True


@pytest.mark.parametrize(
    "phrase",
    [
        "你今天这件连衣裙很好看",
        "裙子真漂亮",
        "明天我们去咖啡馆看书吧",
        "晚饭想吃什么？",
    ],
)
def test_wardrobe_assets_state_cue_rejects_compliments_and_smalltalk(phrase: str) -> None:
    assert has_explicit_outfit_state_cue(phrase, []) is False


# ---------------------------------------------------------------------------
# 3. wardrobe_ai.py: custom_change Preservation & Gate 1.5 Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_outfit_turn_custom_change_preserves_base_and_clears_state_note(
    tmp_path: Path,
) -> None:
    settings, db = await _init_db(tmp_path)
    try:
        hub = _RecordingWSHub()
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="浅蓝格纹衬衫套装",
            category="homewear",
            description="浅蓝细格纹棉质衬衫搭配米白休闲长裤",
            visual_tags="light blue plaid shirt, cream trousers",
            seasons=["spring", "autumn"],
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            accessories_text="细银手链",
            source="manual",
            locked_by_user=True,
        )

        # Turn 1: LLM echoes original name & description and sets disheveled state_note;
        # even if pre_decision mistakenly returns has_outfit_change=False, explicit state cue bypasses skip!
        llm_1 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "wardrobe_item_id": None,
                            "name": "浅蓝格纹衬衫套装",
                            "category": "outdoor",
                            "description": "浅蓝细格纹棉质衬衫搭配米白休闲长裤",
                            "visual_tags": "",
                            "accessories_text": "",
                            "state_note": "衣衫不整，领口扣子解开了两颗",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_1 = await process_chat_outfit_turn(
            db,
            llm_1,
            settings,
            hub,
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=101,
            user_text="你衬衫扣子解开了，衣衫不整的",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "唔…刚才闹得太乱了"}],
            pre_decision={"has_outfit_change": False, "has_text_gift": False, "trace_id": "tr_false_neg"},
        )
        assert res_1["processed"] is True
        assert len(llm_1.calls) == 1
        assert "state_note" in llm_1.calls[0]["system_prompt"]
        assert "空字符串" in llm_1.calls[0]["system_prompt"]

        cur_1 = await get_current_outfit(db, "char_demo")
        assert cur_1 is not None
        assert cur_1["wardrobe_item_id"] == item["id"]
        assert cur_1["category"] == "homewear"
        assert cur_1["description"] == "浅蓝细格纹棉质衬衫搭配米白休闲长裤"
        assert cur_1["visual_tags"] == "light blue plaid shirt, cream trousers"
        assert cur_1["accessories_text"] == "细银手链"
        assert cur_1["state_note"] == "衣衫不整，领口扣子解开了两颗"
        assert cur_1["locked_by_user"] is True

        # Turn 2: Character tidies clothes -> LLM emits custom_change with ONLY state_note=""
        # Standalone decision_client returning low noul must STILL not skip explicit tidying cue!
        dec_low = _StubDecisionClient(
            active=True,
            answers={
                "has_outfit_change": DecisionAnswer(type="noul", noul=0.10),
                "has_text_gift": DecisionAnswer(type="noul", noul=0.05),
            },
        )
        llm_2 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "state_note": "",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_2 = await process_chat_outfit_turn(
            db,
            llm_2,
            settings,
            hub,
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=102,
            user_text="先把衣服整理好、系好扣子吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "好，我把扣子扣好了"}],
            decision_client=dec_low,
        )
        assert res_2["processed"] is True
        assert len(llm_2.calls) == 1
        assert len(dec_low.calls) == 1
        assert "disheveled" in dec_low.calls[0]["questions"]["has_outfit_change"].instructions.lower()

        cur_2 = await get_current_outfit(db, "char_demo")
        assert cur_2 is not None
        assert cur_2["wardrobe_item_id"] == item["id"]
        assert cur_2["category"] == "homewear"
        assert cur_2["accessories_text"] == "细银手链"
        assert cur_2["state_note"] == ""
        assert cur_2["locked_by_user"] is True

        # Turn 3: Plain compliment with pre_decision=False STILL skips cleanly (0 LLM calls)
        llm_3 = _StubChatLLM([])
        res_3 = await process_chat_outfit_turn(
            db,
            llm_3,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=103,
            user_text="你今天这件衬衫很好看",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "谢谢夸奖"}],
            pre_decision={"has_outfit_change": False, "has_text_gift": False, "trace_id": "tr_compliment"},
        )
        assert res_3["processed"] is False
        assert res_3["skipped_reason"] == "decision_no_outfit_change"
        assert len(llm_3.calls) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. wardrobe_neatness.py: Home Recognition, Exemptions & Early Returns
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_is_home_place_tide_town_and_custom_world(tmp_path: Path) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        assert await is_home_place(db, "home") is True
        assert await is_home_place(db, "cafe") is False
        assert await is_home_place(db, "park", room_role="public") is False

        # Custom residential place with non-'home' ID and a general-role study room inside it
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, map_x, map_y, category, sort_order, enabled, created_at)
                VALUES ('villa_west', '西山别墅', '自定义住宅', 30.0, 30.0, 'residential', 20, 1, ?)
                """,
                (now,),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, room_x, room_y, sort_order, enabled, created_at, room_role)
                VALUES
                  ('villa_bedroom', 'villa_west', '主卧', '', 30.0, 30.0, 1, 1, ?, 'user_bedroom'),
                  ('villa_study', 'villa_west', '书房', '', 60.0, 30.0, 2, 1, ?, 'general'),
                  ('villa_bath', 'villa_west', '主卫', '', 70.0, 70.0, 3, 1, ?, 'bath')
                """,
                (now, now, now),
            )
        assert await is_home_place(db, "villa_west") is True
        assert await is_home_place(db, "villa_west", room_role="general") is True

        # Going from custom home bedroom -> custom home bath is bath_exempt even when undressed
        await wear_outfit(
            db,
            "char_demo",
            name="浴巾",
            description="只裹着一条白色浴巾",
            category="homewear",
            source="chat_change",
        )
        plan_bath = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("villa_bedroom", "villa_west"),
            _geo("villa_bath", "villa_west"),
        )
        assert plan_bath.needs_dressing is False
        assert plan_bath.reason == "bath_exempt"

        # Going from custom home bath -> custom home study in a bath towel MUST dress_up!
        plan_leave_bath = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("villa_bath", "villa_west"),
            _geo("villa_study", "villa_west"),
        )
        assert plan_leave_bath.needs_dressing is True
        assert plan_leave_bath.mode == "dress_up"
        assert plan_leave_bath.reason == "undressed"

        # Coming from external cafe -> home_bath is NOT bath_exempt!
        plan_ext_to_bath = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("cafe_bar", "cafe", "public"),
            _geo("home_bath", "home", "bath"),
        )
        assert plan_ext_to_bath.needs_dressing is True
        assert plan_ext_to_bath.mode == "dress_up"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_early_returns_same_room_disabled_and_no_outfit(tmp_path: Path) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        # No outfit yet
        p_no = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert p_no.needs_dressing is False
        assert p_no.reason == "no_outfit"

        await wear_outfit(
            db,
            "char_demo",
            name="白衬衫",
            description="棉质白衬衫",
            category="outdoor",
            state_note="衣衫不整，扣子解开",
            source="chat_change",
        )

        # Same room
        p_same = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
        )
        assert p_same.needs_dressing is False
        assert p_same.reason == "same_room"

        # Both timers disabled
        p_disabled = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            tidy_seconds=0.0,
            change_seconds=0.0,
        )
        assert p_disabled.needs_dressing is False
        assert p_disabled.reason == "disabled"

        # Only tidy_seconds disabled when mode is tidy -> disabled
        p_tidy_off = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            tidy_seconds=0.0,
            change_seconds=18.0,
        )
        assert p_tidy_off.needs_dressing is False
        assert p_tidy_off.reason == "disabled"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Negation & False-Positive Guardrail Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state_note,description",
    [
        ("已经穿好衣服了", "米白色针织开衫配牛仔裤"),
        ("衣冠整齐，心情很好", "浅灰卫衣与休闲长裤"),
        ("穿戴整齐准备出门", "格子连衣裙"),
        ("不再衣衫不整", "棉质白衬衫配半身裙"),
        ("衣服没有凌乱", "浅蓝色长袖衬衫"),
        ("扣子都系好了", "双排扣风衣配长裤"),
        ("扣子没解开，领口已理好", "白色棉质衬衫"),
        ("把扣子解开后又重新系好了", "杏色针织开衫"),
        ("并非裸露，穿着厚实外套", "驼色毛呢大衣"),
        ("不是没穿衣服，已经换好常服", "卡其色休闲外套"),
        ("头发湿漉漉", "干爽的米白家居卫衣"),
        ("换下浴巾穿上了连衣裙", "碎花长裙"),
        ("", "米白色针织开衫，带珍珠扣子与细褶百褶裙，露肩剪裁"),
    ],
)
async def test_negated_and_clean_descriptions_never_false_positive(
    tmp_path: Path,
    state_note: str,
    description: str,
) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        await wear_outfit(
            db,
            "char_demo",
            name="日常穿搭",
            description=description,
            category="outdoor",
            state_note=state_note,
            source="manual",
        )
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_bar", "cafe", "public"),
        )
        assert plan.needs_dressing is False, f"Unexpected trigger for state_note={state_note!r}, desc={description!r}: {plan}"
        assert plan.reason == "clean"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Tiered Classification (A / B / C / D) & Outfit Selection Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_category_a_undressed_re_wear_and_fallback_selection(tmp_path: Path) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        outdoor_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="焦糖风衣套装",
            category="outdoor",
            description="焦糖色中长风衣配米白针织内搭与长裤",
            visual_tags="camel trench coat, cream knit top, trousers",
            seasons=["spring", "summer", "autumn", "winter"],
            weather_tags=["微风", "晴朗"],
            is_favorite=True,
        )

        # Case 1: Wearing an unlocked valid wardrobe item that was taken off (state_note="没穿衣服") -> re-wear same item
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=outdoor_item["id"],
            state_note="刚才脱掉了，现在没穿衣服",
            source="chat_change",
            locked_by_user=False,
        )
        plan_rewear = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            source="schedule",
        )
        assert plan_rewear.needs_dressing is True
        assert plan_rewear.mode == "dress_up"
        assert plan_rewear.reason == "undressed"
        assert plan_rewear.label == "正在穿好衣服"
        assert plan_rewear.duration_sec == 18.0
        assert plan_rewear.target_action == "wear_wardrobe_item"
        assert plan_rewear.target_wardrobe_item_id == outdoor_item["id"]
        assert plan_rewear.preserve_locked_by_user is False

        # Case 2: Only in underwear / towel with no wardrobe_item_id -> picks outdoor item + fast summon cap
        await wear_outfit(
            db,
            "char_demo",
            name="贴身内衣",
            description="只穿内衣靠在窗边",
            category="homewear",
            source="chat_change",
        )
        plan_fast = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_bar", "cafe", "public"),
            source="invite",
            change_seconds=18.0,
        )
        assert plan_fast.needs_dressing is True
        assert plan_fast.mode == "dress_up"
        assert plan_fast.duration_sec == DEFAULT_FAST_SUMMON_DRESS_MAX_SECONDS == 10.0
        assert plan_fast.target_action == "wear_wardrobe_item"
        assert plan_fast.target_wardrobe_item_id == outdoor_item["id"]

        # Case 3: Empty wardrobe -> falls back to character's default_routine_json.default_outfit
        await delete_wardrobe_item(db, _settings, outdoor_item["id"])
        plan_default = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("park_lake", "park", "public"),
        )
        assert plan_default.needs_dressing is True
        assert plan_default.mode == "dress_up"
        assert plan_default.target_action == "wear_default_outdoor"
        assert plan_default.target_outfit_description == "米白色针织毛衣配浅蓝牛仔裤"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_category_b_disheveled_tidy_mixed_clause_and_upgrade(tmp_path: Path) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        outdoor_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="日常牛仔外套",
            category="outdoor",
            description="水洗牛仔外套配白T恤与帆布鞋",
            seasons=["spring", "summer", "autumn", "winter"],
        )
        sleep_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="奶白丝质睡裙",
            category="sleepwear",
            description="柔软奶白色吊带丝质睡裙",
            seasons=["spring", "summer", "autumn", "winter"],
        )

        # Mixed clause: hair dried, BUT collar still open -> tidy (fast summon capped at 6.0)
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=outdoor_item["id"],
            accessories_text="琥珀耳钉",
            state_note="头发擦干了，但衣领依然散开着",
            source="chat_change",
            locked_by_user=True,
        )
        plan_tidy = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            source="move_tag",
            tidy_seconds=10.0,
        )
        assert plan_tidy.needs_dressing is True
        assert plan_tidy.mode == "tidy"
        assert plan_tidy.reason == "disheveled"
        assert plan_tidy.label == "正在整理衣衫"
        assert plan_tidy.duration_sec == 6.0
        assert plan_tidy.target_action == "clear_state_note"
        assert plan_tidy.preserve_locked_by_user is True

        # Unlocked disheveled sleepwear going external -> upgrades to change_outdoor!
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=sleep_item["id"],
            state_note="肩带滑落，裙摆凌乱",
            source="chat_change",
            locked_by_user=False,
        )
        plan_upgrade = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_window", "cafe", "public"),
        )
        assert plan_upgrade.needs_dressing is True
        assert plan_upgrade.mode == "change_outdoor"
        assert plan_upgrade.reason == "sleepwear_outdoor"
        assert plan_upgrade.label == "正在换外出装"
        assert plan_upgrade.target_wardrobe_item_id == outdoor_item["id"]

        # Locked disheveled sleepwear going external -> stays tidy & preserves user lock!
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=sleep_item["id"],
            state_note="肩带滑落，裙摆凌乱",
            source="manual",
            locked_by_user=True,
        )
        plan_locked = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_window", "cafe", "public"),
        )
        assert plan_locked.needs_dressing is True
        assert plan_locked.mode == "tidy"
        assert plan_locked.target_action == "clear_state_note"
        assert plan_locked.preserve_locked_by_user is True
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_category_c_sleepwear_outdoor_vs_indoor_and_weather_scoring(tmp_path: Path) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        await update_town_weather(db, "小雨微凉")
        await create_wardrobe_item(
            db,
            "char_demo",
            name="晴日薄纱裙",
            category="outdoor",
            description="浅粉色轻薄碎花连衣裙",
            seasons=["spring", "summer", "autumn", "winter"],
            weather_tags=["晴朗", "暖阳"],
        )
        rainy_outdoor = await create_wardrobe_item(
            db,
            "char_demo",
            name="防水风衣套装",
            category="outdoor",
            description="浅卡其防水长风衣配短靴",
            seasons=["spring", "summer", "autumn", "winter"],
            weather_tags=["小雨", "微凉"],
        )
        await create_wardrobe_item(
            db,
            "char_demo",
            name="珍珠发夹",
            category="accessory",
            description="白色珍珠发夹",
        )
        sleep_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="法兰绒睡衣",
            category="sleepwear",
            description="柔软格子法兰绒睡衣套装",
        )

        # Clean sleepwear moving indoors (bedroom -> kitchen) -> allowed directly!
        await wear_outfit(db, "char_demo", wardrobe_item_id=sleep_item["id"], source="manual", locked_by_user=False)
        plan_indoor = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_kitchen", "home", "kitchen"),
        )
        assert plan_indoor.needs_dressing is False
        assert plan_indoor.reason == "clean"

        # Clean unlocked sleepwear leaving home to cafe -> change_outdoor picking weather-matched outdoor item!
        plan_out = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_bar", "cafe", "public"),
        )
        assert plan_out.needs_dressing is True
        assert plan_out.mode == "change_outdoor"
        assert plan_out.reason == "sleepwear_outdoor"
        assert plan_out.label == "正在换外出装"
        assert plan_out.target_wardrobe_item_id == rainy_outdoor["id"]

        # Locked sleepwear leaving home -> respects lock, does not force change
        await wear_outfit(db, "char_demo", wardrobe_item_id=sleep_item["id"], source="manual", locked_by_user=True)
        plan_locked = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_bar", "cafe", "public"),
        )
        assert plan_locked.needs_dressing is False
        assert plan_locked.reason == "clean"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_category_d_decision_fallback_and_fail_open(tmp_path: Path) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        await wear_outfit(
            db,
            "char_demo",
            name="白衬衫",
            description="棉质长袖白衬衫配半裙",
            category="outdoor",
            state_note="衣角被蹭歪还沾着褶印",
            source="chat_change",
        )

        # Active decision client flags disheveled -> decision_disheveled
        dec_yes = _StubDecisionClient(
            active=True,
            answers={"needs_tidy": DecisionAnswer(type="noul", noul=0.85)},
        )
        plan_yes = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            decision_client=dec_yes,
        )
        assert plan_yes.needs_dressing is True
        assert plan_yes.mode == "tidy"
        assert plan_yes.reason == "decision_disheveled"
        assert len(dec_yes.calls) == 1
        assert dec_yes.calls[0]["timeout_s"] <= 2.5

        # Active decision client says clean -> clean
        dec_no = _StubDecisionClient(
            active=True,
            answers={"needs_tidy": DecisionAnswer(type="noul", noul=0.12)},
        )
        plan_no = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            decision_client=dec_no,
        )
        assert plan_no.needs_dressing is False
        assert plan_no.reason == "clean"

        # Upstream error -> fail-open clean
        dec_err = _StubDecisionClient(active=True, error=RuntimeError("decision timeout"))
        plan_err = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            decision_client=dec_err,
        )
        assert plan_err.needs_dressing is False
        assert plan_err.reason == "clean"

        # Empty state_note -> decision_client MUST NOT be invoked
        await wear_outfit(
            db,
            "char_demo",
            name="白衬衫",
            description="棉质长袖白衬衫配半裙",
            category="outdoor",
            state_note="",
            source="manual",
        )
        dec_unused = _StubDecisionClient(
            active=True,
            answers={"needs_tidy": DecisionAnswer(type="noul", noul=0.99)},
        )
        plan_empty = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            decision_client=dec_unused,
        )
        assert plan_empty.needs_dressing is False
        assert len(dec_unused.calls) == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. apply_outfit_neatness_plan: DB Persistence, Race Guard, Idempotency & Privacy Logs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_apply_plan_persists_atomically_preserves_lock_and_respects_race_guard(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        caplog.set_level(logging.DEBUG, logger="app.world.wardrobe_neatness")
        hub = _RecordingWSHub()

        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="米白针织套装",
            category="outdoor",
            description="米白色针织毛衣配格纹长裙",
            visual_tags="cream knit sweater, plaid long skirt",
            seasons=["spring", "autumn", "winter"],
        )
        secret_note = "衣衫不整，扣子解开，PRIVATE_NOTE_TOKEN_XYZ"
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            accessories_text="珍珠项链",
            state_note=secret_note,
            source="chat_change",
            locked_by_user=True,
        )

        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is True
        assert plan.mode == "tidy"

        # Apply WITH ws_hub -> writes to DB cleanly (no IntegrityError!), preserves lock & accessories, clears state_note
        evt = await apply_outfit_neatness_plan(db, "char_demo", plan, ws_hub=hub, source="auto_dress")
        assert evt is not None
        assert evt["character_id"] == "char_demo"
        assert evt["source"] == "auto_dress"
        assert evt["dress_mode"] == "tidy"
        assert evt["dress_reason"] == "disheveled"
        assert evt["current_outfit"]["wardrobe_item_id"] == item["id"]
        assert evt["current_outfit"]["accessories_text"] == "珍珠项链"
        assert evt["current_outfit"]["state_note"] == ""
        assert evt["current_outfit"]["locked_by_user"] is True
        assert len(hub.events) == 1
        assert hub.events[0][0] == "outfit.updated"

        # Verify DB log used a schema-valid source in OUTFIT_LOG_SOURCES
        logs = await list_outfit_logs(db, "char_demo", limit=5)
        assert logs
        assert logs[0]["source"] in OUTFIT_LOG_SOURCES
        assert logs[0]["state_note"] == ""

        # Idempotency check: re-evaluating immediately after apply MUST return needs_dressing=False
        re_plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert re_plan.needs_dressing is False
        assert re_plan.reason == "clean"

        # Privacy log hygiene: secret_note & outfit description MUST NOT appear in any log record
        for rec in caplog.records:
            msg = rec.getMessage()
            assert "PRIVATE_NOTE_TOKEN_XYZ" not in msg
            assert "扣子解开" not in msg
            assert "米白色针织毛衣" not in msg

        # Race guard: user manually changes to a clean outfit mid-dressing -> apply skips overwrite!
        sleep_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="蓝条纹睡衣",
            category="sleepwear",
            description="纯棉蓝白条纹睡衣",
        )
        manual_clean = await create_wardrobe_item(
            db,
            "char_demo",
            name="酒红大衣",
            category="outdoor",
            description="修身酒红色羊毛大衣",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=sleep_item["id"], source="manual", locked_by_user=False)
        plan_change = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_bar", "cafe", "public"),
        )
        assert plan_change.needs_dressing is True
        assert plan_change.mode == "change_outdoor"

        # Simulate user manually switching to酒红大衣 before dressing timer completes
        await wear_outfit(db, "char_demo", wardrobe_item_id=manual_clean["id"], source="manual", locked_by_user=False)
        hub_after = _RecordingWSHub()
        skipped = await apply_outfit_neatness_plan(db, "char_demo", plan_change, ws_hub=hub_after)
        assert skipped is None
        assert len(hub_after.events) == 0
        latest = await get_current_outfit(db, "char_demo")
        assert latest is not None
        assert latest["wardrobe_item_id"] == manual_clean["id"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_apply_plan_without_ws_hub_and_custom_disheveled_description_idempotency(
    tmp_path: Path,
) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        # Non-wardrobe custom outfit whose description itself had a disheveled clause
        await wear_outfit(
            db,
            "char_demo",
            name="白衬衫配黑裙",
            description="白衬衫配黑裙，领口散开，衣衫凌乱",
            category="outdoor",
            state_note="",
            source="chat_change",
        )
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is True
        assert plan.mode == "tidy"

        # ws_hub=None returns payload without broadcasting
        evt = await apply_outfit_neatness_plan(db, "char_demo", plan, ws_hub=None)
        assert evt is not None
        assert evt["current_outfit"]["state_note"] == ""

        # Re-evaluating after apply MUST be clean (no infinite re-tidy loop)
        re_plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert re_plan.needs_dressing is False
        assert re_plan.reason == "clean"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_decision_timeout_fail_open_and_deleted_target_item_degradation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.world.wardrobe_neatness as wn

    settings, db = await _init_db(tmp_path)
    try:
        # 1. Decision timeout fail-open (use short timeout in test so test finishes in <0.2s)
        monkeypatch.setattr(wn, "_DECISION_NEATNESS_TIMEOUT_S", 0.05)
        await wear_outfit(
            db,
            "char_demo",
            name="白衬衫",
            description="日常棉质白衬衫",
            category="outdoor",
            state_note="衣摆略显皱褶需要确认",
            source="chat_change",
        )
        dec_slow = _StubDecisionClient(
            active=True,
            answers={"needs_tidy": DecisionAnswer(type="noul", noul=0.95)},
            delay_s=0.5,
        )
        plan_timeout = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            decision_client=dec_slow,
        )
        assert plan_timeout.needs_dressing is False
        assert plan_timeout.reason == "clean"

        # 2. Target wardrobe item deleted between evaluate and apply -> degrades safely without crashing
        outdoor_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="卡其外套",
            category="outdoor",
            description="卡其色休闲外套配牛仔裤",
            seasons=["spring", "summer", "autumn", "winter"],
        )
        sleep_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="浅粉睡衣",
            category="sleepwear",
            description="纯棉浅粉色睡衣套装",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=sleep_item["id"], source="manual", locked_by_user=False)
        plan_out = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_bar", "cafe", "public"),
        )
        assert plan_out.target_wardrobe_item_id == outdoor_item["id"]

        await delete_wardrobe_item(db, settings, outdoor_item["id"])
        evt = await apply_outfit_neatness_plan(db, "char_demo", plan_out, ws_hub=None)
        assert evt is not None
        assert evt["current_outfit"]["wardrobe_item_id"] is None
        assert evt["current_outfit"]["name"] == "卡其外套"
        assert evt["current_outfit"]["state_note"] == ""
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 8. Codex R1 Regression Suite (P0-02, P1-04, P1-05, P1-06, P1-07, P1-09, P2-04)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state_note,expected_needs_dressing",
    [
        ("已经穿好衣服", False),
        ("扣子没解开", False),
        ("头发湿漉漉", False),
        ("没解开扣子", False),
        ("头发湿漉漉的", False),
        ("衣衫不整，已经整理好了", False),
        ("衣服还没穿好", True),
        ("扣子还没扣好", True),
        ("拉链还没拉好", True),
        ("裙摆还没理好", True),
        ("已经穿好衣服仍然衣衫不整", True),
        ("已经穿好衣服但扣子解开", True),
        # Bonus multi-object & reverse-order checks
        ("发梢有点湿", False),
        ("扣子没系好，裙摆已经理好了", True),
        ("扣子解开了，现在已经重新扣好了", False),
        ("头发湿漉漉的，衣衫湿透了", True),
        ("没穿衣服，头发已经擦干了", True),
        # Obligation / future-intent modal phrases MUST NOT falsely clear prior disheveled state (#1200)
        ("衣衫不整，需要整理好衣服再出门", True),
        ("衣衫不整需要整理好衣服再出门", True),
        ("领口敞开，得先整理好衣服再出去", True),
        ("扣子松了，要系好扣子", True),
        ("扣子松了，先把扣子系好再走", True),
        ("衣衫不整，准备整理好衣服", True),
    ],
)
async def test_p1_04_all_twelve_codex_counterexamples_and_temporal_order(
    tmp_path: Path,
    state_note: str,
    expected_needs_dressing: bool,
) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        await wear_outfit(
            db,
            "char_demo",
            name="日常衬衫",
            description="浅蓝色棉质长袖衬衫与卡其长裤",
            category="outdoor",
            state_note=state_note,
            source="chat_change",
        )
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is expected_needs_dressing, (
            f"state_note={state_note!r}: expected {expected_needs_dressing}, got {plan}"
        )
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "扣子松了",
        "领口微敞",
        "肩带已经滑落",
        "裙摆被掀起",
    ],
)
async def test_p1_05a_shared_vocabulary_aligns_gate0_gate15_and_departure(
    tmp_path: Path,
    phrase: str,
) -> None:
    matched, gate_reason = needs_outfit_processing(phrase, [], False)
    assert matched is True
    # P1-09: gate_reason MUST be a stable enum without concatenating raw user text
    assert gate_reason == "user_keyword"
    assert phrase not in gate_reason
    assert has_explicit_outfit_state_cue(phrase, []) is True

    _settings, db = await _init_db(tmp_path)
    try:
        await wear_outfit(
            db,
            "char_demo",
            name="连衣裙",
            description="米色纯棉连衣裙",
            category="outdoor",
            state_note=phrase,
            source="chat_change",
        )
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is True
        assert plan.mode == "tidy"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t04_real_barrier_atomic_cas_blocks_mid_apply_manual_lock_and_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[T04] True asyncio.Event interleaving between neatness pre-read and SQLite write_transaction."""
    import app.world.wardrobe_neatness as wn

    _settings, db = await _init_db(tmp_path)
    try:
        item_a = await create_wardrobe_item(
            db,
            "char_demo",
            name="白衬衫套装",
            category="outdoor",
            description="干净纯白棉质衬衫与休闲裤",
            seasons=["spring", "summer", "autumn", "winter"],
        )
        item_b = await create_wardrobe_item(
            db,
            "char_demo",
            name="深蓝卫衣套装",
            category="outdoor",
            description="藏青连帽卫衣配牛仔裤",
            seasons=["spring", "summer", "autumn", "winter"],
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item_a["id"],
            state_note="衣衫不整，扣子解开",
            source="chat_change",
            locked_by_user=False,
        )
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is True
        assert plan.expected_fingerprint != ""

        entered_pre_write = asyncio.Event()
        release_apply = asyncio.Event()
        orig_get_item = wn.get_wardrobe_item

        async def _barrier_get_item(*args: Any, **kwargs: Any) -> Any:
            res = await orig_get_item(*args, **kwargs)
            entered_pre_write.set()
            await release_apply.wait()
            return res

        monkeypatch.setattr(wn, "get_wardrobe_item", _barrier_get_item)

        hub = _RecordingWSHub()
        apply_task = asyncio.create_task(
            apply_outfit_neatness_plan_detailed(db, "char_demo", plan, ws_hub=hub)
        )
        await asyncio.wait_for(entered_pre_write.wait(), timeout=2.0)

        # While apply_outfit_neatness_plan is paused AFTER reading latest_outfit and BEFORE write_transaction:
        # user manually switches to item_b AND locks it!
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item_b["id"],
            source="manual",
            locked_by_user=True,
        )
        release_apply.set()

        status, payload = await apply_task
        assert status == "skipped_changed"
        assert payload is None
        assert len(hub.events) == 0

        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_b["id"]
        assert cur["locked_by_user"] is True
        assert cur["state_note"] == ""
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p0_02_locked_outfit_priority_never_silently_replaces_or_unlocks(
    tmp_path: Path,
) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        item_out = await create_wardrobe_item(
            db,
            "char_demo",
            name="驼色大衣",
            category="outdoor",
            description="修身驼色毛呢大衣",
            seasons=["spring", "summer", "autumn", "winter"],
        )
        # Case A: User locked an outfit whose base itself is only a towel -> must NOT swap or unlock!
        await wear_outfit(
            db,
            "char_demo",
            name="白色浴巾",
            description="只裹着一条白色浴巾",
            category="homewear",
            source="manual",
            locked_by_user=True,
        )
        plan_locked_towel = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan_locked_towel.needs_dressing is False

        # Even if a synthetic dress_up plan without CAS metadata is passed against a locked outfit -> skipped_locked!
        synthetic_plan = OutfitNeatnessPlan(
            needs_dressing=True,
            mode="dress_up",
            reason="undressed",
            label="正在穿好衣服",
            duration_sec=10.0,
            target_action="wear_wardrobe_item",
            target_wardrobe_item_id=item_out["id"],
            target_outfit_name=item_out["name"],
            target_outfit_category="outdoor",
            target_outfit_description=item_out["description"],
            preserve_locked_by_user=False,
        )
        status, payload = await apply_outfit_neatness_plan_detailed(db, "char_demo", synthetic_plan)
        assert status == "skipped_locked"
        assert payload is None
        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["locked_by_user"] is True
        assert cur["name"] == "白色浴巾"

        # Case B: Locked valid wardrobe item whose state_note became undressed -> tidy SAME item, keep lock & wear_count!
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item_out["id"],
            state_note="没穿衣服，大衣搭在椅背上",
            source="chat_change",
            locked_by_user=True,
        )
        wc_before = (await get_wardrobe_item(db, item_out["id"]))["wear_count"]
        plan_same = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan_same.needs_dressing is True
        assert plan_same.mode == "dress_up"
        assert plan_same.target_action == "clear_state_note"
        assert plan_same.preserve_locked_by_user is True

        status2, payload2 = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan_same)
        assert status2 == "applied"
        assert payload2 is not None
        assert payload2["current_outfit"]["wardrobe_item_id"] == item_out["id"]
        assert payload2["current_outfit"]["locked_by_user"] is True
        assert payload2["current_outfit"]["state_note"] == ""
        wc_after = (await get_wardrobe_item(db, item_out["id"]))["wear_count"]
        assert wc_after == wc_before
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t05_slow_chat_llm_extraction_never_overwrites_newer_manual_outfit(
    tmp_path: Path,
) -> None:
    """[T05] Barrier during LLM extraction while user manually switches outfit -> CAS skips stale write."""
    settings, db = await _init_db(tmp_path)
    try:
        item_old = await create_wardrobe_item(
            db,
            "char_demo",
            name="旧白衬衫",
            category="outdoor",
            description="旧款棉质白衬衫",
        )
        item_manual = await create_wardrobe_item(
            db,
            "char_demo",
            name="全新风衣",
            category="outdoor",
            description="用户刚手动换上的全新风衣",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_old["id"], source="manual", locked_by_user=False)

        llm_started = asyncio.Event()
        llm_release = asyncio.Event()

        class _BarrierLLM:
            async def complete(self, **kwargs: Any) -> LLMResult:
                llm_started.set()
                await llm_release.wait()
                return LLMResult(
                    content=json.dumps(
                        {
                            "changes": [
                                {
                                    "character_id": "char_demo",
                                    "action": "custom_change",
                                    "name": "旧白衬衫",
                                    "description": "旧款棉质白衬衫",
                                    "state_note": "衣衫不整，扣子松了",
                                }
                            ],
                            "gift": {"is_clothing_gift": False},
                        },
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    model_id="stub",
                    provider_id="stub",
                    trace_id="tr_t05",
                    latency_ms=10,
                )

        hub = _RecordingWSHub()
        turn_task = asyncio.create_task(
            process_chat_outfit_turn(
                db,
                _BarrierLLM(),
                settings,
                hub,
                room_key="in_person:home_living",
                room_char_ids=["char_demo"],
                trigger_message_id=505,
                user_text="你扣子松了，衣服有点不整",
                reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "呀，扣子松了"}],
            )
        )
        await asyncio.wait_for(llm_started.wait(), timeout=2.0)

        # User manually changes to item_manual and locks it while LLM is in flight
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_manual["id"], source="manual", locked_by_user=True)
        llm_release.set()

        res = await turn_task
        assert res["processed"] is True
        assert res["changes"] == []
        assert len(hub.events) == 0

        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_manual["id"]
        assert cur["locked_by_user"] is True
        assert cur["state_note"] == ""
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t14_slow_decision_route_check_respects_single_total_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[T14] Slow has_active_decision_route exceeds overall 2.5s budget -> aborts without calling decide()."""
    import app.world.wardrobe_neatness as wn

    _settings, db = await _init_db(tmp_path)
    try:
        monkeypatch.setattr(wn, "_DECISION_NEATNESS_TIMEOUT_S", 0.06)
        await wear_outfit(
            db,
            "char_demo",
            name="白衬衫",
            description="日常棉质白衬衫",
            category="outdoor",
            state_note="衣摆略显皱褶需要确认",
            source="chat_change",
        )

        class _SlowRouteDecisionClient:
            def __init__(self) -> None:
                self.decide_called = False

            async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
                await asyncio.sleep(0.4)
                return True

            async def decide(self, **kwargs: Any) -> DecisionResult:
                self.decide_called = True
                return DecisionResult(
                    answers={"needs_tidy": DecisionAnswer(type="noul", noul=0.99)},
                    model_id="stub",
                    provider_id="stub",
                    protocol="decision_systemone",
                    trace_id="tr_slow_route",
                )

        dec = _SlowRouteDecisionClient()
        t0 = asyncio.get_running_loop().time()
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            decision_client=dec,
        )
        elapsed = asyncio.get_running_loop().time() - t0
        assert plan.needs_dressing is False
        assert plan.reason == "clean"
        assert dec.decide_called is False
        assert elapsed < 0.30
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t16_phone_group_second_character_self_tidy_attribution(
    tmp_path: Path,
) -> None:
    """[T16] phone:group must NOT collapse to char_ids[0]; 2nd char self-reported tidy persists cleanly."""
    settings, db = await _init_db(tmp_path)
    try:
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO characters (id, name, short_bio, persona_text, default_routine_json, enabled, created_at, updated_at)
                VALUES ('char_beta', '角色乙', '测试角色乙', '测试人设乙', '{}', 1, ?, ?)
                """,
                (now, now),
            )

        # Attribution check: phone:group with 2 chars without explicit naming -> ambiguous=True (for gifts), NOT char_ids[:1]
        amb, targets, reason = resolve_chat_outfit_attribution(
            "phone:group",
            [{"id": "char_demo", "name": "角色甲"}, {"id": "char_beta", "name": "角色乙"}],
            "大家都收拾好准备出门吧",
        )
        assert amb is True
        assert targets == []

        # phone:dm:char_beta targets char_beta specifically
        amb_dm, targets_dm, _ = resolve_chat_outfit_attribution(
            "phone:dm:char_beta",
            [{"id": "char_demo", "name": "角色甲"}, {"id": "char_beta", "name": "角色乙"}],
            "快点整理一下",
        )
        assert amb_dm is False
        assert targets_dm == ["char_beta"]

        item_beta = await create_wardrobe_item(
            db,
            "char_beta",
            name="浅灰针织衫",
            category="outdoor",
            description="柔软浅灰针织开衫配长裤",
        )
        await wear_outfit(
            db,
            "char_beta",
            wardrobe_item_id=item_beta["id"],
            state_note="衣衫不整，扣子松了",
            source="chat_change",
            locked_by_user=False,
        )

        llm = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_beta",
                            "action": "custom_change",
                            "state_note": "",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        hub = _RecordingWSHub()
        res = await process_chat_outfit_turn(
            db,
            llm,
            settings,
            hub,
            room_key="phone:group",
            room_char_ids=["char_demo", "char_beta"],
            trigger_message_id=616,
            user_text="大家都准备好了吗",
            reply_items=[
                {"character_id": "char_demo", "character_name": "角色甲", "content": "我马上就来"},
                {"character_id": "char_beta", "character_name": "角色乙", "content": "我刚把扣子系好、把衣服整理好了"},
            ],
        )
        assert res["processed"] is True
        assert len(res["changes"]) == 1
        assert res["changes"][0]["character_id"] == "char_beta"

        cur_beta = await get_current_outfit(db, "char_beta")
        assert cur_beta is not None
        assert cur_beta["wardrobe_item_id"] == item_beta["id"]
        assert cur_beta["state_note"] == ""
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t20_public_restaurant_with_kitchen_and_cross_building_sleepwear(
    tmp_path: Path,
) -> None:
    """[T20] Public restaurant containing kitchen/bath is NOT home; cross-building trip forces change_outdoor."""
    _settings, db = await _init_db(tmp_path)
    try:
        now = utc_now_iso()
        async with db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO town_places (id, name, description, map_x, map_y, category, sort_order, enabled, created_at)
                VALUES
                  ('bistro', '海风餐厅', '公共餐厅', 40.0, 40.0, 'commercial', 30, 1, ?),
                  ('villa_east', '东岸独栋', '另一处住宅', 65.0, 20.0, 'residential', 31, 1, ?)
                """,
                (now, now),
            )
            await conn.execute(
                """
                INSERT INTO rooms (id, place_id, name, description, room_x, room_y, sort_order, enabled, created_at, room_role)
                VALUES
                  ('bistro_hall', 'bistro', '用餐大厅', '', 40.0, 50.0, 1, 1, ?, 'public'),
                  ('bistro_kitchen', 'bistro', '后厨', '', 70.0, 30.0, 2, 1, ?, 'kitchen'),
                  ('bistro_restroom', 'bistro', '洗手间', '', 70.0, 70.0, 3, 1, ?, 'bath'),
                  ('villa_east_living', 'villa_east', '客厅', '', 40.0, 50.0, 1, 1, ?, 'living'),
                  ('villa_east_bed', 'villa_east', '卧室', '', 70.0, 30.0, 2, 1, ?, 'user_bedroom')
                """,
                (now, now, now, now, now),
            )

        assert await is_home_place(db, "bistro", room_role="public") is False
        assert await is_home_place(db, "bistro", room_role="kitchen") is False
        assert await is_home_place(db, "bistro", room_role="bath") is False
        assert await is_home_place(db, "bistro") is False
        assert await is_home_place(db, "villa_east") is True

        outdoor_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="外出针织裙",
            category="outdoor",
            description="优雅米色长袖针织裙",
            seasons=["spring", "summer", "autumn", "winter"],
        )
        sleep_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="云朵棉睡衣",
            category="sleepwear",
            description="柔软纯棉家居睡衣",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=sleep_item["id"], source="manual", locked_by_user=False)

        # Home -> public restaurant with back kitchen: MUST change_outdoor!
        plan_bistro = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("bistro_hall", "bistro"),
        )
        assert plan_bistro.needs_dressing is True
        assert plan_bistro.mode == "change_outdoor"
        assert plan_bistro.target_wardrobe_item_id == outdoor_item["id"]

        # Home -> another residential building (cross-building trip): MUST change_outdoor!
        plan_cross = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("villa_east_living", "villa_east", "living"),
        )
        assert plan_cross.needs_dressing is True
        assert plan_cross.mode == "change_outdoor"
        assert plan_cross.target_wardrobe_item_id == outdoor_item["id"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p1_07_four_fields_clean_candidate_filter_idempotency_and_no_wear_count_inflation(
    tmp_path: Path,
) -> None:
    _settings, db = await _init_db(tmp_path)
    try:
        # 1. Disheveled cues in name OR visual_tags MUST trigger tidy (4-field parity)
        for kwargs in (
            {"name": "衣衫不整的白衬衫", "description": "棉质白衬衫", "visual_tags": ""},
            {"name": "白衬衫", "description": "棉质白衬衫", "visual_tags": "white shirt, unbuttoned"},
        ):
            await wear_outfit(db, "char_demo", category="outdoor", source="chat_change", **kwargs)
            p = await evaluate_departure_neatness(
                db,
                "char_demo",
                _geo("home_char_a_bedroom", "home", "char_bedroom"),
                _geo("home_living", "home", "living"),
            )
            assert p.needs_dressing is True
            assert p.mode == "tidy"

        # 2. Disheveled wardrobe item MUST NOT be chosen as a clean replacement candidate
        messy_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="凌乱白衬衫",
            category="outdoor",
            description="衣衫不整、扣子解开的宽大白衬衫",
            seasons=["spring", "summer", "autumn", "winter"],
            is_favorite=True,
        )
        clean_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="整洁风衣套装",
            category="outdoor",
            description="整洁挺括的卡其风衣配牛仔裤",
            seasons=["spring", "summer", "autumn", "winter"],
        )
        await wear_outfit(
            db,
            "char_demo",
            name="浴巾",
            description="只裹着一条浴巾",
            category="homewear",
            source="chat_change",
        )
        p_pick = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("cafe_bar", "cafe", "public"),
        )
        assert p_pick.target_wardrobe_item_id == clean_item["id"]

        # 3. Even when linked wardrobe_item itself has disheveled description, tidy sanitizes for strict idempotency
        #    AND does NOT increment wear_count!
        await wear_outfit(db, "char_demo", wardrobe_item_id=messy_item["id"], source="manual", locked_by_user=False)
        wc_before = (await get_wardrobe_item(db, messy_item["id"]))["wear_count"]
        p_messy = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert p_messy.needs_dressing is True
        assert p_messy.mode == "tidy"

        status, evt = await apply_outfit_neatness_plan_detailed(db, "char_demo", p_messy)
        assert status == "applied"
        assert evt is not None
        wc_after = (await get_wardrobe_item(db, messy_item["id"]))["wear_count"]
        assert wc_after == wc_before

        # Strictly idempotent: immediate re-evaluation MUST be clean!
        p_after = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert p_after.needs_dressing is False
        assert p_after.reason == "clean"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p1_06_apply_chat_reply_outfit_signal_and_p1_09_log_redaction(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings, db = await _init_db(tmp_path)
    try:
        caplog.set_level(logging.DEBUG, logger="app.world.wardrobe_neatness")
        caplog.set_level(logging.DEBUG, logger="app.world.wardrobe_ai")

        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="浅杏针织衫",
            category="outdoor",
            description="浅杏色针织开衫配半身裙",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=item["id"], source="manual", locked_by_user=True)
        wc_initial = (await get_wardrobe_item(db, item["id"]))["wear_count"]

        # 1. Reply describes clothes becoming disheveled right before <move> -> 0ms sync records state_note
        hub = _RecordingWSHub()
        sig_1 = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "唔，刚才拉扯得扣子松了、领口微敞，我这就去客厅",
            trigger_message_id=701,
            ws_hub=hub,
        )
        assert sig_1 is not None
        assert sig_1["signal"] == "disheveled"
        assert sig_1["current_outfit"]["locked_by_user"] is True
        assert (await get_wardrobe_item(db, item["id"]))["wear_count"] == wc_initial

        # Immediate departure evaluation now sees the disheveled state!
        p_move_1 = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert p_move_1.needs_dressing is True
        assert p_move_1.mode == "tidy"

        # 2. Reply says she already tidied clothes before <move> -> 0ms sync clears state_note
        sig_2 = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "我把衣服整理好、扣子都系好了，走吧",
            trigger_message_id=702,
            ws_hub=hub,
        )
        assert sig_2 is not None
        assert sig_2["signal"] == "resolved"
        assert sig_2["current_outfit"]["state_note"] == ""
        assert (await get_wardrobe_item(db, item["id"]))["wear_count"] == wc_initial

        p_move_2 = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert p_move_2.needs_dressing is False

        # 3. P1-09 log redaction: trigger an exception carrying a sensitive token in both wardrobe_ai and neatness
        class _BoomLLM:
            async def complete(self, **kwargs: Any) -> LLMResult:
                raise RuntimeError("SECRET_LEAK_TOKEN_999")

        await process_chat_outfit_turn(
            db,
            _BoomLLM(),
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=703,
            user_text="你扣子松了 SECRET_USER_PHRASE_888",
            reply_items=[],
        )
        for rec in caplog.records:
            msg = rec.getMessage()
            assert "SECRET_LEAK_TOKEN_999" not in msg
            assert "SECRET_USER_PHRASE_888" not in msg
            assert "扣子松了" not in msg
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 9. Codex R2 Regression Suite (T24, T25, T26, T27, T28, T29, T33 + 4-Field + P2-06)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t24_gift_wear_immediately_uses_cas_and_preserves_manual_lock(
    tmp_path: Path,
) -> None:
    """[T24] Gift enters wardrobe cleanly, while wear_immediately skips via CAS when user manually changed/locked."""
    settings, db = await _init_db(tmp_path)
    try:
        item_old = await create_wardrobe_item(
            db,
            "char_demo",
            name="旧针织衫",
            category="outdoor",
            description="米色针织衫配牛仔裤",
        )
        item_manual = await create_wardrobe_item(
            db,
            "char_demo",
            name="手动锁定的毛呢外套",
            category="outdoor",
            description="深驼色毛呢外套配围巾",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_old["id"], source="manual", locked_by_user=False)

        llm_started = asyncio.Event()
        llm_release = asyncio.Event()

        class _GiftBarrierLLM:
            async def complete(self, **kwargs: Any) -> LLMResult:
                llm_started.set()
                await llm_release.wait()
                return LLMResult(
                    content=json.dumps(
                        {
                            "changes": [],
                            "gift": {
                                "is_clothing_gift": True,
                                "name": "樱粉连衣裙",
                                "category": "outdoor",
                                "description": "浅樱粉色法式连衣裙",
                                "visual_tags": "pastel pink dress",
                                "seasons": ["spring", "summer"],
                                "weather_tags": ["晴朗"],
                                "wear_immediately": True,
                                "recipient_char_ids": ["char_demo"],
                            },
                        },
                        ensure_ascii=False,
                    ),
                    thought_content="",
                    raw_reasoning="",
                    model_id="stub",
                    provider_id="stub",
                    trace_id="tr_t24",
                    latency_ms=10,
                )

        hub = _RecordingWSHub()
        turn_task = asyncio.create_task(
            process_chat_outfit_turn(
                db,
                _GiftBarrierLLM(),
                settings,
                hub,
                room_key="in_person:home_living",
                room_char_ids=["char_demo"],
                trigger_message_id=824,
                user_text="给你买了条樱粉连衣裙，快试试穿上吧",
                reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "谢谢，我立刻试试"}],
            )
        )
        await asyncio.wait_for(llm_started.wait(), timeout=2.0)

        # User manually switches to item_manual and locks it mid-extraction!
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_manual["id"], source="manual", locked_by_user=True)
        llm_release.set()

        res = await turn_task
        assert res["processed"] is True
        assert len(res["gifts"]) == 1
        assert res["gifts"][0]["item_name"] == "樱粉连衣裙"
        assert res["gifts"][0]["worn_now"] is False

        # Gift MUST still exist in wardrobe, while locked manual outfit MUST remain untouched & no outfit.updated broadcast!
        outfit_events = [evt for evt in hub.events if evt[0] == "outfit.updated"]
        assert len(outfit_events) == 0
        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_manual["id"]
        assert cur["locked_by_user"] is True
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t25_gate15_direct_switch_snapshots_before_decision_and_respects_manual_swap(
    tmp_path: Path,
) -> None:
    """[T25] Slow Gate 1.5 decision while user manually swaps outfit -> CAS rejects stale direct switch."""
    settings, db = await _init_db(tmp_path)
    try:
        item_initial = await create_wardrobe_item(
            db,
            "char_demo",
            name="白T恤套装",
            category="outdoor",
            description="简约纯白T恤配牛仔裤",
        )
        item_target = await create_wardrobe_item(
            db,
            "char_demo",
            name="格子百褶裙套装",
            category="outdoor",
            description="藏青格子百褶裙配白衬衫",
        )
        item_manual = await create_wardrobe_item(
            db,
            "char_demo",
            name="米白羊绒大衣",
            category="outdoor",
            description="柔软米白羊绒长款大衣",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_initial["id"], source="manual", locked_by_user=False)

        dec_started = asyncio.Event()
        dec_release = asyncio.Event()

        class _BarrierGate15Decision:
            async def has_active_decision_route(self, purpose: str = "decision_default") -> bool:
                return True

            async def decide(self, *, questions: dict[str, Any], **kwargs: Any) -> DecisionResult:
                dec_started.set()
                await dec_release.wait()
                # Pick the choice key corresponding to item_target
                matched_key = "none"
                q_match = questions.get("matched_item")
                if q_match is not None and isinstance(q_match.criteria, dict):
                    for k, desc in q_match.criteria.items():
                        if "格子百褶裙套装" in str(desc):
                            matched_key = k
                            break
                return DecisionResult(
                    answers={
                        "has_outfit_change": DecisionAnswer(type="noul", noul=0.95),
                        "has_text_gift": DecisionAnswer(type="noul", noul=0.02),
                        "is_plain_switch": DecisionAnswer(type="noul", noul=0.95),
                        "matched_item": DecisionAnswer(
                            type="choice",
                            choice=matched_key,
                            probabilities={matched_key: 0.96},
                            confidence=0.96,
                        ),
                    },
                    model_id="stub-dec",
                    provider_id="stub",
                    protocol="decision_systemone",
                    trace_id="tr_t25",
                )

        hub = _RecordingWSHub()
        llm_unused = _StubChatLLM([])
        task = asyncio.create_task(
            process_chat_outfit_turn(
                db,
                llm_unused,
                settings,
                hub,
                room_key="in_person:home_living",
                room_char_ids=["char_demo"],
                trigger_message_id=825,
                user_text="你换上那套格子百褶裙套装吧",
                reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "好呀，我这就换上格子百褶裙套装"}],
                decision_client=_BarrierGate15Decision(),
            )
        )
        await asyncio.wait_for(dec_started.wait(), timeout=2.0)

        # User manually changes outfit while Gate 1.5 decision is in flight!
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_manual["id"], source="manual", locked_by_user=False)
        dec_release.set()

        res = await task
        assert res["processed"] is False
        assert res["skipped_reason"] == "skipped_changed"
        assert len(hub.events) == 0
        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_manual["id"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t26_wear_item_never_replaces_locked_base_garment_but_allows_same_item_tidy(
    tmp_path: Path,
) -> None:
    """[T26] wear_item targeting a DIFFERENT item on a locked outfit is skipped_locked; SAME item updates state_note."""
    settings, db = await _init_db(tmp_path)
    try:
        item_a = await create_wardrobe_item(
            db,
            "char_demo",
            name="锁定蓝衬衫",
            category="outdoor",
            description="浅蓝棉质衬衫配卡其裤",
        )
        item_b = await create_wardrobe_item(
            db,
            "char_demo",
            name="酒红礼服",
            category="formal",
            description="酒红色丝绒晚礼服",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_a["id"], source="manual", locked_by_user=True)
        wc_before = (await get_wardrobe_item(db, item_a["id"]))["wear_count"]

        # 1. LLM attempts to switch locked item_a -> item_b via wear_item: MUST be blocked!
        llm_diff = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "wear_item",
                            "wardrobe_item_id": item_b["id"],
                            "state_note": "",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        hub = _RecordingWSHub()
        res_diff = await process_chat_outfit_turn(
            db,
            llm_diff,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=826,
            user_text="换上那件酒红礼服吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "好呀，我换酒红礼服"}],
        )
        assert res_diff["changes"] == []
        assert len(hub.events) == 0
        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_a["id"]
        assert cur["locked_by_user"] is True

        # 2. LLM targets the SAME item_a to record state_note -> ALLOWED, keeps lock & does NOT inflate wear_count!
        llm_same = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "wear_item",
                            "wardrobe_item_id": item_a["id"],
                            "state_note": "领口微敞",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_same = await process_chat_outfit_turn(
            db,
            llm_same,
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=827,
            user_text="你领口微敞呢",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "嗯，领口有点敞开了"}],
        )
        assert len(res_same["changes"]) == 1
        cur2 = await get_current_outfit(db, "char_demo")
        assert cur2 is not None
        assert cur2["wardrobe_item_id"] == item_a["id"]
        assert cur2["locked_by_user"] is True
        assert cur2["state_note"] == "领口微敞"
        assert (await get_wardrobe_item(db, item_a["id"]))["wear_count"] == wc_before
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t27_same_turn_signal_plus_llm_enrichment_reconciles_atomically_while_manual_blocks(
    tmp_path: Path,
) -> None:
    """[T27] Signal writes state_note -> plan created -> formal LLM enriches state_note on same base -> apply reconciles & tidies!"""
    settings, db = await _init_db(tmp_path)
    try:
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="白衬衫日常装",
            category="outdoor",
            description="简洁纯白棉质衬衫与直筒裤",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=item["id"], source="manual", locked_by_user=False)

        # Step 1: 0ms reply signal writes state_note="衣衫不整"
        sig = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "扣子松了，衣衫有点不整，我去客厅看看",
            trigger_message_id=828,
        )
        assert sig is not None
        assert sig["current_outfit"]["state_note"] == "衣衫不整"

        # Step 2: start_walk evaluates departure neatness with fingerprint F1
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is True
        assert plan.mode == "tidy"

        # Step 3: Formal LLM extraction enriches state_note="衣衫不整，扣子松了" (source="chat_change", same base)
        llm_enrich = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "name": "白衬衫日常装",
                            "description": "简洁纯白棉质衬衫与直筒裤",
                            "state_note": "衣衫不整，扣子松了",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        await process_chat_outfit_turn(
            db,
            llm_enrich,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=828,
            user_text="去客厅吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "扣子松了，衣衫有点不整"}],
        )
        cur_enriched = await get_current_outfit(db, "char_demo")
        assert cur_enriched is not None
        assert cur_enriched["state_note"] == "衣衫不整，扣子松了"

        # Step 4: Dressing completes -> atomic reconciliation accepts same-base chat_change enrichment & clears state_note!
        status, payload = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan)
        assert status == "applied"
        assert payload is not None
        assert payload["current_outfit"]["state_note"] == ""

        cur_final = await get_current_outfit(db, "char_demo")
        assert cur_final is not None
        assert cur_final["state_note"] == ""

        # Step 5: Contrast — if user manually locks the outfit instead, reconciliation MUST still reject!
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="衣衫不整",
            source="chat_change",
            locked_by_user=False,
        )
        plan2 = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        await set_outfit_lock(db, "char_demo", True)
        status2, payload2 = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan2)
        assert status2 == "skipped_changed"
        assert payload2 is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t28_pure_dirty_visual_tags_clears_explicitly_for_strict_idempotency(
    tmp_path: Path,
) -> None:
    """[T28] Wardrobe item whose visual_tags is purely dirty ('unbuttoned') clears to '' on tidy -> idempotent!"""
    _settings, db = await _init_db(tmp_path)
    try:
        dirty_vtag_item = await create_wardrobe_item(
            db,
            "char_demo",
            name="白衬衫套装",
            category="outdoor",
            description="棉质白衬衫配长裤",
            visual_tags="unbuttoned, disheveled",
            seasons=["spring", "summer", "autumn", "winter"],
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=dirty_vtag_item["id"], source="manual", locked_by_user=False)

        plan_before = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan_before.needs_dressing is True
        assert plan_before.mode == "tidy"

        status, evt = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan_before)
        assert status == "applied"
        assert evt is not None
        assert evt["current_outfit"]["visual_tags"] == ""

        # Strict idempotency: immediate re-evaluation MUST be clean!
        plan_after = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan_after.needs_dressing is False
        assert plan_after.reason == "clean"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t29_partial_object_tidy_does_not_clear_unrelated_dirty_domain(
    tmp_path: Path,
) -> None:
    """[T29] Fixing skirt hem ('我已经理好裙摆了') MUST NOT clear pending unbuttoned buttons ('扣子松了')!"""
    _settings, db = await _init_db(tmp_path)
    try:
        await wear_outfit(
            db,
            "char_demo",
            name="白衬衫配百褶裙",
            description="棉质白衬衫搭配百褶裙",
            category="outdoor",
            state_note="扣子松了",
            source="chat_change",
        )

        # Reply only tidies hem -> buttons domain is still unresolved -> MUST NOT clear state_note!
        sig_partial = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "我已经理好裙摆了，马上出来",
            trigger_message_id=829,
        )
        assert sig_partial is None
        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["state_note"] == "扣子松了"

        # Reply fixes buttons -> buttons domain IS resolved -> clears state_note!
        sig_exact = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "我已经把扣子扣好了，走吧",
            trigger_message_id=830,
        )
        assert sig_exact is not None
        assert sig_exact["signal"] == "resolved"
        assert sig_exact["current_outfit"]["state_note"] == ""
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", ["state_note", "description", "name", "visual_tags"])
async def test_p1_05_four_field_parity_for_lingkou_weichang_and_p2_06_max_fallback(
    tmp_path: Path,
    field_name: str,
) -> None:
    """[P1-05 + P2-06] '领口微敞' triggers uniformly across all 4 fields; >600s falls back to default (not clamp)."""
    _settings, db = await _init_db(tmp_path)
    try:
        kwargs: dict[str, str] = {
            "name": "白衬衫",
            "description": "日常棉质白衬衫",
            "visual_tags": "white shirt",
            "state_note": "",
        }
        kwargs[field_name] = "领口微敞" if field_name != "visual_tags" else "white shirt, 领口微敞"
        await wear_outfit(db, "char_demo", category="outdoor", source="chat_change", **kwargs)

        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
            tidy_seconds=9999.0,  # > 600.0 -> falls back to DEFAULT_DRESS_TIDY_SECONDS (10.0)
        )
        assert plan.needs_dressing is True
        assert plan.mode == "tidy"
        assert plan.duration_sec == DEFAULT_DRESS_TIDY_SECONDS == 10.0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t33_vision_extraction_failure_logs_zero_raw_preview_or_exc_secrets(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[T33] Image extraction failure via _complete_with_vision_fallback leaks zero raw preview or str(exc) tokens."""
    import struct
    import zlib

    def _tiny_png() -> bytes:
        def _chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        idat = zlib.compress(bytes([0, 180, 120, 90]))
        return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")

    settings, db = await _init_db(tmp_path)
    try:
        caplog.set_level(logging.DEBUG, logger="app.world.wardrobe_ai")
        upload_id = "upl_t33img01"
        (settings.uploads_dir / f"{upload_id}.png").write_bytes(_tiny_png())

        class _LeakyVisionLLM:
            def __init__(self) -> None:
                self.count = 0

            async def complete(self, **kwargs: Any) -> LLMResult:
                self.count += 1
                if self.count == 1:
                    # Unparseable output containing a sensitive marker
                    return LLMResult(
                        content="RAW_VISION_PREVIEW_SECRET_ABC not-json",
                        thought_content="",
                        raw_reasoning="",
                        model_id="stub-vlm",
                        provider_id="stub",
                        trace_id="tr_v1",
                        latency_ms=5,
                    )
                raise RuntimeError("RAW_VISION_EXC_SECRET_XYZ")

        res = await process_chat_outfit_turn(
            db,
            _LeakyVisionLLM(),
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=833,
            user_text="看看这张图里的衣服",
            user_attachments=[{"upload_id": upload_id, "mime_type": "image/png"}],
            reply_items=[],
        )
        assert res["processed"] is False
        assert res["skipped_reason"] == "llm_failed"

        for rec in caplog.records:
            msg = rec.getMessage()
            assert "RAW_VISION_PREVIEW_SECRET_ABC" not in msg
            assert "RAW_VISION_EXC_SECRET_XYZ" not in msg
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 10. Codex R3 Final Convergence Tests (T40, T41, T42, T43, T46)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t40_atomic_expected_world_id_blocks_stale_world_outfit_write(
    tmp_path: Path,
) -> None:
    """[T40] SQLite write_transaction rejects auto_dress write when active_world_id switched."""
    _settings, db = await _init_db(tmp_path)
    try:
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="白衬衫套装",
            category="outdoor",
            description="干净纯白棉质衬衫与直筒裤",
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="衣衫不整，扣子未系",
            source="chat_change",
            trigger_message_id=940,
        )
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is True

        # Switch active_world_id in SQLite BEFORE apply executes!
        await db.set_config("active_world_id", "world_other_r3")
        hub = _RecordingWSHub()
        status, payload = await apply_outfit_neatness_plan_detailed(
            db,
            "char_demo",
            plan,
            ws_hub=hub,
            expected_world_id="world_tide_town",
        )
        assert status == "skipped_world_changed"
        assert payload is None
        assert len(hub.events) == 0

        # Outfit must remain untouched
        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["state_note"] == "衣衫不整，扣子未系"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t41_pre_decision_outfit_snapshots_prevent_bundled_gateway_from_overwriting_manual_swap(
    tmp_path: Path,
) -> None:
    """[T41] Pre-decision outfit_snapshots supplied by unified gateway protect manual unlocked swap during decide()."""
    settings, db = await _init_db(tmp_path)
    try:
        item_init = await create_wardrobe_item(
            db,
            "char_demo",
            name="初始白T恤",
            category="outdoor",
            description="简约纯白T恤",
        )
        item_dec = await create_wardrobe_item(
            db,
            "char_demo",
            name="奶白针织连衣裙",
            category="outdoor",
            description="柔软奶白针织连衣裙",
        )
        item_manual = await create_wardrobe_item(
            db,
            "char_demo",
            name="手动大衣",
            category="outdoor",
            description="用户手动换上的驼色大衣",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_init["id"], source="manual", locked_by_user=False)
        snap_before = await get_current_outfit(db, "char_demo")
        assert snap_before is not None

        # Simulate unified gateway capturing snapshot BEFORE calling decision model,
        # then user manually switches to item_manual (UNLOCKED!) while decision model runs!
        pre_snapshots = {
            "char_demo": {
                "updated_at": str(snap_before.get("updated_at") or ""),
                "fingerprint": compute_outfit_fingerprint(snap_before),
            }
        }
        await wear_outfit(db, "char_demo", wardrobe_item_id=item_manual["id"], source="manual", locked_by_user=False)

        hub = _RecordingWSHub()
        res = await process_chat_outfit_turn(
            db,
            _StubChatLLM([]),
            settings,
            hub,
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=941,
            user_text="换上奶白针织连衣裙吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "好，我换上奶白针织连衣裙"}],
            pre_decision={
                "has_outfit_change": True,
                "has_text_gift": False,
                "is_plain_switch": True,
                "matched_item_id": item_dec["id"],
                "matched_confidence": 0.96,
                "trace_id": "tr_t41",
                "outfit_snapshots": pre_snapshots,
            },
        )
        assert res["processed"] is False
        assert res["skipped_reason"] == "skipped_changed"
        assert len(hub.events) == 0

        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_manual["id"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t42_late_formal_extraction_after_auto_dress_never_redirties_outfit(
    tmp_path: Path,
) -> None:
    """[T42] Late process_chat_outfit_turn starting AFTER arrival & auto_dress skips via dressed_for_message_id."""
    settings, db = await _init_db(tmp_path)
    try:
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="浅蓝衬衫",
            category="outdoor",
            description="浅蓝棉质衬衫与直筒裤",
        )
        await wear_outfit(db, "char_demo", wardrobe_item_id=item["id"], source="manual", locked_by_user=False)

        # User msg 99 -> char reply msg 100 triggers 0ms signal + dressing + auto_dress!
        sig = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "扣子松了，衣衫不整，我这就去客厅",
            trigger_message_id=100,
        )
        assert sig is not None
        assert sig["current_outfit"]["trigger_message_id"] == 100

        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is True
        assert plan.expected_trigger_message_id == 100

        status, evt = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan)
        assert status == "applied"
        assert evt is not None
        assert evt["current_outfit"]["state_note"] == ""
        assert evt["current_outfit"]["dressed_for_message_id"] == 100

        # NOW (after arrival!) late formal extraction starts for the SAME turn (user msg 99 OR reply msg 100):
        for late_msg_id in (99, 100):
            llm_late = _StubChatLLM(
                [
                    {
                        "changes": [
                            {
                                "character_id": "char_demo",
                                "action": "custom_change",
                                "name": "浅蓝衬衫",
                                "description": "浅蓝棉质衬衫与直筒裤",
                                "state_note": "衣衫不整，扣子松了",
                            }
                        ],
                        "gift": {"is_clothing_gift": False},
                    }
                ]
            )
            hub = _RecordingWSHub()
            res_late = await process_chat_outfit_turn(
                db,
                llm_late,
                settings,
                hub,
                room_key="in_person:home_char_a_bedroom",
                room_char_ids=["char_demo"],
                trigger_message_id=late_msg_id,
                user_text="过来客厅吧",
                reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "扣子松了，衣衫不整"}],
            )
            assert res_late["changes"] == []
            assert len(hub.events) == 0

            cur = await get_current_outfit(db, "char_demo")
            assert cur is not None
            assert cur["state_note"] == ""

        # Subsequent NEW turn (msg 101 > 100) MUST still be allowed to record new state!
        llm_new = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "name": "浅蓝衬衫",
                            "description": "浅蓝棉质衬衫与直筒裤",
                            "state_note": "领口微敞",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_new = await process_chat_outfit_turn(
            db,
            llm_new,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=101,
            user_text="领口又微敞了",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "呀，领口微敞了"}],
        )
        assert len(res_new["changes"]) == 1
        cur_after = await get_current_outfit(db, "char_demo")
        assert cur_after is not None
        assert cur_after["state_note"] == "领口微敞"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t43_newer_turn_message_101_is_not_cleared_by_older_message_100_plan(
    tmp_path: Path,
) -> None:
    """[T43] Msg 101 sets new '领口微敞' on same base garment; old plan from msg 100 MUST skip (skipped_changed)."""
    _settings, db = await _init_db(tmp_path)
    try:
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="白衬衫套装",
            category="outdoor",
            description="棉质白衬衫配直筒长裤",
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="衣衫不整",
            source="chat_change",
            trigger_message_id=100,
        )
        plan_100 = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan_100.needs_dressing is True
        assert plan_100.expected_trigger_message_id == 100

        # New turn (msg 101) writes a new independent disheveled state on the same base garment!
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="领口微敞",
            source="chat_change",
            trigger_message_id=101,
        )
        status, payload = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan_100)
        assert status == "skipped_changed"
        assert payload is None

        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["state_note"] == "领口微敞"
        assert cur["trigger_message_id"] == 101
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t46_wardrobe_ai_broadcast_and_asset_read_logs_zero_raw_exception_text(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[T46] _broadcast_ws and recognize_outfit_from_image asset-read errors log err_type only (zero raw text)."""
    from app.world.wardrobe_ai import _broadcast_ws, recognize_outfit_from_image

    settings, db = await _init_db(tmp_path)
    try:
        caplog.set_level(logging.DEBUG, logger="app.world.wardrobe_ai")

        class _ExplodingHub:
            async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
                raise RuntimeError("R3_SYNTHETIC_WS_MARKER_001")

        await _broadcast_ws(_ExplodingHub(), "outfit.updated", {"character_id": "char_demo"})

        class _ExplodingPath:
            def read_bytes(self) -> bytes:
                raise OSError("R3_SYNTHETIC_ASSET_MARKER_002")

        monkeypatch.setattr(
            "app.world.wardrobe_ai.resolve_wardrobe_asset",
            lambda _s, _aid: (_ExplodingPath(), "image/png", "etag123"),
        )
        with pytest.raises(Exception):
            await recognize_outfit_from_image(db, _StubChatLLM([]), settings, asset_id="wa_12345678")

        logged = "\n".join(r.getMessage() for r in caplog.records)
        assert "R3_SYNTHETIC_WS_MARKER_001" not in logged
        assert "R3_SYNTHETIC_ASSET_MARKER_002" not in logged
        assert "err_type=RuntimeError" in logged
        assert "err_type=OSError" in logged
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t50_empty_initial_outfit_snapshot_blocks_stale_chat_overwrite_after_manual_wear(
    tmp_path: Path,
) -> None:
    """[T50] EMPTY_OUTFIT_FINGERPRINT distinguishes initial None outfit from missing snapshot."""
    from app.world.wardrobe_store import EMPTY_OUTFIT_FINGERPRINT

    settings, db = await _init_db(tmp_path)
    try:
        assert EMPTY_OUTFIT_FINGERPRINT == "__empty_outfit__"
        assert compute_outfit_fingerprint(None) == EMPTY_OUTFIT_FINGERPRINT

        # Character starts with no current outfit
        assert await get_current_outfit(db, "char_demo") is None

        item_manual = await create_wardrobe_item(
            db,
            "char_demo",
            name="手动常服",
            category="outdoor",
            description="米白色针织外套配格纹裙",
        )
        item_ai = await create_wardrobe_item(
            db,
            "char_demo",
            name="运动卫衣",
            category="outdoor",
            description="灰色连帽卫衣配休闲裤",
        )

        # Pre-decision snapshot recorded while outfit was None
        empty_snapshots = {
            "char_demo": {
                "updated_at": "",
                "fingerprint": compute_outfit_fingerprint(None),
            }
        }

        # User manually puts on an unlocked outfit while decision/LLM is running
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item_manual["id"],
            source="manual",
            locked_by_user=False,
        )

        # Direct atomic CAS check rejects empty-outfit expectation when prev_outfit is now non-None
        cas_res = await wear_outfit_if_unchanged(
            db,
            "char_demo",
            expected_updated_at="",
            expected_fingerprint=EMPTY_OUTFIT_FINGERPRINT,
            wardrobe_item_id=item_ai["id"],
            source="chat_change",
        )
        assert cas_res["status"] == "skipped_changed"

        # Gate 1.5 direct switch with pre_decision carrying empty initial snapshot MUST skip
        verdict = {
            "has_outfit_change": True,
            "has_text_gift": False,
            "matched_item_id": item_ai["id"],
            "matched_confidence": 0.96,
            "is_plain_switch": True,
            "outfit_snapshots": empty_snapshots,
        }
        res_g15 = await process_chat_outfit_turn(
            db,
            _StubChatLLM([]),
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=200,
            user_text="换上运动卫衣吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "好呀，我换上了运动卫衣"}],
            pre_decision=verdict,
        )
        assert res_g15["processed"] is False
        assert res_g15["skipped_reason"] == "skipped_changed"

        # Formal LLM extraction with pre_turn_outfit_snapshots (pre_decision=None) MUST also skip
        llm = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "wear_item",
                            "wardrobe_item_id": item_ai["id"],
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_llm = await process_chat_outfit_turn(
            db,
            llm,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=201,
            user_text="换上运动卫衣吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "我换上了运动卫衣"}],
            pre_decision=None,
            allow_standalone_decision=False,
            pre_turn_outfit_snapshots=empty_snapshots,
        )
        assert res_llm["changes"] == []

        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_manual["id"]
        assert cur["name"] == "手动常服"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t51_standalone_pre_turn_outfit_snapshots_protect_manual_swap_when_decision_times_out(
    tmp_path: Path,
) -> None:
    """[T51] WardrobeService.process_chat_turn forwards pre_turn_outfit_snapshots even when pre_decision=None."""
    from app.world.wardrobe_service import WardrobeService

    settings, db = await _init_db(tmp_path)
    try:
        item_old = await create_wardrobe_item(
            db,
            "char_demo",
            name="旧白衬衫",
            category="outdoor",
            description="基础白色衬衫",
        )
        item_manual = await create_wardrobe_item(
            db,
            "char_demo",
            name="手动新风衣",
            category="outdoor",
            description="卡其色长款风衣",
        )
        item_other = await create_wardrobe_item(
            db,
            "char_demo",
            name="旧运动装",
            category="outdoor",
            description="藏蓝运动套装",
        )

        await wear_outfit(db, "char_demo", wardrobe_item_id=item_old["id"], source="daily_gen")
        snap_before = await get_current_outfit(db, "char_demo")
        assert snap_before is not None
        pre_turn_snaps = {
            "char_demo": {
                "updated_at": str(snap_before.get("updated_at") or ""),
                "fingerprint": compute_outfit_fingerprint(snap_before),
            }
        }

        # While unified decision is running (and later times out -> pre_decision=None),
        # user manually wears an unlocked outfit.
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item_manual["id"],
            source="manual",
            locked_by_user=False,
        )

        # Fallback formal LLM tries wear_item, custom_change, and gift wear_immediately via WardrobeService facade
        llm = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "wear_item",
                            "wardrobe_item_id": item_other["id"],
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                },
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "name": "旧白衬衫",
                            "description": "基础白色衬衫",
                            "state_note": "衣衫不整",
                        }
                    ],
                    "gift": {
                        "is_clothing_gift": True,
                        "name": "赠礼丝巾外套",
                        "category": "outdoor",
                        "description": "米色轻薄风衣",
                        "wear_immediately": True,
                        "recipient_char_ids": ["char_demo"],
                    },
                },
            ]
        )
        ws_hub = _RecordingWSHub()
        svc = WardrobeService(db, settings, llm_client=llm, ws_hub=ws_hub)

        res1 = await svc.process_chat_turn(
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=210,
            user_text="换旧运动装",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "我换上旧运动装了"}],
            pre_decision=None,
            allow_standalone_decision=False,
            pre_turn_outfit_snapshots=pre_turn_snaps,
        )
        assert res1["changes"] == []

        res2 = await svc.process_chat_turn(
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=211,
            user_text="送你一件风衣现在穿上，衣服不整了",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "衣服有点不整，我试试这件赠礼风衣"}],
            pre_decision=None,
            allow_standalone_decision=False,
            pre_turn_outfit_snapshots=pre_turn_snaps,
        )
        assert res2["changes"] == []
        assert len(res2["gifts"]) == 1
        assert res2["gifts"][0]["worn_now"] is False

        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_manual["id"]
        assert cur["name"] == "手动新风衣"
        assert cur["state_note"] == ""
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t52_repeated_same_kind_disheveled_and_undressed_signal_refreshes_trigger_message_id(
    tmp_path: Path,
) -> None:
    """[T52] Same-kind disheveled/undressed reply with newer trigger_message_id refreshes message identity."""
    settings, db = await _init_db(tmp_path)
    try:
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="浅蓝衬衫套装",
            category="outdoor",
            description="浅蓝棉质衬衫与直筒裤",
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="扣子解开两颗",
            source="chat_change",
            locked_by_user=True,
            trigger_message_id=90,
        )
        item_before = await get_wardrobe_item(db, item["id"], character_id="char_demo")
        assert item_before is not None
        wear_count_before = int(item_before["wear_count"])

        # Same message ID or missing trigger_message_id MUST remain a no-op
        noop_same = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "她衣衫不整地站在原地",
            trigger_message_id=90,
        )
        assert noop_same is None
        noop_none = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "她衣衫不整地站在原地",
            trigger_message_id=None,
        )
        assert noop_none is None

        # Newer turn (msg 101) with same-kind disheveled cue refreshes trigger_message_id
        # while preserving existing state_note, garment, lock, and wear_count
        refreshed = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "她衣衫不整地准备去客厅",
            trigger_message_id=101,
        )
        assert refreshed is not None
        assert refreshed["current_outfit"]["trigger_message_id"] == 101
        assert refreshed["current_outfit"]["state_note"] == "扣子解开两颗"
        assert refreshed["current_outfit"]["locked_by_user"] is True
        item_after = await get_wardrobe_item(db, item["id"], character_id="char_demo")
        assert item_after is not None
        assert int(item_after["wear_count"]) == wear_count_before

        # Departure plan binds to refreshed trigger_message_id=101 and stamps dressed_for_message_id=101
        plan = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan.needs_dressing is True
        assert plan.expected_trigger_message_id == 101
        status, payload = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan)
        assert status == "applied"
        assert payload is not None
        assert payload["current_outfit"]["state_note"] == ""
        assert payload["current_outfit"]["dressed_for_message_id"] == 101

        # Late formal extraction for msg 101 arriving AFTER departure dressing MUST NOT re-dirty
        llm_late = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "wardrobe_item_id": item["id"],
                            "name": "浅蓝衬衫套装",
                            "description": "浅蓝棉质衬衫与直筒裤",
                            "state_note": "衣衫不整，扣子未系",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_late = await process_chat_outfit_turn(
            db,
            llm_late,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=101,
            user_text="衣服不整，去客厅吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "她衣衫不整地准备去客厅"}],
        )
        assert res_late["changes"] == []
        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["state_note"] == ""

        # Also verify undressed state refreshes trigger_message_id without downgrading to disheveled
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="仅裹浴巾",
            source="chat_change",
            trigger_message_id=None,
        )
        undressed_refresh = await apply_chat_reply_outfit_signal(
            db,
            "char_demo",
            "衣领松散显得有点衣衫不整",
            trigger_message_id=105,
        )
        assert undressed_refresh is not None
        assert undressed_refresh["current_outfit"]["trigger_message_id"] == 105
        assert undressed_refresh["current_outfit"]["state_note"] == "仅裹浴巾"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t53_monotonic_message_id_blocks_late_100_overwriting_101_before_plan_100_applies(
    tmp_path: Path,
) -> None:
    """[T53-A] Plan 100 -> Extraction 101 -> Late Extraction 100 -> Apply Plan 100 preserves msg 101."""
    settings, db = await _init_db(tmp_path)
    try:
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="白衬衫套装",
            category="outdoor",
            description="棉质白衬衫配直筒长裤",
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="衣衫不整",
            source="chat_change",
            trigger_message_id=100,
        )
        plan_100 = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan_100.needs_dressing is True
        assert plan_100.expected_trigger_message_id == 100

        # Turn 101 extraction writes newer state (trigger_message_id=101)
        llm_101 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "wardrobe_item_id": item["id"],
                            "name": "白衬衫套装",
                            "description": "棉质白衬衫配直筒长裤",
                            "state_note": "领口微敞，袖口卷乱",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_101 = await process_chat_outfit_turn(
            db,
            llm_101,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=101,
            user_text="领口怎么又乱了",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "领口微敞，袖口卷乱了"}],
        )
        assert len(res_101["changes"]) == 1
        cur_101 = await get_current_outfit(db, "char_demo")
        assert cur_101 is not None
        assert cur_101["trigger_message_id"] == 101

        # Late extraction for msg 100 starts AFTER msg 101 (even with fresh CAS snapshot!) -> MUST skip_stale_message
        stale_cas = await wear_outfit_if_unchanged(
            db,
            "char_demo",
            expected_updated_at=str(cur_101["updated_at"]),
            expected_fingerprint=compute_outfit_fingerprint(cur_101),
            skip_if_dressed_for_message=True,
            wardrobe_item_id=item["id"],
            state_note="旧消息100迟到状态",
            source="chat_change",
            trigger_message_id=100,
        )
        assert stale_cas["status"] == "skipped_stale_message"

        llm_late_100 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "wardrobe_item_id": item["id"],
                            "name": "白衬衫套装",
                            "description": "棉质白衬衫配直筒长裤",
                            "state_note": "旧消息100迟到覆盖",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_late_100 = await process_chat_outfit_turn(
            db,
            llm_late_100,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=100,
            user_text="衣服有点乱",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "衣衫不整"}],
        )
        assert res_late_100["changes"] == []

        # Now Plan 100 tries to apply -> trigger_message_id is still 101 > 100, so Plan 100 MUST skip
        status_100, payload_100 = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan_100)
        assert status_100 == "skipped_changed"
        assert payload_100 is None

        cur_final = await get_current_outfit(db, "char_demo")
        assert cur_final is not None
        assert cur_final["trigger_message_id"] == 101
        assert cur_final["state_note"] == "领口微敞，袖口卷乱"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t53_monotonic_dressed_for_message_id_survives_turn_101_and_blocks_late_100(
    tmp_path: Path,
) -> None:
    """[T53-B] Plan 100 completes -> Extraction 101 retains dressed_for=100 -> Late Extraction 100 is blocked."""
    settings, db = await _init_db(tmp_path)
    try:
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="白衬衫套装",
            category="outdoor",
            description="棉质白衬衫配直筒长裤",
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="衣衫不整",
            source="chat_change",
            trigger_message_id=100,
        )
        plan_100 = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        status_100, payload_100 = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan_100)
        assert status_100 == "applied"
        assert payload_100 is not None
        assert payload_100["current_outfit"]["dressed_for_message_id"] == 100

        # Turn 101 extraction writes a new disheveled state and MUST retain dressed_for_message_id=100
        llm_101 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "wardrobe_item_id": item["id"],
                            "name": "白衬衫套装",
                            "description": "棉质白衬衫配直筒长裤",
                            "state_note": "领口微敞",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_101 = await process_chat_outfit_turn(
            db,
            llm_101,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=101,
            user_text="领口微敞了",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "呀，领口微敞了"}],
        )
        assert len(res_101["changes"]) == 1
        cur_101 = await get_current_outfit(db, "char_demo")
        assert cur_101 is not None
        assert cur_101["trigger_message_id"] == 101
        assert cur_101["dressed_for_message_id"] == 100
        assert cur_101["state_note"] == "领口微敞"

        # Late extraction for msg 100 MUST be blocked atomically as skipped_already_dressed
        late_cas = await wear_outfit_if_unchanged(
            db,
            "char_demo",
            expected_updated_at=str(cur_101["updated_at"]),
            expected_fingerprint=compute_outfit_fingerprint(cur_101),
            skip_if_dressed_for_message=True,
            wardrobe_item_id=item["id"],
            state_note="旧消息100回写",
            source="chat_change",
            trigger_message_id=100,
        )
        assert late_cas["status"] == "skipped_already_dressed"

        llm_late_100 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "wardrobe_item_id": item["id"],
                            "name": "白衬衫套装",
                            "description": "棉质白衬衫配直筒长裤",
                            "state_note": "旧消息100回写",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_late_100 = await process_chat_outfit_turn(
            db,
            llm_late_100,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=100,
            user_text="衣服不整",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "衣衫不整"}],
        )
        assert res_late_100["changes"] == []

        cur_after = await get_current_outfit(db, "char_demo")
        assert cur_after is not None
        assert cur_after["trigger_message_id"] == 101
        assert cur_after["dressed_for_message_id"] == 100
        assert cur_after["state_note"] == "领口微敞"

        # Even after a manual outfit swap, dressed_for_message_id=100 stays monotonic and blocks msg 100
        await wear_outfit(db, "char_demo", wardrobe_item_id=item["id"], state_note="", source="manual")
        cur_manual = await get_current_outfit(db, "char_demo")
        assert cur_manual is not None
        assert cur_manual["dressed_for_message_id"] == 100
        late_after_manual = await wear_outfit_if_unchanged(
            db,
            "char_demo",
            expected_updated_at=str(cur_manual["updated_at"]),
            expected_fingerprint=compute_outfit_fingerprint(cur_manual),
            skip_if_dressed_for_message=True,
            wardrobe_item_id=item["id"],
            state_note="旧消息100迟到覆盖手动",
            source="chat_change",
            trigger_message_id=100,
        )
        assert late_after_manual["status"] == "skipped_already_dressed"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t62_unavailable_outfit_snapshot_sentinel_fails_closed_on_all_chat_write_paths(
    tmp_path: Path,
) -> None:
    """[T62] UNAVAILABLE_OUTFIT_FINGERPRINT fails closed atomically without re-reading or overwriting manual outfit."""
    from app.world.wardrobe_store import UNAVAILABLE_OUTFIT_FINGERPRINT

    settings, db = await _init_db(tmp_path)
    try:
        assert UNAVAILABLE_OUTFIT_FINGERPRINT == "__snapshot_unavailable__"

        item_manual = await create_wardrobe_item(
            db,
            "char_demo",
            name="手动深灰大衣",
            category="outdoor",
            description="羊毛长款深灰大衣",
        )
        item_ai = await create_wardrobe_item(
            db,
            "char_demo",
            name="运动套装",
            category="outdoor",
            description="蓝色休闲运动套装",
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item_manual["id"],
            source="manual",
            locked_by_user=False,
        )

        # Direct atomic CAS with UNAVAILABLE_OUTFIT_FINGERPRINT fails closed immediately
        direct_res = await wear_outfit_if_unchanged(
            db,
            "char_demo",
            expected_updated_at="",
            expected_fingerprint=UNAVAILABLE_OUTFIT_FINGERPRINT,
            wardrobe_item_id=item_ai["id"],
            source="chat_change",
        )
        assert direct_res == {
            "status": "skipped_snapshot_unavailable",
            "current_outfit": None,
            "log": None,
        }

        unavailable_snapshots = {
            "char_demo": {
                "updated_at": "",
                "fingerprint": UNAVAILABLE_OUTFIT_FINGERPRINT,
            }
        }

        # Gate 1.5 direct switch carrying unavailable snapshot fails closed
        res_g15 = await process_chat_outfit_turn(
            db,
            _StubChatLLM([]),
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=300,
            user_text="换上运动套装吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "我换上运动套装"}],
            pre_decision={
                "has_outfit_change": True,
                "has_text_gift": False,
                "matched_item_id": item_ai["id"],
                "matched_confidence": 0.95,
                "is_plain_switch": True,
                "outfit_snapshots": unavailable_snapshots,
            },
        )
        assert res_g15["processed"] is False
        assert res_g15["skipped_reason"] == "skipped_snapshot_unavailable"

        # Formal LLM extraction with pre_decision=None and unavailable pre_turn_outfit_snapshots
        # MUST keep the sentinel (never re-read DB!) and block wear_item + custom_change + gift wear_immediately
        llm = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "wear_item",
                            "wardrobe_item_id": item_ai["id"],
                        }
                    ],
                    "gift": {
                        "is_clothing_gift": True,
                        "name": "赠礼针织衫",
                        "category": "outdoor",
                        "description": "米白色针织开衫",
                        "wear_immediately": True,
                        "recipient_char_ids": ["char_demo"],
                    },
                }
            ]
        )
        res_llm = await process_chat_outfit_turn(
            db,
            llm,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_living",
            room_char_ids=["char_demo"],
            trigger_message_id=301,
            user_text="送你一件针织衫立刻穿上",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "谢谢，我马上换上"}],
            pre_decision=None,
            allow_standalone_decision=False,
            pre_turn_outfit_snapshots=unavailable_snapshots,
        )
        assert res_llm["changes"] == []
        assert len(res_llm["gifts"]) == 1
        assert res_llm["gifts"][0]["worn_now"] is False

        cur = await get_current_outfit(db, "char_demo")
        assert cur is not None
        assert cur["wardrobe_item_id"] == item_manual["id"]
        assert cur["name"] == "手动深灰大衣"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_t63_late_msg_100_gift_wear_immediately_saves_to_wardrobe_but_never_overwrites_msg_101(
    tmp_path: Path,
) -> None:
    """[T63] Plan 100 -> Extraction 101 -> Late gift 100 wear_immediately (stored, NOT worn) -> Plan 100 skips."""
    settings, db = await _init_db(tmp_path)
    try:
        item = await create_wardrobe_item(
            db,
            "char_demo",
            name="白衬衫套装",
            category="outdoor",
            description="棉质白衬衫配直筒长裤",
        )
        await wear_outfit(
            db,
            "char_demo",
            wardrobe_item_id=item["id"],
            state_note="衣衫不整",
            source="chat_change",
            trigger_message_id=100,
        )
        plan_100 = await evaluate_departure_neatness(
            db,
            "char_demo",
            _geo("home_char_a_bedroom", "home", "char_bedroom"),
            _geo("home_living", "home", "living"),
        )
        assert plan_100.needs_dressing is True
        assert plan_100.expected_trigger_message_id == 100

        # Turn 101 writes newer outfit state (trigger_message_id=101)
        llm_101 = _StubChatLLM(
            [
                {
                    "changes": [
                        {
                            "character_id": "char_demo",
                            "action": "custom_change",
                            "wardrobe_item_id": item["id"],
                            "name": "白衬衫套装",
                            "description": "棉质白衬衫配直筒长裤",
                            "state_note": "领口微敞",
                        }
                    ],
                    "gift": {"is_clothing_gift": False},
                }
            ]
        )
        res_101 = await process_chat_outfit_turn(
            db,
            llm_101,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=101,
            user_text="领口有点散开了",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "呀，领口微敞了"}],
        )
        assert len(res_101["changes"]) == 1
        cur_101 = await get_current_outfit(db, "char_demo")
        assert cur_101 is not None
        assert cur_101["trigger_message_id"] == 101

        # Direct chat_gift CAS WITHOUT explicit skip_if_dressed_for_message=True STILL enforces monotonicity!
        direct_gift_cas = await wear_outfit_if_unchanged(
            db,
            "char_demo",
            expected_updated_at=str(cur_101["updated_at"]),
            expected_fingerprint=compute_outfit_fingerprint(cur_101),
            wardrobe_item_id=item["id"],
            source="chat_gift",
            trigger_message_id=100,
        )
        assert direct_gift_cas["status"] == "skipped_stale_message"

        # Late gift extraction for msg 100 (wear_immediately=True) saves item to wardrobe, MUST NOT wear it!
        llm_late_gift_100 = _StubChatLLM(
            [
                {
                    "changes": [],
                    "gift": {
                        "is_clothing_gift": True,
                        "name": "旧消息赠礼连衣裙",
                        "category": "outdoor",
                        "description": "浅粉色碎花连衣裙",
                        "wear_immediately": True,
                        "recipient_char_ids": ["char_demo"],
                    },
                }
            ]
        )
        res_late_gift = await process_chat_outfit_turn(
            db,
            llm_late_gift_100,
            settings,
            _RecordingWSHub(),
            room_key="in_person:home_char_a_bedroom",
            room_char_ids=["char_demo"],
            trigger_message_id=100,
            user_text="送你一条碎花连衣裙现在换上吧",
            reply_items=[{"character_id": "char_demo", "character_name": "角色甲", "content": "好喜欢，我马上穿上"}],
        )
        assert len(res_late_gift["gifts"]) == 1
        assert res_late_gift["gifts"][0]["worn_now"] is False
        assert res_late_gift["changes"] == []

        # Plan 100 executes afterwards -> trigger_message_id is still 101 > 100 -> skipped_changed!
        status_100, payload_100 = await apply_outfit_neatness_plan_detailed(db, "char_demo", plan_100)
        assert status_100 == "skipped_changed"
        assert payload_100 is None

        cur_final = await get_current_outfit(db, "char_demo")
        assert cur_final is not None
        assert cur_final["wardrobe_item_id"] == item["id"]
        assert cur_final["trigger_message_id"] == 101
        assert cur_final["state_note"] == "领口微敞"
    finally:
        await db.close()
