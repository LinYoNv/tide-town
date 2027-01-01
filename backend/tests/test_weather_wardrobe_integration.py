"""Local weather integration: real routes, SQLite, planner, prompt and outfit CAS."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.auth.deps import require_auth
from app.chat.timeline_service import TimelineService
from app.config import AppError
from app.main import create_app
from app.prompt.composer import PromptComposer
from app.prompt.templates import split_system_like_aether_8320
from app.world import free_dressing, wardrobe_store, weather_codes, weather_dressing, weather_provider, weather_service
from app.world.background_life import BackgroundLifeScheduler
from app.world.calendar_context import CalendarContextService, get_calendar_context
from app.world.schedule_service import ScheduleService
from app.world.state_service import StateService
from app.world.wardrobe_neatness import _pick_replacement_outfit, _score_wardrobe_item_for_context
from app.world.wardrobe_service import WardrobeService
from test_wardrobe_integration import RecordingWSHub, StubLLM, _init_base_db, _make_diverse_24h_slots

LOCATION = {"name": "上海", "latitude": 31.23, "longitude": 121.47, "timezone": "Asia/Shanghai"}
CONFIG = {"enabled": True, "location": LOCATION}
CID = "char_a"


def _snapshot(day=True, feels=11):
    stamp = datetime.now(timezone.utc).isoformat()
    return {
        "location": LOCATION, "observed_at": stamp, "fetched_at": stamp,
        "current": {"temperature_c": 13, "feels_like_c": feels, "weather_code": 61, "is_day": day},
        "today": {"morning_feels_c": 11, "noon_feels_c": 24, "range_c": 13},
    }


@pytest.fixture
async def town(tmp_path, monkeypatch):
    weather_service.reset_weather_runtime_state()
    cfg, db = await _init_base_db(tmp_path)
    fetch = AsyncMock(return_value=_snapshot())
    monkeypatch.setattr(weather_provider, "fetch_open_meteo_snapshot", fetch)
    try:
        yield cfg, db, fetch
    finally:
        await db.close()
        weather_service.reset_weather_runtime_state()


@pytest.fixture
async def client(town):
    cfg, db, _ = town
    app = create_app(cfg)
    app.state.container = SimpleNamespace(settings=cfg, db=db, wardrobe_service=WardrobeService(db=db, settings=cfg))
    app.dependency_overrides[require_auth] = lambda: None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as session:
        yield session


async def test_weather_routes_and_digest(client, town, monkeypatch):
    _, db, fetch = town
    search = AsyncMock(return_value=[LOCATION])
    monkeypatch.setattr(weather_provider, "search_cities", search)
    assert (await client.get("/api/weather/cities", params={"q": "上海"})).json()["cities"] == [LOCATION]
    saved = (await client.put("/api/weather/config", json=CONFIG)).json()
    assert saved["config"]["enabled"] and saved["view"]["mode"] == "real"
    fetch.assert_awaited_once()
    refreshed = (await client.post("/api/weather/refresh")).json()
    assert refreshed["config"]["enabled"]
    assert fetch.await_count == 2
    real = refreshed["view"]
    assert real["mode"] == "real"
    assert (await client.get("/api/weather")).json()["view"]["text"] == real["text"]
    digest = (await client.get("/api/town/digest")).json()
    assert digest["weather"] == real["text"] == await wardrobe_store.get_town_weather(db)
    assert digest["weather_code"] == 61 and digest["weather_is_day"] is True
    assert digest["weather_temp_c"] == 13 and digest["weather_feels_like_c"] == 11
    assert digest["weather_condition"] == real["condition"] and digest["weather_mode"] == "real"

    now = datetime.now(ZoneInfo("Asia/Shanghai")).replace(second=0, microsecond=0)
    monkeypatch.setattr(weather_service, "_utc_now", lambda: now.astimezone(timezone.utc))
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    for duration in ({"ttl_minutes": 60}, {"ttl_minutes": 180}, {"expires_at": midnight.isoformat()}):
        body = {"weather_code": 0, "is_day": False, "temperature_c": 20, **duration}
        data = (await client.put("/api/weather/override", json=body)).json()
        assert data["view"]["mode"] == "override"
        expiry = datetime.fromisoformat(data["override"]["expires_at"])
        expected = now + timedelta(minutes=duration["ttl_minutes"]) if "ttl_minutes" in duration else midnight
        assert abs((expiry - expected).total_seconds()) < 5
        digest = (await client.get("/api/town/digest")).json()
        assert digest["weather_code"] == 0 and digest["weather_is_day"] is False
        assert digest["weather_mode"] == "override"
    await db.set_config("town_weather_by_date", {"2020-01-01": "大雪"})
    old = (await client.get("/api/town/digest?date=2020-01-01")).json()
    assert old["weather"] == "大雪" and old["weather_code"] is None
    cleared = (await client.delete("/api/weather/override")).json()
    assert cleared["config"]["enabled"] and not weather_service.active_override(cleared["config"])
    assert cleared["cleared"] and cleared["view"]["mode"] == "real"


async def test_config_refresh_failure_and_active_override(client, monkeypatch):
    refresh = AsyncMock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(weather_service, "refresh_weather_if_due", refresh)
    saved = (await client.put("/api/weather/config", json=CONFIG)).json()
    assert saved["config"]["enabled"] and saved["view"]["mode"] == "virtual"
    refresh.assert_awaited_once()

    body = {"condition": "rain", "temperature_c": 14, "label": "雨"}
    data = (await client.put("/api/weather/override", json=body)).json()
    assert data["config"]["enabled"] and data["config"]["override"] == data["override"]
    assert data["view"]["text"] == "雨 14°C"
    saved = (await client.put("/api/weather/config", json=CONFIG)).json()
    assert saved["view"]["mode"] == "override"
    refresh.assert_awaited_once()


async def test_invalid_weather_requests(client, town):
    await weather_service.save_weather_config(town[1], CONFIG)
    assert (await client.get("/api/weather/cities?q=")).status_code == 422
    invalid = {"location": {"latitude": 120, "longitude": 10}}
    assert (await client.put("/api/weather/config", json=invalid)).status_code == 422
    for patch in ({"ttl_minutes": 0}, {"temperature_c": 999}, {"weather_code": 101},
                  {"condition": "invalid"}, {"expires_at": "2000-01-01T00:00:00Z"}):
        body = {"temperature_c": 20, "weather_code": 0, **patch}
        assert (await client.put("/api/weather/override", json=body)).status_code in (400, 422)
    assert (await client.get("/api/weather")).json()["view"]["mode"] == "virtual"


async def test_rain_outfit_scoring(town):
    _, db, _ = town
    await weather_service.save_weather_config(db, CONFIG)
    await weather_service.set_weather_override(db, weather_code=61, temperature_c=11)
    context = weather_codes.derive_weather_tags(11, 61)
    scores = []
    for name, tags in (("防风雨衣套装", ["冷", "雨"]), ("旧衣", []), ("夏日吊带裙", ["夏", "热"])):
        item = await wardrobe_store.create_wardrobe_item(
            db, CID, name=name, description=name, weather_tags=tags, is_favorite=name == "夏日吊带裙",
        )
        scores.append(_score_wardrobe_item_for_context(
            item, category_priority=("outdoor",), season="summer", weather_derived=context,
        )[1])
    assert scores[0] > scores[1] == 0 > scores[2]
    picked = await _pick_replacement_outfit(db, CID, {}, for_external=True, allow_re_wear_current=False)
    assert picked["target_outfit_name"] == "防风雨衣套装"


async def test_live_weather_only_changes_dynamic_prompt(town):
    cfg, db, fetch = town
    composer = PromptComposer(
        db=db, settings=cfg, timeline_service=TimelineService(db=db, settings=cfg),
        calendar_service=CalendarContextService(db=db, settings=cfg), state_service=StateService(db=db, settings=cfg),
    )
    await weather_service.save_weather_config(db, CONFIG)
    now = datetime.now(timezone.utc)
    prefixes = []
    for day in (True, False):
        fetch.return_value = _snapshot(day)
        await weather_service.refresh_weather_if_due(db, force=True)
        prompt = await composer.build(
            character_id=CID, channel="in_person", room_id="home_living", room_key="room:home_living",
            history_messages=[], now_utc=now,
            current_user_message={"id": 1, "seq": 1, "sender_type": "user", "sender_id": "user",
                                  "content": "你好", "created_at": now.isoformat(), "attachments": []},
        )
        prefix, blocks = split_system_like_aether_8320(prompt.system_prompt)
        prefixes.append(prefix)
        live = next(b for b in blocks if b.startswith("<live_state>"))
        assert "今日历法：" in live and "今日历法与天气：" not in live
        assert "\n当地天气：" in live and "体感 11°C" in live
        assert ("不描写当下阳光" in live) is not day
    assert prefixes[0] == prefixes[1] and "当地天气：" not in prefixes[0]


async def test_manual_wear_blocks_weather_even_with_current_fingerprint(town):
    cfg, db, _ = town
    await free_dressing.set_enabled(db, CID, True)
    await free_dressing.set_ai_enabled(db, CID, True)
    await weather_dressing.upsert_weather_dressing_state(db, CID, outerwear_removed_by_weather=True)
    await wardrobe_store.wear_outfit(db, CID, source="manual", name="手选套装", description="针织裙")
    outfit = await wardrobe_store.get_current_outfit_raw_for_cas(db, CID)
    state = await weather_dressing.get_weather_dressing_state(db, CID)
    assert state["manual_hold"] and not state["outerwear_removed_by_weather"]
    assert state["outfit_fingerprint"] == wardrobe_store.compute_outfit_fingerprint(outfit)
    result = await WardrobeService(db=db, settings=cfg).apply_weather_layer_adjustment(
        CID, expected_fingerprint=state["outfit_fingerprint"],
        next_layers=free_dressing.Layers(pieces=[{"slot": "one_piece", "name": "裙", "description": "裙"}]),
    )
    assert result["status"] == "skipped_manual_hold"
    assert await wardrobe_store.get_current_outfit_raw_for_cas(db, CID) == outfit


@pytest.mark.parametrize("complete", [True, False, None], ids=["complete", "incomplete", "invalid"])
async def test_real_schedule_and_silent_layers(town, complete, monkeypatch, caplog):
    cfg, db, _ = town
    await weather_service.save_weather_config(db, CONFIG)
    await weather_service.refresh_weather_if_due(db, force=True)
    await free_dressing.set_enabled(db, CID, True)
    await free_dressing.set_ai_enabled(db, CID, True)
    now = datetime.now(ZoneInfo("Asia/Shanghai")).replace(hour=8, minute=0)
    date = now.date().isoformat()
    await db.set_config("town_weather_by_date", {date: "原虚拟天气"})
    pieces = [{"slot": "outerwear", "name": "风衣", "visual_tags": "coat"}]
    if complete is None:
        monkeypatch.setattr("app.world.schedule_service._resolve_daily_layers", AsyncMock(side_effect=ValueError()))
    if complete:
        pieces.append({"slot": "one_piece", "name": "连衣裙", "visual_tags": "dress"})
    llm = StubLLM([{"town_weather": "模型编造", "daily_outfit": "备用针织套装",
                    "daily_layers": {"equip_pieces": pieces}, "slots": _make_diverse_24h_slots("home_char_a_bedroom")}])
    hub = RecordingWSHub()
    wardrobe = WardrobeService(db=db, settings=cfg, ws_hub=hub)
    sched = ScheduleService(db=db, settings=cfg, llm_client=llm, calendar_fn=get_calendar_context,
                            wardrobe_service=wardrobe)
    result = await sched.generate_daily_schedule(CID, local_date=date, now=now)
    assert result["generated"] and not result["fallback_used"] and len(llm.calls) == 1
    assert "daily_layers" in str(llm.calls[0]["messages"]) and "晨11°C/午24°C" in str(llm.calls[0]["messages"])
    assert await db.get_config("town_weather_by_date") == {date: "原虚拟天气"}
    outfit = await wardrobe_store.get_current_outfit_raw_for_cas(db, CID)
    assert outfit["source"] == "daily_gen"
    if complete is None:
        assert "Ignoring invalid daily_layers" in caplog.text
    if not complete:
        assert "free_layers" not in outfit and outfit["description"] == "备用针织套装"
        return
    state = await weather_dressing.get_weather_dressing_state(db, CID)
    assert state["baseline_feels_like_c"] == 11 and not state["manual_hold"]
    assert not state["outerwear_removed_by_weather"] and "coat" in outfit["visual_tags"]
    assert state["outfit_fingerprint"] == wardrobe_store.compute_outfit_fingerprint(outfit)
    await weather_service.set_weather_override(db, weather_code=0, temperature_c=30, ttl_minutes=60)
    background = BackgroundLifeScheduler(db=db, settings=cfg, schedule_service=sched)
    rooms = await sched._load_valid_rooms()
    for minute in (0, 1):
        await background._adjust_weather_layers(date, now.astimezone(timezone.utc) + timedelta(minutes=minute), rooms)
    adjusted = await wardrobe_store.get_current_outfit_raw_for_cas(db, CID)
    assert adjusted["source"] == "weather_adjust" and adjusted["free_layers"]["removed"] == ["outerwear"]
    assert adjusted["visual_tags"] == "dress"
    assert [event for event, _ in hub.events] == ["outfit.updated", "schedule.updated"]

    # Rain on departure can restore only a coat removed by the scheduler.
    await db.execute_write("UPDATE character_states SET activity_text = '准备出门' WHERE character_id = ?", (CID,))
    await weather_service.set_weather_override(db, weather_code=61, temperature_c=10, ttl_minutes=60)
    await background._adjust_weather_layers(date, now.astimezone(timezone.utc) + timedelta(minutes=2), rooms)
    restored = await wardrobe_store.get_current_outfit_raw_for_cas(db, CID)
    assert restored["free_layers"]["removed"] == [] and "coat" in restored["visual_tags"]
    manual = await free_dressing.apply(
        db, CID, free_dressing.ChangeSlot(
            version=wardrobe_store.compute_outfit_fingerprint(restored), slot="outerwear", worn=False,
        ), date,
    )
    state = await weather_dressing.get_weather_dressing_state(db, CID)
    assert state["manual_hold"] and not state["outerwear_removed_by_weather"]
    assert state["outfit_fingerprint"] == wardrobe_store.compute_outfit_fingerprint(manual)
    await background._adjust_weather_layers(date, now.astimezone(timezone.utc) + timedelta(minutes=3), rooms)
    assert await wardrobe_store.get_current_outfit_raw_for_cas(db, CID) == manual


async def test_minute_weather_skips_sleep_bath_busy_and_hot_chat(town, monkeypatch):
    cfg, db, _ = town
    await free_dressing.set_enabled(db, CID, True)
    await free_dressing.set_ai_enabled(db, CID, True)
    await weather_service.save_weather_config(db, CONFIG)
    await weather_service.set_weather_override(db, weather_code=0, temperature_c=29)
    sched = ScheduleService(db=db, settings=cfg, llm_client=None, calendar_fn=get_calendar_context)
    background = BackgroundLifeScheduler(db=db, settings=cfg, schedule_service=sched)
    now = datetime.now(timezone.utc)
    rooms = await sched._load_valid_rooms()
    adjust = AsyncMock()
    hold = AsyncMock(return_value=(True, "hot_chat"))
    monkeypatch.setattr(weather_dressing, "maybe_adjust_character_weather_layers", adjust)
    monkeypatch.setattr("app.world.background_life.has_active_wake_or_hot_chat_hold", hold)
    for sleep, activity, busy in (("asleep", "休息", None), ("awake", "泡澡", None),
                                  ("awake", "忙碌", (now + timedelta(minutes=2)).isoformat()),
                                  ("awake", "准备出门", None)):
        await db.execute_write(
            "UPDATE character_states SET sleep_state=?, activity_text=?, busy_until=? WHERE character_id=?",
            (sleep, activity, busy, CID),
        )
        await background._adjust_weather_layers(now.date().isoformat(), now, rooms)
    adjust.assert_not_awaited()
    hold.assert_awaited_once()
    hold.return_value = (False, "")
    await background._adjust_weather_layers(now.date().isoformat(), now, rooms)
    adjust.assert_awaited_once()
    assert adjust.await_args.kwargs["is_outdoor_or_departing"]


async def test_disabled_override_rejected_without_write(client, town):
    _, db, _ = town
    await weather_service.save_weather_config(db, {**CONFIG, "enabled": False})
    before = await db.get_config(weather_service.WEATHER_CONFIG_KEY, None)
    body = {"weather_code": 0, "temperature_c": 31}
    with pytest.raises(AppError) as error:
        await weather_service.set_weather_override(db, **body)
    assert error.value.status_code == 409 and error.value.code == "ERR_WEATHER_DISABLED"
    assert await db.get_config(weather_service.WEATHER_CONFIG_KEY, None) == before
    response = await client.put("/api/weather/override", json=body)
    assert response.status_code == 409
    assert await db.get_config(weather_service.WEATHER_CONFIG_KEY, None) == before
    expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    stale = {**before, "override": {**body, "expires_at": expires}}
    assert weather_service.active_override(stale) == {}


async def test_disabled_override_never_reaches_dressing(town, monkeypatch):
    cfg, db, _ = town
    await free_dressing.set_enabled(db, CID, True)
    await free_dressing.set_ai_enabled(db, CID, True)
    await weather_service.save_weather_config(db, CONFIG)
    await weather_service.set_weather_override(db, weather_code=0, temperature_c=31)
    await weather_service.save_weather_config(db, {"enabled": False})
    assert (await weather_service.get_effective_weather_view(db))["mode"] == "virtual"
    assert await weather_service.get_weather_snapshot(db, force=True) is None
    adjust = AsyncMock()
    monkeypatch.setattr(weather_dressing, "maybe_adjust_character_weather_layers", adjust)
    sched = ScheduleService(db=db, settings=cfg, llm_client=None, calendar_fn=get_calendar_context)
    background = BackgroundLifeScheduler(db=db, settings=cfg, schedule_service=sched)
    now = datetime.now(timezone.utc)
    await background._adjust_weather_layers(now.date().isoformat(), now, await sched._load_valid_rooms())
    adjust.assert_not_awaited()


async def test_stale_samples_preserve_manual_hold_and_ownership(town):
    _, db, _ = town
    for hold in (False, True):
        await weather_dressing.upsert_weather_dressing_state(
            db, CID, outfit_fingerprint="current", manual_hold=hold,
            outerwear_removed_by_weather=True, last_weather_sample_at="original",
        )
        for sample in ("new", ""):
            await weather_dressing._record_sample(db, CID, "current" if hold else "stale", sample)
            state = await weather_dressing.get_weather_dressing_state(db, CID)
            assert state["manual_hold"] == hold and state["outerwear_removed_by_weather"]
            assert state["last_weather_sample_at"] == "original"


@pytest.mark.parametrize("method", ["put", "post"])
async def test_refresh_returns_latest_config(client, town, method):
    _, db, fetch = town
    await weather_service.save_weather_config(db, CONFIG)

    async def changed_during_request(location):
        await weather_service.set_weather_override(db, weather_code=0, temperature_c=27)
        return _snapshot()

    fetch.side_effect = changed_during_request
    response = (await client.put("/api/weather/config", json=CONFIG) if method == "put"
                else await client.post("/api/weather/refresh"))
    assert response.status_code == 200
    data = response.json()
    assert data["config"] == await weather_service.get_weather_config(db)
    assert data["view"]["mode"] == "override" and data["config"]["override"] == data["view"]["override"]


async def test_weather_pick_saved_coat_with_explicit_consent(town):
    from app.world.map_service import get_active_world_id
    cfg, db, _ = town
    await free_dressing.set_enabled(db, CID, True)
    await free_dressing.set_ai_enabled(db, CID, True)
    await weather_service.save_weather_config(db, CONFIG)
    world = await get_active_world_id(db)
    async with db.write_transaction() as conn:
        await conn.execute("UPDATE worlds SET home_place_id=(SELECT place_id FROM rooms WHERE enabled=1 LIMIT 1) WHERE id=?", (world,))
        await conn.execute("UPDATE character_states SET room_id=(SELECT id FROM rooms WHERE enabled=1 LIMIT 1) WHERE character_id=?", (CID,))
    await free_dressing.collect(db, CID, free_dressing.Piece(slot='outerwear', name='厚外套', description='保暖'))
    service = WardrobeService(db=db, settings=cfg)
    now = datetime.now(timezone.utc)
    async def try_pick(minutes=0, departing=True):
        moment = now + timedelta(minutes=minutes)
        snap = {**_snapshot(feels=5), 'observed_at': moment.isoformat(), 'fetched_at': moment.isoformat()}
        snap["current"]["weather_code"] = 0
        return await weather_dressing.maybe_adjust_character_weather_layers(
            db, service, CID, snapshot=snap, is_outdoor_or_departing=departing, now=moment)
    for allow in (False, True):
        before = await free_dressing.read_current(db, CID)
        await service.wear_free_dressing(CID, free_dressing.ApplyDraft(
            version=free_dressing.snapshot(before)['version'], allow_weather=allow,
            pieces=[{'slot': 'one_piece', 'name': '裙', 'description': '连衣裙'}]))
        if not allow:
            assert (await try_pick())['reason'] == 'manual_hold'
    assert (await try_pick(departing=False))['reason'] == 'not_departing'
    assert (await try_pick())['reason'] == 'awaiting_second_sample'
    prior = await weather_dressing.get_weather_dressing_state(db, CID)
    assert await weather_dressing.describe_weather_status(db, CID, await free_dressing.read_current(db, CID))
    assert prior == await weather_dressing.get_weather_dressing_state(db, CID)
    # A new provider observation can already be cached before the two-minute departure window.
    assert (await try_pick(15, departing=False))["reason"] == "not_departing"
    result = await try_pick(15)
    assert result['applied'], result
    layers = free_dressing.layers_of(await free_dressing.read_current(db, CID))
    assert {piece.name for piece in layers.active()} == {'厚外套', '裙'}


@pytest.fixture
async def dressed(town):
    cfg, db, _ = town
    await free_dressing.set_enabled(db, CID, True)
    await free_dressing.set_ai_enabled(db, CID, True)
    await weather_service.save_weather_config(db, CONFIG)
    wardrobe = WardrobeService(db=db, settings=cfg)
    await wardrobe.wear_free_dressing(CID, free_dressing.ApplyDraft(
        version=free_dressing.snapshot(await free_dressing.read_current(db, CID))["version"],
        pieces=[{"slot": "one_piece", "name": "裙", "description": "连衣裙"}], allow_weather=True,
    ))
    sched = ScheduleService(db=db, settings=cfg, llm_client=None, calendar_fn=get_calendar_context,
                            wardrobe_service=wardrobe)
    background = BackgroundLifeScheduler(db=db, settings=cfg, schedule_service=sched)
    return db, wardrobe, background, await sched._load_valid_rooms()


async def test_preview_override_and_scheduler_gates(dressed, monkeypatch):
    db, _, background, rooms = dressed
    await weather_service.set_weather_override(db, weather_code=0, temperature_c=8)
    current = await free_dressing.read_current(db, CID)
    before = await weather_dressing.get_weather_dressing_state(db, CID)
    assert (await weather_dressing.describe_weather_status(db, CID, current)).startswith("体感 8℃")
    assert await weather_dressing.get_weather_dressing_state(db, CID) == before
    hold = AsyncMock(return_value=(True, "hot_chat"))
    monkeypatch.setattr("app.world.background_life.has_active_wake_or_hot_chat_hold", hold)
    now = datetime.now(timezone.utc)
    for enabled, expected in ((1, "角色正在休息或忙碌"), (0, "角色已停用")):
        await db.execute_write("UPDATE characters SET enabled=? WHERE id=?", (enabled, CID))
        assert await weather_dressing.describe_weather_status(db, CID, current) == expected
        await background._adjust_weather_layers(now.date().isoformat(), now, rooms)
        assert await weather_dressing.get_weather_dressing_state(db, CID) == before
    assert hold.await_count == 2


async def test_wear_commits_despite_preview_failure(client, town, monkeypatch, caplog):
    _, db, _ = town
    await free_dressing.set_enabled(db, CID, True)
    monkeypatch.setattr(weather_dressing, "describe_weather_status", AsyncMock(side_effect=RuntimeError("preview")))
    response = await client.post(f"/api/wardrobe/free/{CID}/wear", json={
        "version": free_dressing.snapshot(await free_dressing.read_current(db, CID))["version"],
        "pieces": [{"slot": "one_piece", "name": "裙", "description": "连衣裙"}],
    })
    assert response.status_code == 200, response.text
    assert response.json()["weather_status"] is None and "Weather preview failed" in caplog.text
    assert free_dressing.layers_of(await free_dressing.read_current(db, CID)).active()[0].name == "裙"


@pytest.mark.parametrize("legacy_fingerprint", [False, True], ids=["current", "legacy"])
async def test_warm_samples_remove_puffer_without_restoring_in_summer_rain(dressed, legacy_fingerprint):
    db, wardrobe, _, _ = dressed
    await wardrobe.wear_free_dressing(CID, free_dressing.ApplyDraft(
        version=free_dressing.snapshot(await free_dressing.read_current(db, CID))["version"],
        pieces=[{"slot": "one_piece", "name": "裙", "description": "连衣裙"},
                {"slot": "outerwear", "name": "厚羽绒服", "description": "防水加厚"}],
        allow_weather=True,
    ))
    fingerprint = free_dressing.snapshot(await free_dressing.read_current(db, CID))["version"]
    if legacy_fingerprint:
        await weather_dressing.upsert_weather_dressing_state(db, CID, outfit_fingerprint="legacy")

    now = datetime.now(timezone.utc)

    async def observe(minutes, *, departing=False):
        moment = now + timedelta(minutes=minutes)
        snap = {**_snapshot(feels=25 if departing else 30), "observed_at": moment.isoformat(),
                "fetched_at": moment.isoformat()}
        if not departing:
            snap["current"]["weather_code"] = 0
        return await weather_dressing.maybe_adjust_character_weather_layers(
            db, wardrobe, CID, snapshot=snap, now=moment, is_outdoor_or_departing=departing)

    assert (await observe(0))["reason"] == "recording_first_sample"
    state = await weather_dressing.get_weather_dressing_state(db, CID)
    assert state["outfit_fingerprint"] == fingerprint and state["last_weather_sample_at"]
    assert not state["manual_hold"] and not state["outerwear_removed_by_weather"]
    result = await observe(1)
    assert result["applied"] and result["action"] == weather_dressing.ACTION_REMOVE_OUTERWEAR
    rain = await observe(2, departing=True)
    assert not rain["applied"] and rain["reason"] == "no_suitable_outerwear"
    assert free_dressing.layers_of(await free_dressing.read_current(db, CID)).removed == ["outerwear"]


async def test_summer_rain_rejects_heavy_coat_and_picks_raincoat(dressed):
    db, wardrobe, _, _ = dressed

    async def depart():
        return await weather_dressing.maybe_adjust_character_weather_layers(
            db, wardrobe, CID, snapshot=_snapshot(feels=25), is_outdoor_or_departing=True)

    await free_dressing.collect(db, CID, free_dressing.Piece(slot="outerwear", name="羽绒服", description="防水加厚"))
    assert (await depart())["reason"] == "no_suitable_outerwear"
    await free_dressing.collect(db, CID, free_dressing.Piece(slot="outerwear", name="雨衣", description="轻薄防水"))
    assert (await depart())["action"] == weather_dressing.ACTION_EQUIP_OUTERWEAR
    layers = free_dressing.layers_of(await free_dressing.read_current(db, CID))
    assert {p.name for p in layers.active()} == {"裙", "雨衣"}


@pytest.mark.parametrize("race", [None, "leave", "delete"])
async def test_scheduler_samples_at_home_and_rechecks_on_commit(dressed, monkeypatch, race):
    db, wardrobe, background, rooms = dressed
    coat = await free_dressing.collect(db, CID, free_dressing.Piece(slot="outerwear", name="大衣", description="厚"))
    now = datetime.now(timezone.utc)

    async def tick(minute):
        await background._adjust_weather_layers(now.date().isoformat(), now + timedelta(minutes=minute), rooms)

    await weather_service.set_weather_override(db, weather_code=0, temperature_c=5)
    await tick(0)
    state = await weather_dressing.get_weather_dressing_state(db, CID)
    assert state["last_weather_sample_at"] == now.isoformat() and not state["last_action"]
    await weather_service.set_weather_override(db, weather_code=0, temperature_c=23)
    await tick(1)
    assert not (await weather_dressing.get_weather_dressing_state(db, CID))["last_weather_sample_at"]
    await weather_service.set_weather_override(db, weather_code=0, temperature_c=5)
    await tick(2)
    await db.execute_write("UPDATE character_states SET activity_text='准备出门' WHERE character_id=?", (CID,))
    commit = wardrobe.apply_weather_layer_adjustment
    statuses = []

    async def intercept(*args, **kwargs):
        if race == "leave":
            await db.execute_write("UPDATE character_states SET room_id='cafe_window' WHERE character_id=?", (CID,))
        elif race == "delete":
            await db.execute_write("DELETE FROM wardrobe_pieces WHERE id=?", (coat["id"],))
        result = await commit(*args, **kwargs)
        statuses.append(result["status"])
        return result

    monkeypatch.setattr(wardrobe, "apply_weather_layer_adjustment", intercept)
    await tick(3)
    assert statuses == ["skipped_wardrobe_changed" if race else "applied"]
    layers = free_dressing.layers_of(await free_dressing.read_current(db, CID))
    assert {p.name for p in layers.active()} == ({"裙"} if race else {"裙", "大衣"})
    state = await weather_dressing.get_weather_dressing_state(db, CID)
    assert state["last_action"] == ("" if race else weather_dressing.ACTION_EQUIP_OUTERWEAR)


async def test_rain_departure_respects_new_coat_cooldown(dressed):
    db, wardrobe, _, _ = dressed
    await free_dressing.collect(db, CID, free_dressing.Piece(slot="outerwear", name="雨衣", description="轻薄"))
    now = datetime.now(timezone.utc)
    await weather_dressing.upsert_weather_dressing_state(db, CID, last_action_at=now.isoformat())
    for minutes, expected in ((89, "cooldown"), (90, "precipitation_outdoors")):
        moment = now + timedelta(minutes=minutes)
        snap = {**_snapshot(feels=25), "observed_at": moment.isoformat(), "fetched_at": moment.isoformat()}
        result = await weather_dressing.maybe_adjust_character_weather_layers(
            db, wardrobe, CID, snapshot=snap, now=moment, is_outdoor_or_departing=True)
        assert result["reason"] == expected
        assert result["applied"] == (minutes == 90)
