"""Comprehensive tests for M3-Step1 Worldbook (Lorebook) engine & REST API (M3-04, M3-05)."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import characters as characters_api
from app.api import worldbook as worldbook_api
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.runtime import AppContainer
from app.worldbook.engine import WorldbookEngine

TEST_PASSWORD = "WorldbookTestPassword!2026"

ROUNDTRIP_FIELDS = (
    "id",
    "name",
    "content",
    "enabled",
    "trigger_mode",
    "keywords",
    "secondary_keys",
    "secondary_logic",
    "scan_depth",
    "insertion_slot",
    "priority",
    "scope_character_id",
    "scope_place_id",
    "scope_room_id",
)


def _build_worldbook_test_app(tmp_path: Path) -> FastAPI:
    """Create an isolated FastAPI test app mounting auth, characters, and worldbook routers."""
    cfg = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
        )
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(characters_api.router)
    app.include_router(worldbook_api.router)
    return app


def _login(client: TestClient) -> str:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return token


def _seed_characters(client: TestClient) -> None:
    for cid, name, room_id in [
        ("char_a", "小晴", "home_char_a_bedroom"),
        ("char_b", "晚星", "cafe_window"),
    ]:
        r = client.post(
            "/api/characters",
            json={
                "id": cid,
                "name": name,
                "persona_text": f"{name}的人设原文",
                "room_id": room_id,
                "enabled": True,
            },
        )
        assert r.status_code == 201


def _canonical_entry_tuple(entry: dict[str, Any]) -> tuple[Any, ...]:
    vals: list[Any] = []
    for k in ROUNDTRIP_FIELDS:
        v = entry[k]
        if isinstance(v, list):
            vals.append(tuple(v))
        else:
            vals.append(v)
    return tuple(vals)


# ---------------------------------------------------------------------------
# 1. Authentication guard (401 on every endpoint)
# ---------------------------------------------------------------------------


def test_worldbook_routes_require_auth(tmp_path: Path) -> None:
    app = _build_worldbook_test_app(tmp_path)
    with TestClient(app) as client:
        for method, path, payload in [
            ("GET", "/api/worldbook", None),
            ("POST", "/api/worldbook", {"name": "未认证", "content": "内容"}),
            ("GET", "/api/worldbook/wb_any", None),
            ("PUT", "/api/worldbook/wb_any", {"name": "改名"}),
            ("DELETE", "/api/worldbook/wb_any", None),
            ("POST", "/api/worldbook/test", {"messages": ["hello"]}),
            ("GET", "/api/worldbook/export", None),
            ("POST", "/api/worldbook/import", {"entries": []}),
        ]:
            resp = client.request(method, path, json=payload)
            assert resp.status_code == 401, (
                f"Expected 401 for unauthenticated {method} {path}, got {resp.status_code}"
            )


# ---------------------------------------------------------------------------
# 2. CRUD, validation & verbatim content preservation
# ---------------------------------------------------------------------------


def test_worldbook_crud_validation_and_verbatim_content(tmp_path: Path) -> None:
    app = _build_worldbook_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)
        _seed_characters(client)

        verbatim_content = "  \n  保留前导空格、换行与尾随制表符\t  \n"
        created = client.post(
            "/api/worldbook",
            json={
                "id": "wb_verbatim",
                "name": "原文保护词条",
                "content": verbatim_content,
                "trigger_mode": "constant",
                "priority": 15,
                "scope_character_id": "char_a",
                "scope_place_id": "cafe",
                "scope_room_id": "cafe_window",
            },
        )
        assert created.status_code == 201
        data = created.json()
        assert data["id"] == "wb_verbatim"
        assert data["content"] == verbatim_content  # MUST NOT strip()
        assert data["insertion_slot"] == "static_prefix"  # default for constant

        # Duplicate ID -> 409
        dup = client.post(
            "/api/worldbook",
            json={"id": "wb_verbatim", "name": "重复", "content": "abc"},
        )
        assert dup.status_code == 409

        # Get by ID preserves verbatim content
        fetched = client.get("/api/worldbook/wb_verbatim")
        assert fetched.status_code == 200
        assert fetched.json()["content"] == verbatim_content

        # Filter listing by scopes
        listed_match = client.get(
            "/api/worldbook",
            params={
                "scope_character_id": "char_a",
                "scope_place_id": "cafe",
                "scope_room_id": "cafe_window",
                "enabled_only": "true",
            },
        )
        assert listed_match.status_code == 200
        assert [e["id"] for e in listed_match.json()["entries"]] == ["wb_verbatim"]

        listed_miss = client.get("/api/worldbook", params={"scope_character_id": "char_b"})
        assert listed_miss.status_code == 200
        assert listed_miss.json()["entries"] == []

        # Partial update: keep verbatim content untouched and clear scope_room_id back to NULL
        updated_content = "\t更新后的原文也要保留末尾空格   "
        updated = client.put(
            "/api/worldbook/wb_verbatim",
            json={
                "content": updated_content,
                "scope_room_id": None,
                "enabled": False,
            },
        )
        assert updated.status_code == 200
        u_data = updated.json()
        assert u_data["content"] == updated_content
        assert u_data["scope_room_id"] is None
        assert u_data["scope_place_id"] == "cafe"
        assert u_data["enabled"] is False

        # enabled_only filters disabled entry
        assert client.get("/api/worldbook", params={"enabled_only": "true"}).json()["entries"] == []
        assert len(client.get("/api/worldbook").json()["entries"]) == 1

        # Validation failures (all 400)
        for bad_payload in [
            {"name": "坏触发模式", "content": "x", "trigger_mode": "fuzzy"},
            {"name": "坏次级逻辑", "content": "x", "secondary_logic": "xor"},
            {"name": "坏槽位", "content": "x", "insertion_slot": "middle"},
            {"name": "坏正则", "content": "x", "trigger_mode": "regex", "keywords": ["[unclosed"]},
            {"name": "空白内容", "content": "   \n\t  "},
            {"name": "不存在角色", "content": "x", "scope_character_id": "ghost_char"},
            {"name": "不存在地点", "content": "x", "scope_place_id": "ghost_place"},
            {"name": "不存在房间", "content": "x", "scope_room_id": "ghost_room"},
            # Mismatched place vs room (home_living does not belong to cafe)
            {
                "name": "地点房间不匹配",
                "content": "x",
                "scope_place_id": "cafe",
                "scope_room_id": "home_living",
            },
        ]:
            resp = client.post("/api/worldbook", json=bad_payload)
            assert resp.status_code == 400, f"Expected 400 for {bad_payload}, got {resp.status_code}"

        # Switching an entry to regex mode validates existing keywords
        bad_kw_entry = client.post(
            "/api/worldbook",
            json={
                "id": "wb_switch_regex",
                "name": "待切换词条",
                "content": "正文",
                "trigger_mode": "keyword",
                "keywords": ["(未闭合正则"],
            },
        )
        assert bad_kw_entry.status_code == 201
        switch_fail = client.put("/api/worldbook/wb_switch_regex", json={"trigger_mode": "regex"})
        assert switch_fail.status_code == 400
        assert switch_fail.json()["error"]["code"] == "ERR_WORLDBOOK_INVALID_REGEX"

        # Delete & 404 check
        deleted = client.delete("/api/worldbook/wb_verbatim")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": True, "id": "wb_verbatim"}
        assert client.get("/api/worldbook/wb_verbatim").status_code == 404


# ---------------------------------------------------------------------------
# 3. M3-04: constant, keyword + secondary logic, regex, 3-level scope,
#    R1<->R2 cycle-safe recursion + depth cap, and budget dropped_items
# ---------------------------------------------------------------------------


def test_m3_04_triggers_secondary_logic_and_scan_depth(tmp_path: Path) -> None:
    app = _build_worldbook_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        # C1: constant -> static_prefix
        assert client.post(
            "/api/worldbook",
            json={
                "id": "wb_c1",
                "name": "C1-小镇常驻设定",
                "content": "海风轻拂的宁静小镇，傍晚六点钟楼会响。",
                "trigger_mode": "constant",
                "insertion_slot": "static_prefix",
                "priority": 10,
            },
        ).status_code == 201

        # K1: keyword + not_any exclusion
        assert client.post(
            "/api/worldbook",
            json={
                "id": "wb_k1",
                "name": "K1-手冲咖啡菜单",
                "content": "街角咖啡馆隐藏菜单是柑橘香气手冲瑰夏。",
                "trigger_mode": "keyword",
                "keywords": ["Latte", "拿铁"],
                "secondary_keys": ["不喝", "过敏"],
                "secondary_logic": "not_any",
                "scan_depth": 2,
                "insertion_slot": "dynamic_tail",
                "priority": 20,
            },
        ).status_code == 201

        # K2: keyword + and_any
        assert client.post(
            "/api/worldbook",
            json={
                "id": "wb_k2",
                "name": "K2-雨天约定",
                "content": "每逢雨天书店二楼露台会收起藤椅。",
                "trigger_mode": "keyword",
                "keywords": ["露台"],
                "secondary_keys": ["下雨", "撑伞"],
                "secondary_logic": "and_any",
                "priority": 30,
            },
        ).status_code == 201

        # K3: keyword + and_all
        assert client.post(
            "/api/worldbook",
            json={
                "id": "wb_k3",
                "name": "K3-双钥匙密室",
                "content": "只有同时集齐星月徽章与铜钥匙才能打开阁楼。",
                "trigger_mode": "keyword",
                "keywords": ["阁楼"],
                "secondary_keys": ["徽章", "铜钥匙"],
                "secondary_logic": "and_all",
                "priority": 40,
            },
        ).status_code == 201

        # X1: regex trigger (both Python regex and JS-style /.../i)
        assert client.post(
            "/api/worldbook",
            json={
                "id": "wb_x1",
                "name": "X1-法阵等级正则",
                "content": "高阶法阵需要月光石作为能源。",
                "trigger_mode": "regex",
                "keywords": [r"法阵\d+级", r"/星辰.*契约/i"],
                "priority": 50,
            },
        ).status_code == 201

        # 1) Empty messages -> only C1 in static_prefix
        r_empty = client.post("/api/worldbook/test", json={"messages": []}).json()
        assert [e["id"] for e in r_empty["static_entries"]] == ["wb_c1"]
        assert r_empty["dynamic_entries"] == []
        assert "傍晚六点钟楼会响" in r_empty["static_text"]
        assert r_empty["dynamic_text"] == ""
        assert r_empty["matched_entries"][0]["hit"] == "constant"
        assert r_empty["matched_entries"][0]["insertion_slot"] == "static_prefix"

        # 2) K1 positive case-insensitive hit ("latte")
        r_k1_hit = client.post(
            "/api/worldbook/test",
            json={"messages": ["今天想点一杯冰 latte"]},
        ).json()
        assert {e["id"] for e in r_k1_hit["matched_entries"]} == {"wb_c1", "wb_k1"}
        k1_meta = next(e for e in r_k1_hit["matched_entries"] if e["id"] == "wb_k1")
        assert k1_meta["hit"] == "Latte"
        assert k1_meta["insertion_slot"] == "dynamic_tail"

        # 3) K1 negative counterexample: not_any exclusion blocks trigger!
        r_k1_blocked = client.post(
            "/api/worldbook/test",
            json={"messages": ["虽然拿铁很香，但我今天不喝咖啡"]},
        ).json()
        assert {e["id"] for e in r_k1_blocked["matched_entries"]} == {"wb_c1"}

        # 4) K1 scan_depth=2: keyword in message #1 of 3 is outside scan window -> no hit
        r_depth_miss = client.post(
            "/api/worldbook/test",
            json={"messages": ["我想喝拿铁", "先去散步吧", "天气真不错"]},
        ).json()
        assert {e["id"] for e in r_depth_miss["matched_entries"]} == {"wb_c1"}

        # 5) K2 and_any: fails without secondary key, triggers with one secondary key
        r_k2_miss = client.post("/api/worldbook/test", json={"messages": ["去露台坐坐"]}).json()
        assert "wb_k2" not in {e["id"] for e in r_k2_miss["matched_entries"]}
        r_k2_hit = client.post("/api/worldbook/test", json={"messages": ["外面下雨了，去露台看看"]}).json()
        assert "wb_k2" in {e["id"] for e in r_k2_hit["matched_entries"]}

        # 6) K3 and_all: fails with only one secondary key, triggers with all secondary keys
        r_k3_partial = client.post(
            "/api/worldbook/test", json={"messages": ["阁楼里有一枚徽章"]}
        ).json()
        assert "wb_k3" not in {e["id"] for e in r_k3_partial["matched_entries"]}
        r_k3_all = client.post(
            "/api/worldbook/test", json={"messages": ["拿上徽章和铜钥匙去阁楼"]}
        ).json()
        assert "wb_k3" in {e["id"] for e in r_k3_all["matched_entries"]}

        # 7) X1 regex hit (both Python regex and /.../i regex)
        r_x1_py = client.post("/api/worldbook/test", json={"messages": ["启动法阵3级"]}).json()
        x1_meta = next(e for e in r_x1_py["matched_entries"] if e["id"] == "wb_x1")
        assert x1_meta["hit"] == "法阵3级"
        assert x1_meta["trigger_mode"] == "regex"

        r_x1_js = client.post(
            "/api/worldbook/test", json={"messages": ["古老的星辰永恒契约生效了"]}
        ).json()
        x1_meta_js = next(e for e in r_x1_js["matched_entries"] if e["id"] == "wb_x1")
        assert x1_meta_js["hit"] == "星辰永恒契约"

        # Path-like regex starting with "/" must NOT be misparsed as invalid JS flags
        assert client.post(
            "/api/worldbook",
            json={
                "id": "wb_x_path",
                "name": "路径正则",
                "content": "命中路径设定",
                "trigger_mode": "regex",
                "keywords": [r"/cafe/menu/\d+"],
                "priority": 60,
            },
        ).status_code == 201
        r_path = client.post(
            "/api/worldbook/test", json={"messages": ["查看 /cafe/menu/42 详情"]}
        ).json()
        assert "wb_x_path" in {e["id"] for e in r_path["matched_entries"]}


def test_m3_04_three_level_scope_hard_filtering(tmp_path: Path) -> None:
    app = _build_worldbook_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)
        _seed_characters(client)

        entries = [
            {
                "id": "wb_global",
                "name": "全局常驻",
                "content": "全局设定",
                "trigger_mode": "constant",
                "priority": 10,
            },
            {
                "id": "wb_char_a",
                "name": "仅角色A",
                "content": "角色A专属秘密",
                "trigger_mode": "constant",
                "priority": 20,
                "scope_character_id": "char_a",
            },
            {
                "id": "wb_place_cafe",
                "name": "仅咖啡馆地点",
                "content": "咖啡馆整体氛围",
                "trigger_mode": "keyword",
                "keywords": ["菜单"],
                "priority": 30,
                "scope_place_id": "cafe",
            },
            {
                "id": "wb_room_living",
                "name": "仅客厅房间",
                "content": "客厅落地窗旁的抱枕",
                "trigger_mode": "constant",
                "priority": 40,
                "scope_room_id": "home_living",
            },
            {
                "id": "wb_combo_strict",
                "name": "三级联合限定",
                "content": "仅角色A在咖啡馆窗边卡座生效",
                "trigger_mode": "constant",
                "priority": 50,
                "scope_character_id": "char_a",
                "scope_place_id": "cafe",
                "scope_room_id": "cafe_window",
            },
        ]
        for entry in entries:
            assert client.post("/api/worldbook", json=entry).status_code == 201

        # In cafe_window with char_a (place_id inferred from room_id!)
        r_cafe_a = client.post(
            "/api/worldbook/test",
            json={
                "messages": ["看看菜单"],
                "character_id": "char_a",
                "room_id": "cafe_window",
            },
        ).json()
        assert {e["id"] for e in r_cafe_a["matched_entries"]} == {
            "wb_global",
            "wb_char_a",
            "wb_place_cafe",
            "wb_combo_strict",
        }

        # Switch to char_b in cafe_window -> char_a & combo_strict disappear immediately
        r_cafe_b = client.post(
            "/api/worldbook/test",
            json={
                "messages": ["看看菜单"],
                "character_id": "char_b",
                "place_id": "cafe",
                "room_id": "cafe_window",
            },
        ).json()
        assert {e["id"] for e in r_cafe_b["matched_entries"]} == {
            "wb_global",
            "wb_place_cafe",
        }

        # Move char_a to cafe_bar (same place cafe, different room) -> combo_strict exits, place_cafe stays
        r_cafe_bar = client.post(
            "/api/worldbook/test",
            json={
                "messages": ["看看菜单"],
                "character_id": "char_a",
                "place_id": "cafe",
                "room_id": "cafe_bar",
            },
        ).json()
        assert {e["id"] for e in r_cafe_bar["matched_entries"]} == {
            "wb_global",
            "wb_char_a",
            "wb_place_cafe",
        }

        # Move to home_living -> place_cafe exits, room_living activates
        r_home_living = client.post(
            "/api/worldbook/test",
            json={
                "messages": ["看看菜单"],
                "character_id": "char_a",
                "place_id": "home",
                "room_id": "home_living",
            },
        ).json()
        assert {e["id"] for e in r_home_living["matched_entries"]} == {
            "wb_global",
            "wb_char_a",
            "wb_room_living",
        }

        # Leave home_living for home_kitchen -> room_living exits immediately
        r_home_kitchen = client.post(
            "/api/worldbook/test",
            json={
                "messages": ["看看菜单"],
                "character_id": "char_a",
                "place_id": "home",
                "room_id": "home_kitchen",
            },
        ).json()
        assert {e["id"] for e in r_home_kitchen["matched_entries"]} == {
            "wb_global",
            "wb_char_a",
        }


def test_m3_04_recursion_cycle_prevention_and_depth_cap(tmp_path: Path) -> None:
    app = _build_worldbook_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        # Mutual cycle R1 <-> R2 plus deeper chain R2 -> R3 -> R4
        chain = [
            {
                "id": "wb_r1",
                "name": "R1-星月塔",
                "content": "星月塔深处悬着古老的潮汐之钟。",
                "trigger_mode": "keyword",
                "keywords": ["星月塔"],
                "priority": 10,
            },
            {
                "id": "wb_r2",
                "name": "R2-潮汐之钟",
                "content": "潮汐之钟本属星月塔，敲响它会唤醒沉雾灯塔。",
                "trigger_mode": "keyword",
                "keywords": ["潮汐之钟"],
                "secondary_keys": ["静音禁令"],
                "secondary_logic": "not_any",
                "priority": 20,
            },
            {
                "id": "wb_r3",
                "name": "R3-沉雾灯塔",
                "content": "沉雾灯塔下方藏着珊瑚秘钥。",
                "trigger_mode": "keyword",
                "keywords": ["沉雾灯塔"],
                "priority": 30,
            },
            {
                "id": "wb_r4",
                "name": "R4-珊瑚秘钥",
                "content": "珊瑚秘钥可通往深海图书馆。",
                "trigger_mode": "keyword",
                "keywords": ["珊瑚秘钥"],
                "priority": 40,
            },
        ]
        for item in chain:
            assert client.post("/api/worldbook", json=item).status_code == 201

        # recursion_enabled=False -> only R1
        r_no_rec = client.post(
            "/api/worldbook/test",
            json={"messages": ["听说星月塔很有名"], "recursion_enabled": False},
        ).json()
        assert [(e["id"], e["recursion_depth"]) for e in r_no_rec["matched_entries"]] == [
            ("wb_r1", 0),
        ]

        # Default recursion_depth=1 -> R1 (depth 0) + R2 (depth 1); R1<->R2 cycle terminated cleanly!
        r_depth1 = client.post(
            "/api/worldbook/test",
            json={"messages": ["听说星月塔很有名"], "recursion_depth": 1},
        ).json()
        assert [(e["id"], e["recursion_depth"]) for e in r_depth1["matched_entries"]] == [
            ("wb_r1", 0),
            ("wb_r2", 1),
        ]

        # Requested recursion_depth=5 MUST clamp to hard cap 2 -> R1(0), R2(1), R3(2); R4 NEVER triggers!
        r_clamped = client.post(
            "/api/worldbook/test",
            json={"messages": ["听说星月塔很有名"], "recursion_depth": 5},
        ).json()
        assert [(e["id"], e["recursion_depth"]) for e in r_clamped["matched_entries"]] == [
            ("wb_r1", 0),
            ("wb_r2", 1),
            ("wb_r3", 2),
        ]

        # Recursion respects user-message not_any exclusion ("静音禁令" suppresses R2 & downstream R3)
        r_blocked = client.post(
            "/api/worldbook/test",
            json={"messages": ["星月塔今天执行静音禁令"], "recursion_depth": 2},
        ).json()
        assert [(e["id"], e["recursion_depth"]) for e in r_blocked["matched_entries"]] == [
            ("wb_r1", 0),
        ]


def test_m3_04_budget_priority_decoupling_and_dropped_items(tmp_path: Path) -> None:
    app = _build_worldbook_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        # Low-priority depth-0 trigger (priority=200) recursively pulls a high-priority entry (priority=5),
        # plus an oversize entry (priority=1) and a medium-priority constant entry (priority=10).
        entries = [
            {
                "id": "wb_oversize",
                "name": "超大百科全书",
                "content": "长" * 80,
                "trigger_mode": "constant",
                "insertion_slot": "static_prefix",
                "priority": 1,
            },
            {
                "id": "wb_high_rec",
                "name": "高优递归词条",
                "content": "核心法则：月光下不可撒谎。",  # 13 chars
                "trigger_mode": "keyword",
                "keywords": ["核心法则"],
                "insertion_slot": "dynamic_tail",
                "priority": 5,
            },
            {
                "id": "wb_mid_const",
                "name": "中优常驻词条",
                "content": "小镇傍晚六点敲钟。",  # 9 chars
                "trigger_mode": "constant",
                "insertion_slot": "static_prefix",
                "priority": 10,
            },
            {
                "id": "wb_low_trigger",
                "name": "低优触发入口",
                "content": "触发关键词核心法则并附带很长很长的补充说明文字用于撑爆预算。",  # 30 chars
                "trigger_mode": "keyword",
                "keywords": ["入口"],
                "insertion_slot": "dynamic_tail",
                "priority": 200,
            },
        ]
        for e in entries:
            assert client.post("/api/worldbook", json=e).status_code == 201

        # max_chars=30:
        # - wb_oversize (80 chars > 30) -> dropped reason="oversize"
        # - wb_high_rec (priority=5, 13 chars) -> KEPT (even though discovered at depth 1!)
        # - wb_mid_const (priority=10, 9 chars, static slot sep=0) -> KEPT (13 + 9 = 22 <= 30)
        # - wb_low_trigger (priority=200, 30 chars, dynamic slot sep=1 -> 22+1+30=53 > 30) -> dropped reason="budget"
        res = client.post(
            "/api/worldbook/test",
            json={"messages": ["进入入口"], "max_chars": 30, "recursion_depth": 1},
        ).json()

        assert [e["id"] for e in res["matched_entries"]] == ["wb_high_rec", "wb_mid_const"]
        assert [e["id"] for e in res["static_entries"]] == ["wb_mid_const"]
        assert [e["id"] for e in res["dynamic_entries"]] == ["wb_high_rec"]
        assert res["static_text"] == "小镇傍晚六点敲钟。"
        assert res["dynamic_text"] == "核心法则：月光下不可撒谎。"
        assert res["used_chars"] == len(res["static_text"]) + len(res["dynamic_text"]) <= 30

        dropped_by_id = {d["id"]: d for d in res["dropped_items"]}
        assert set(dropped_by_id.keys()) == {"wb_oversize", "wb_low_trigger"}
        assert dropped_by_id["wb_oversize"]["reason"] == "oversize"
        assert dropped_by_id["wb_oversize"]["name"] == "超大百科全书"
        assert dropped_by_id["wb_oversize"]["chars"] == 80
        assert dropped_by_id["wb_oversize"]["source"] == "worldbook:wb_oversize"

        assert dropped_by_id["wb_low_trigger"]["reason"] == "budget"
        assert dropped_by_id["wb_low_trigger"]["name"] == "低优触发入口"
        assert dropped_by_id["wb_low_trigger"]["chars"] == 30
        assert dropped_by_id["wb_low_trigger"]["source"] == "worldbook:wb_low_trigger"

        # Verify default budget reads system_config.worldbook_max_chars when max_chars omitted
        db: Database = app.state.container.db
        client.portal.call(db.set_config, "worldbook_max_chars", 25)
        res_cfg = client.post(
            "/api/worldbook/test",
            json={"messages": ["进入入口"], "recursion_depth": 1},
        ).json()
        assert res_cfg["max_chars"] == 25
        assert {d["id"] for d in res_cfg["dropped_items"]} == {"wb_oversize", "wb_low_trigger"}

        # Exact boundary: max_chars == 9 fits wb_mid_const (9 chars) exactly; max_chars == 8 marks it oversize
        res_exact = client.post(
            "/api/worldbook/test",
            json={"messages": [], "max_chars": 9},
        ).json()
        assert [e["id"] for e in res_exact["matched_entries"]] == ["wb_mid_const"]
        assert res_exact["used_chars"] == 9
        res_over = client.post(
            "/api/worldbook/test",
            json={"messages": [], "max_chars": 8},
        ).json()
        assert res_over["matched_entries"] == []
        assert all(d["reason"] == "oversize" for d in res_over["dropped_items"])


# ---------------------------------------------------------------------------
# 4. Regex safety: corrupt DB regex, nested-quantifier ReDoS, and timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_regex_safety_bad_db_pattern_redos_and_timeout(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    try:
        engine = WorldbookEngine(db=db, settings=cfg, regex_timeout_s=0.05)
        now = utc_now_iso()

        # Bypass API validation by inserting an invalid regex + ReDoS regex directly into SQLite
        await db.execute_write(
            """
            INSERT INTO worldbook_entries (
              id, name, content, enabled, trigger_mode,
              keywords_json, secondary_keys_json, secondary_logic,
              scan_depth, insertion_slot, priority, updated_at
            ) VALUES (?, ?, ?, 1, 'regex', ?, '[]', 'and_any', 6, 'dynamic_tail', 10, ?)
            """,
            ("wb_bad_sql_regex", "损坏正则", "不应触发", '["[unclosed_group"]', now),
        )
        await db.execute_write(
            """
            INSERT INTO worldbook_entries (
              id, name, content, enabled, trigger_mode,
              keywords_json, secondary_keys_json, secondary_logic,
              scan_depth, insertion_slot, priority, updated_at
            ) VALUES (?, ?, ?, 1, 'regex', ?, '[]', 'and_any', 6, 'dynamic_tail', 15, ?)
            """,
            ("wb_redos_regex", "灾难回溯正则", "不应卡死", '["(a+)+$"]', now),
        )
        await engine.create_entry(
            {
                "id": "wb_good_regex",
                "name": "正常正则",
                "content": "正常正则依然顺利命中",
                "trigger_mode": "regex",
                "keywords": [r"星海\d+号"],
                "priority": 20,
            }
        )

        with caplog.at_level(logging.WARNING):
            t0 = time.monotonic()
            res = await engine.evaluate(["aaaaaaaaaaaaaaaaaaaaaaaaaaaa! 欢迎登船星海7号"])
            elapsed = time.monotonic() - t0

        assert elapsed < 1.0, f"ReDoS protection took too long: {elapsed:.3f}s"
        assert [e["id"] for e in res.matched_entries] == ["wb_good_regex"]
        assert res.matched_entries[0]["hit"] == "星海7号"
        assert any("wb_bad_sql_regex" in r.message for r in caplog.records)
        assert any("wb_redos_regex" in r.message for r in caplog.records)

        # Verify actual timeout handling when regex search exceeds regex_timeout_s
        original_search = WorldbookEngine._run_regex_search

        def _slow_search(compiled: Any, text: str) -> Any:
            time.sleep(0.2)
            return original_search(compiled, text)

        engine._run_regex_search = _slow_search  # type: ignore[method-assign]
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            res_timeout = await engine.evaluate(["星海7号"])
        assert res_timeout.matched_entries == []
        assert any("timed out" in r.message for r in caplog.records)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. M3-05: Export -> Clear -> Re-import exact field-level set equality
#    + Simplified Tavern Lorebook compatibility + transactional rollback
# ---------------------------------------------------------------------------


def test_m3_05_export_clear_reimport_exact_set_equality(tmp_path: Path) -> None:
    app = _build_worldbook_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)
        _seed_characters(client)

        seed_entries = [
            {
                "id": "wb_rt_1",
                "name": "小镇常驻守则",
                "content": "  保留前导与尾随空白\n第二行正文  ",
                "enabled": True,
                "trigger_mode": "constant",
                "keywords": [],
                "secondary_keys": [],
                "secondary_logic": "and_any",
                "scan_depth": 6,
                "insertion_slot": "static_prefix",
                "priority": 5,
                "scope_character_id": None,
                "scope_place_id": None,
                "scope_room_id": None,
            },
            {
                "id": "wb_rt_2",
                "name": "咖啡馆关键词排除",
                "content": "吧台后的挂耳礼盒只在周末出售。",
                "enabled": True,
                "trigger_mode": "keyword",
                "keywords": ["礼盒", "挂耳"],
                "secondary_keys": ["售罄", "不买"],
                "secondary_logic": "not_any",
                "scan_depth": 4,
                "insertion_slot": "dynamic_tail",
                "priority": 30,
                "scope_character_id": "char_a",
                "scope_place_id": "cafe",
                "scope_room_id": "cafe_bar",
            },
            {
                "id": "wb_rt_3",
                "name": "正则房间限定",
                "content": "书架最底层夹着一张旧车票。",
                "enabled": False,
                "trigger_mode": "regex",
                "keywords": [r"车票\d+", r"/旧书.*书签/i"],
                "secondary_keys": ["书店", "翻找"],
                "secondary_logic": "and_all",
                "scan_depth": 10,
                "insertion_slot": "dynamic_tail",
                "priority": 80,
                "scope_character_id": "char_b",
                "scope_place_id": "bookstore",
                "scope_room_id": "bookstore_reading",
            },
        ]

        for entry in seed_entries:
            assert client.post("/api/worldbook", json=entry).status_code == 201

        # 1. Export JSON
        export_resp = client.get("/api/worldbook/export")
        assert export_resp.status_code == 200
        exported = export_resp.json()
        assert exported["format"] == "private_rp_town_worldbook"
        assert exported["version"] == 1
        assert len(exported["entries"]) == len(seed_entries)

        before_set = {_canonical_entry_tuple(e) for e in client.get("/api/worldbook").json()["entries"]}

        # 2. Clear all entries and verify empty
        for entry in seed_entries:
            assert client.delete(f"/api/worldbook/{entry['id']}").status_code == 200
        assert client.get("/api/worldbook").json()["entries"] == []

        # 3. Re-import exported JSON
        imp_resp = client.post(
            "/api/worldbook/import",
            json={"payload": exported, "replace": True},
        )
        assert imp_resp.status_code == 200
        imp_data = imp_resp.json()
        assert imp_data["imported"] == len(seed_entries)
        assert imp_data["created"] == len(seed_entries)
        assert imp_data["source_format"] == "standard"

        after_entries = client.get("/api/worldbook").json()["entries"]
        after_set = {_canonical_entry_tuple(e) for e in after_entries}
        diff_missing = before_set - after_set
        diff_extra = after_set - before_set
        assert before_set == after_set, f"Roundtrip mismatch! missing={diff_missing} extra={diff_extra}"


def test_m3_05_tavern_lorebook_import_compat_and_atomicity(tmp_path: Path) -> None:
    app = _build_worldbook_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        # Pre-existing entry to verify replace=False preserves it, and failed replace=True rolls back
        assert client.post(
            "/api/worldbook",
            json={"id": "wb_existing", "name": "已有词条", "content": "原有内容"},
        ).status_code == 201

        # Atomic rollback check: invalid regex inside replace=True batch MUST NOT wipe wb_existing!
        bad_import = client.post(
            "/api/worldbook/import",
            json={
                "replace": True,
                "entries": [
                    {"id": "wb_ok", "name": "好词条", "content": "有效"},
                    {
                        "id": "wb_bad",
                        "name": "坏词条",
                        "content": "无效正则",
                        "trigger_mode": "regex",
                        "keywords": ["[broken"],
                    },
                ],
            },
        )
        assert bad_import.status_code == 400
        remaining_ids = {e["id"] for e in client.get("/api/worldbook").json()["entries"]}
        assert remaining_ids == {"wb_existing"}

        # Simplified SillyTavern Lorebook dict format import (replace=False merges alongside wb_existing)
        tavern_payload = {
            "entries": {
                "0": {
                    "uid": 0,
                    "comment": "酒馆常驻世界观",
                    "key": [],
                    "content": "  酒馆导入常驻正文保留空白  ",
                    "constant": True,
                    "order": 12,
                    "disable": False,
                },
                "1": {
                    "uid": 1,
                    "comment": "酒馆关键词与排除",
                    "key": ["樱花", "花见"],
                    "keysecondary": ["讨厌"],
                    "selective": True,
                    "selectiveLogic": 2,  # NOT_ANY
                    "content": "每年四月公园湖边樱花盛开。",
                    "constant": False,
                    "order": 35,
                    "scanDepth": 5,
                    "disable": False,
                },
                "2": {
                    "uid": 2,
                    "comment": "酒馆正则条目",
                    "key": [r"/星光\d+号/i"],
                    "content": "星光列车的班次只在深夜发车。",
                    "use_regex": True,
                    "order": 40,
                    "disable": False,
                },
                "3": {
                    "uid": 3,
                    "comment": "已禁用空白占位",
                    "key": ["unused"],
                    "content": "",
                    "disable": True,
                },
            }
        }

        imp = client.post("/api/worldbook/import", json=tavern_payload)
        assert imp.status_code == 200
        imp_json = imp.json()
        assert imp_json["source_format"] == "tavern"
        assert imp_json["imported"] == 3
        assert imp_json["replaced"] is False
        assert len(imp_json["warnings"]) == 1  # disabled empty entry logged transparently

        by_id = {e["id"]: e for e in client.get("/api/worldbook").json()["entries"]}
        assert set(by_id.keys()) == {"wb_existing", "tavern_0", "tavern_1", "tavern_2"}

        assert by_id["tavern_0"]["trigger_mode"] == "constant"
        assert by_id["tavern_0"]["insertion_slot"] == "static_prefix"
        assert by_id["tavern_0"]["priority"] == 12
        assert by_id["tavern_0"]["content"] == "  酒馆导入常驻正文保留空白  "

        assert by_id["tavern_1"]["trigger_mode"] == "keyword"
        assert by_id["tavern_1"]["keywords"] == ["樱花", "花见"]
        assert by_id["tavern_1"]["secondary_keys"] == ["讨厌"]
        assert by_id["tavern_1"]["secondary_logic"] == "not_any"
        assert by_id["tavern_1"]["scan_depth"] == 5

        assert by_id["tavern_2"]["trigger_mode"] == "regex"

        # Imported Tavern entries immediately evaluate accurately via /api/worldbook/test
        eval_hit = client.post(
            "/api/worldbook/test",
            json={"messages": ["去看樱花，顺便搭星光9号"]},
        ).json()
        assert {e["id"] for e in eval_hit["matched_entries"]} == {
            "tavern_0",
            "tavern_1",
            "tavern_2",
        }

        eval_excl = client.post(
            "/api/worldbook/test",
            json={"messages": ["我讨厌樱花"]},
        ).json()
        assert {e["id"] for e in eval_excl["matched_entries"]} == {"tavern_0"}

        # Upsert merge (replace=False) updates existing entry & adds new one while keeping others
        merge_resp = client.post(
            "/api/worldbook/import",
            json={
                "replace": False,
                "entries": [
                    {
                        "id": "wb_existing",
                        "name": "已有词条-已更新",
                        "content": "更新后的内容",
                        "trigger_mode": "keyword",
                        "keywords": ["合并"],
                    },
                    {
                        "id": "wb_added",
                        "name": "新增合并词条",
                        "content": "新词条正文",
                        "trigger_mode": "constant",
                    },
                ],
            },
        )
        assert merge_resp.status_code == 200
        m_data = merge_resp.json()
        assert m_data["created"] == 1
        assert m_data["updated"] == 1
        merged_by_id = {e["id"] for e in client.get("/api/worldbook").json()["entries"]}
        assert merged_by_id == {"wb_existing", "wb_added", "tavern_0", "tavern_1", "tavern_2"}

        # replace=True cleanly wipes obsolete entries
        wipe_resp = client.post(
            "/api/worldbook/import?replace=true",
            json={"entries": [{"id": "wb_only", "name": "唯一保留", "content": "全新开始"}]},
        )
        assert wipe_resp.status_code == 200
        assert [e["id"] for e in client.get("/api/worldbook").json()["entries"]] == ["wb_only"]

        # Malformed import payloads return 400
        for bad_imp in [
            {"no_entries_key": []},
            {"entries": "not_a_list_or_dict"},
            {"entries": [], "replace": "yes"},
            {
                "entries": [
                    {"id": "dup_id", "name": "A", "content": "a"},
                    {"id": "dup_id", "name": "B", "content": "b"},
                ]
            },
            {
                "entries": [
                    {"id": "bad_scope", "name": "坏作用域", "content": "c", "scope_place_id": "no_such_place"}
                ]
            },
        ]:
            assert client.post("/api/worldbook/import", json=bad_imp).status_code == 400
