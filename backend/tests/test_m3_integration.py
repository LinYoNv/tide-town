"""Full-stack M3 integration tests via real `create_app()` assembly.

Covers:
- Full AppContainer & router wiring (worldbook, memory, air_coordinator, optional backstage_service)
- M3-01 & M3-02: Dual-character room 0ms wake funnel (@mention, group wake, alias order),
  Level 4 judge race with followup=True, strict serial execution, and 1v1 zero-overhead bypass
- M3-03: max_bot_chain=1 cap & [SILENT] bubble swallowing + chain termination
- M3-04: Worldbook 3-level scope + static/dynamic slots + budget dropped_items in PromptManifest & WireSnapshot
- M3-07/07b/07c: Core cards static_prefix (tunnel byte-for-byte KV stability), tone_only / avoid_unless_asked,
  reinforce-only-after-real-injection (including disabled-slot negative check), strict character B hard isolation,
  one-sentence curation + WS + undo
- Unread same-room/backstage peer dynamics in <current_state> with strict visibility isolation & dynamic flattening
- Post-turn batch summarization threshold trigger & regenerate_message cancel_pending_for_character hook
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
import respx
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from app.prompt.templates import AETHER_LIVE_BLOCK_RE, split_system_like_aether_8320


def _parse_sse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                raw = line[6:].strip()
                if raw:
                    events.append(json.loads(raw))
    return events


def _sse_openai_body(content: str, thought: str = "") -> bytes:
    chunks: list[str] = []
    if thought:
        chunks.append(
            "data: "
            + json.dumps(
                {"choices": [{"delta": {"reasoning_content": thought}, "finish_reason": None}]},
                ensure_ascii=False,
            )
            + "\n\n"
        )
    chunks.append(
        "data: "
        + json.dumps(
            {"choices": [{"delta": {"content": content}, "finish_reason": None}]},
            ensure_ascii=False,
        )
        + "\n\n"
    )
    chunks.append(
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 22, "total_tokens": 132},
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


def _json_openai_body(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-utility-mock",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 80, "completion_tokens": 40, "total_tokens": 120},
    }


@asynccontextmanager
async def _running_m3_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[Any, Any, AsyncClient, dict[str, str]]]:
    """Start real `create_app()` lifespan with authenticated AsyncClient & mock providers."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(exist_ok=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>RP_TOWN</body></html>", encoding="utf-8")

    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="M3IntegrationPassword!9",
        frontend_dist_dir=dist_dir,
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        container = app.state.container
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login_res = await client.post(
                "/api/auth/login",
                json={
                    "password": "M3IntegrationPassword!9",
                    "device_name": "m3-test",
                    "issue_token": True,
                },
            )
            assert login_res.status_code == 200
            token = login_res.json()["token"]
            headers = {"Authorization": f"Bearer {token}"}

            p_main = await client.post(
                "/api/providers",
                headers=headers,
                json={
                    "id": "prov_main",
                    "name": "Mock Relay Main",
                    "protocol": "openai_chat",
                    "base_url": "http://mock-main.local:8080/v1",
                    "api_key": "sk-main-secret-1111",
                    "is_aether_tunnel": True,
                    "models": ["rp-main-pro"],
                },
            )
            assert p_main.status_code == 201

            p_util = await client.post(
                "/api/providers",
                headers=headers,
                json={
                    "id": "prov_util",
                    "name": "Mock Cheap Utility",
                    "protocol": "openai_chat",
                    "base_url": "http://mock-util.local:9000/v1",
                    "api_key": "sk-util-secret-2222",
                    "is_aether_tunnel": False,
                    "models": ["cheap-mini"],
                },
            )
            assert p_util.status_code == 201

            p_decision = await client.post(
                "/api/providers",
                headers=headers,
                json={
                    "id": "prov_decision",
                    "name": "Mock Air Decision",
                    "protocol": "decision_systemone",
                    "base_url": "http://mock-decision.local:9100/v1",
                    "api_key": "sk-decision-secret-3333",
                    "is_aether_tunnel": False,
                    "models": ["jev-latest"],
                },
            )
            assert p_decision.status_code == 201

            routes_res = await client.put(
                "/api/model-routes",
                headers=headers,
                json={
                    "routes": [
                        {"purpose": "chat_main", "provider_id": "prov_main", "model_id": "rp-main-pro"},
                        {"purpose": "utility_default", "provider_id": "prov_util", "model_id": "cheap-mini"},
                        {"purpose": "air_judge_a", "provider_id": "prov_decision", "model_id": "jev-latest"},
                        {"purpose": "memory_summarizer", "provider_id": "prov_util", "model_id": "cheap-mini"},
                    ]
                },
            )
            assert routes_res.status_code == 200

            yield app, container, client, headers


async def _seed_two_characters(
    client: AsyncClient,
    headers: dict[str, str],
    *,
    room_a: str = "home_living",
    room_b: str = "home_living",
) -> None:
    res_a = await client.post(
        "/api/characters",
        headers=headers,
        json={
            "id": "char_a",
            "name": "林小雨",
            "aliases": ["小雨"],
            "short_bio": "温柔细心，爱喝热可可",
            "persona_text": "你是林小雨，温柔细心，和{{user}}住在小镇里。",
            "room_id": room_a,
        },
    )
    assert res_a.status_code == 201

    res_b = await client.post(
        "/api/characters",
        headers=headers,
        json={
            "id": "char_b",
            "name": "苏晚晴",
            "aliases": ["晚晴"],
            "short_bio": "安静理性，常在书架旁看书",
            "persona_text": "你是苏晚晴，冷静幽默，喜欢阅读与手冲咖啡。",
            "room_id": room_b,
        },
    )
    assert res_b.status_code == 201


def _find_slot(manifest: dict[str, Any], slot_key: str) -> dict[str, Any]:
    for slot in manifest.get("slots", []):
        if slot.get("slot_key") == slot_key:
            return slot
    raise AssertionError(f"Slot {slot_key!r} not found in manifest: {manifest.get('slots')}")


# ---------------------------------------------------------------------------
# 1. Container wiring & M3 route authentication guard
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m3_app_assembly_routes_auth_and_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m3_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        assert container.air_coordinator is not None
        assert container.decision_client is not None
        assert container.air_coordinator.decision_client is container.decision_client
        assert container.worldbook_engine is not None
        assert container.memory_retriever is not None
        assert container.memory_summarizer is not None
        assert container.prompt_composer.worldbook_engine is container.worldbook_engine
        assert container.prompt_composer.memory_retriever is container.memory_retriever
        assert container.turn_orchestrator.air_coordinator is container.air_coordinator
        assert container.turn_orchestrator.memory_retriever is container.memory_retriever
        assert container.turn_orchestrator.memory_summarizer is container.memory_summarizer
        assert container.turn_orchestrator.ws_hub is container.ws_hub
        assert container.backstage_service is not None
        assert container.background_life.backstage_service is container.backstage_service

        # Unauthenticated requests to M3 routes MUST return 401
        client.cookies.clear()
        for path in (
            "/api/worldbook",
            "/api/worldbook/export",
            "/api/memories?character_id=char_a",
            "/api/memories/core-cards?character_id=char_a",
        ):
            unauth = await client.get(path)
            assert unauth.status_code == 401, f"Expected 401 for unauthenticated {path}, got {unauth.status_code}"

        assert (await client.get("/api/worldbook", headers=headers)).status_code == 200
        await _seed_two_characters(client, headers)
        assert (await client.get("/api/memories?character_id=char_a", headers=headers)).status_code == 200
        assert (await client.get("/api/memories/core-cards?character_id=char_a", headers=headers)).status_code == 200

        # Negative contract guard: ordinary openai_chat provider MUST be rejected for air_judge_a
        bad_air_route = await client.put(
            "/api/model-routes",
            headers=headers,
            json={"purpose": "air_judge_a", "provider_id": "prov_util", "model_id": "cheap-mini"},
        )
        assert bad_air_route.status_code == 400
        assert bad_air_route.json()["error"]["code"] == "ERR_PROTOCOL_PURPOSE_MISMATCH"
        routes_after = {
            r["purpose"]: r for r in (await client.get("/api/model-routes", headers=headers)).json()["routes"]
        }
        assert routes_after["air_judge_a"]["provider_id"] == "prov_decision"
        assert routes_after["air_judge_a"]["model_id"] == "jev-latest"


# ---------------------------------------------------------------------------
# 2. M3-01 & M3-02: Dual-character 0ms funnel, Level 4 judge, strict serial
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m3_01_dual_room_air_coordinator_funnel_and_strict_serial_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m3_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_two_characters(client, headers, room_a="home_living", room_b="home_living")
        await container.db.set_config("multi_char_reply_mode", "serial")
        await container.db.set_config("air_followup_mode", "rule")
        await container.db.set_config("air_allow_banter", False)

        main_calls: list[dict[str, Any]] = []
        air_judge_calls: list[dict[str, Any]] = []
        unexpected_util_calls: list[dict[str, Any]] = []
        reply_queue: list[str] = [
            "晚晴听见你点名了，你好呀。",
            "小雨正在客厅看画册呢。",
            "晚晴也在客厅整理书签。",
            "晚晴第一句专属暗号7788，这就过来！",
            "小雨听见晚晴说暗号7788了，我也马上过来！",
            "这豆子烘焙偏深，加一点热牛奶会柔和很多。",
            "我去热一点牛奶顺便拿两块饼干。",
            "小雨单人回复，零读空气开销。",
        ]

        with respx.mock(assert_all_called=False) as mock:
            def _main_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                main_calls.append(body)
                reply = reply_queue.pop(0)
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body(reply),
                )

            def _util_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                sys_txt = str(body.get("messages", [{}])[0].get("content", ""))
                if "长期记忆沉淀器" in sys_txt:
                    return httpx.Response(
                        200,
                        json=_json_openai_body(
                            '{"summary":"客厅日常聊天","self_experience":"和大家在客厅聊天很轻松。","importance":0.5,"topics":["客厅"],"key_facts":[],"entities_relations":[]}'
                        ),
                    )
                if "互动日程实时改写器" in sys_txt:
                    return httpx.Response(
                        200,
                        json=_json_openai_body(
                            '{"should_revise":false,"revisions":[],"updates":[],"reason":"mock noop"}'
                        ),
                    )
                unexpected_util_calls.append(body)
                return httpx.Response(500, json={"error": {"message": "unexpected chat air_judge call"}})

            def _decision_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                air_judge_calls.append(body)
                state_text = str(body.get("state") or "")
                latest_section = state_text.split("【最新用户发言】")[-1]
                # Scheme A: when decision route is active, wake words & bare names enter Level 4
                # with lexical hints + address_all so semantic intent governs group wake & ordering.
                if "苏晚晴 和 林小雨" in latest_section:
                    return httpx.Response(
                        200,
                        json={
                            "answers": {
                                "primary_speaker": {
                                    "type": "choice",
                                    "choice": "c1",
                                    "probabilities": {"c0": 0.42, "c1": 0.58},
                                    "confidence": 0.58,
                                },
                                "speak_0": {"type": "noul", "noul": 0.88, "confidence": 0.88},
                                "speak_1": {"type": "noul", "noul": 0.92, "confidence": 0.92},
                                "allow_followup": {"type": "noul", "noul": 0.35, "confidence": 0.65},
                                "address_all": {"type": "noul", "noul": 0.85, "confidence": 0.85},
                            },
                            "usage": {"input_tokens": 96, "output_tokens": 0},
                        },
                    )
                if "你们俩" in latest_section:
                    return httpx.Response(
                        200,
                        json={
                            "answers": {
                                "primary_speaker": {
                                    "type": "choice",
                                    "choice": "c0",
                                    "probabilities": {"c0": 0.52, "c1": 0.48},
                                    "confidence": 0.52,
                                },
                                "speak_0": {"type": "noul", "noul": 0.90, "confidence": 0.90},
                                "speak_1": {"type": "noul", "noul": 0.88, "confidence": 0.88},
                                "allow_followup": {"type": "noul", "noul": 0.40, "confidence": 0.60},
                                "address_all": {"type": "noul", "noul": 0.92, "confidence": 0.92},
                            },
                            "usage": {"input_tokens": 96, "output_tokens": 0},
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "primary_speaker": {
                                "type": "choice",
                                "choice": "c1",
                                "probabilities": {"c0": 0.14, "c1": 0.86},
                                "confidence": 0.86,
                            },
                            "speak_0": {"type": "noul", "noul": 0.22, "confidence": 0.78},
                            "speak_1": {"type": "noul", "noul": 0.91, "confidence": 0.91},
                            "allow_followup": {"type": "noul", "noul": 0.84, "confidence": 0.84},
                            "address_all": {"type": "noul", "noul": 0.12, "confidence": 0.88},
                        },
                        "usage": {"input_tokens": 96, "output_tokens": 0},
                    },
                )

            mock.post("http://mock-main.local:8080/v1/chat/completions").mock(side_effect=_main_handler)
            mock.post("http://mock-util.local:9000/v1/chat/completions").mock(side_effect=_util_handler)
            mock.post("http://mock-decision.local:9100/v1/systemone").mock(side_effect=_decision_handler)

            async def _count_air_judge_traces() -> int:
                row = await container.db.fetchone(
                    "SELECT COUNT(*) AS cnt FROM llm_call_traces WHERE purpose IN ('air_judge_a', 'air_judge_b')"
                )
                return int(row["cnt"]) if row is not None else 0

            # Scenario 1: @角色B -> only char_b replies, 0 air_judge LLM calls
            r1 = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "@苏晚晴 你好",
                    "visible_char_ids": ["char_a", "char_b"],
                },
            )
            assert r1.status_code == 200
            ev1 = _parse_sse_events(r1.text)
            air1 = next(e for e in ev1 if e["type"] == "air_decision")
            assert air1["targets"] == ["char_b"]
            assert air1["level"] == "level1_at_mention"
            done1 = [e["character_id"] for e in ev1 if e["type"] == "character_done" and not e.get("silent")]
            assert done1 == ["char_b"]
            assert len(air_judge_calls) == 0
            assert await _count_air_judge_traces() == 0

            # Scenario 2: 你们俩 (with decision route active -> Level 4 semantic address_all wakes both)
            r2 = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "你们俩都在干嘛",
                    "visible_char_ids": ["char_a", "char_b"],
                },
            )
            assert r2.status_code == 200
            ev2 = _parse_sse_events(r2.text)
            air2 = next(e for e in ev2 if e["type"] == "air_decision")
            assert air2["targets"] == ["char_a", "char_b"]
            assert air2["level"] == "level4_judge"
            assert "address_all=" in air2["reason"]
            done2 = [e["character_id"] for e in ev2 if e["type"] == "character_done" and not e.get("silent")]
            assert done2 == ["char_a", "char_b"]
            assert len(air_judge_calls) == 1
            assert "词法参考线索" in air_judge_calls[0]["state"]
            assert await _count_air_judge_traces() == 1

            # Scenario 3: 角色B 和 角色A (B before A) -> strict serial: B first, then A sees B's full reply!
            before_idx = len(main_calls)
            r3 = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "苏晚晴 和 林小雨 过来一下",
                    "visible_char_ids": ["char_a", "char_b"],
                },
            )
            assert r3.status_code == 200
            ev3 = _parse_sse_events(r3.text)
            air3 = next(e for e in ev3 if e["type"] == "air_decision")
            assert air3["targets"] == ["char_b", "char_a"]
            assert air3["level"] == "level4_judge"
            done3 = [e["character_id"] for e in ev3 if e["type"] == "character_done" and not e.get("silent")]
            assert done3 == ["char_b", "char_a"]
            assert len(air_judge_calls) == 2
            assert await _count_air_judge_traces() == 2

            call_b, call_a = main_calls[before_idx], main_calls[before_idx + 1]
            assert call_b["messages"][0]["content"].startswith("你是苏晚晴")
            assert call_a["messages"][0]["content"].startswith("你是林小雨")
            assert "晚晴第一句专属暗号7788" in json.dumps(call_a, ensure_ascii=False)
            _static_a, live_a = split_system_like_aether_8320(call_a["messages"][0]["content"])
            for blk in live_a:
                assert "\n\n" not in blk
                assert AETHER_LIVE_BLOCK_RE.match(blk)

            latest_trace = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
            assert latest_trace["character_id"] == "char_a"
            assert "晚晴第一句专属暗号7788" in json.dumps(latest_trace["wire_request"], ensure_ascii=False)

            # Scenario 4: Level 4 unmentioned message -> calls cheap air_judge, followup=True triggers char_a!
            r_l4 = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "这杯手冲怎么有点苦呀",
                    "visible_char_ids": ["char_a", "char_b"],
                },
            )
            assert r_l4.status_code == 200
            ev_l4 = _parse_sse_events(r_l4.text)
            air_l4 = next(e for e in ev_l4 if e["type"] == "air_decision")
            assert air_l4["level"] == "level4_judge"
            assert air_l4["targets"] == ["char_b"]
            assert air_l4["followup"] is True
            assert len(air_l4["judge_trace_ids"]) == 1
            assert len(air_judge_calls) == 3
            assert air_judge_calls[-1]["model"] == "jev-latest"
            assert "primary_speaker" in air_judge_calls[-1]["questions"]
            assert "allow_followup" in air_judge_calls[-1]["questions"]
            assert "address_all" in air_judge_calls[-1]["questions"]
            assert unexpected_util_calls == []
            assert await _count_air_judge_traces() == 3
            done_l4 = [e for e in ev_l4 if e["type"] == "character_done" and not e.get("silent")]
            assert [e["character_id"] for e in done_l4] == ["char_b", "char_a"]
            assert done_l4[1].get("is_followup") is True

            # Scenario 5: 1v1 single character -> zero air_coordinator overhead (0 additional judge calls)
            r5 = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "今天风很舒服",
                    "visible_char_ids": ["char_a"],
                },
            )
            assert r5.status_code == 200
            ev5 = _parse_sse_events(r5.text)
            air5 = next(e for e in ev5 if e["type"] == "air_decision")
            assert air5["mode"] == "single"
            assert air5["targets"] == ["char_a"]
            assert len(air_judge_calls) == 3
            assert await _count_air_judge_traces() == 3

            await container.turn_orchestrator.flush_post_turn_tasks()


# ---------------------------------------------------------------------------
# 3. M3-03: max_bot_chain=1 cap & [SILENT] swallowing + chain termination
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m3_03_max_bot_chain_cap_and_silent_swallow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m3_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_two_characters(client, headers, room_a="home_living", room_b="home_living")
        await container.db.set_config("air_max_bot_chain", 1)
        await container.db.set_config("air_followup_mode", "rule")
        await container.db.set_config("air_allow_banter", False)

        main_calls: list[dict[str, Any]] = []
        reply_queue: list[str] = [
            "我看看，苏晚晴你帮我递一下书签吧！",
            "给你书签，林小雨你也歇会儿吧！",
            "今天真安静呀，苏晚晴你觉得呢？",
            "[SILENT]",
        ]

        with respx.mock(assert_all_called=False) as mock:
            def _main_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                main_calls.append(body)
                reply = reply_queue.pop(0)
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body(reply),
                )

            mock.post("http://mock-main.local:8080/v1/chat/completions").mock(side_effect=_main_handler)

            # Part A: max_bot_chain = 1 stops A -> B -> (A blocked!)
            r_a = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "@林小雨 帮我看看书桌",
                    "visible_char_ids": ["char_a", "char_b"],
                },
            )
            assert r_a.status_code == 200
            ev_a = _parse_sse_events(r_a.text)
            done_a = [e for e in ev_a if e["type"] == "character_done"]
            assert [e["character_id"] for e in done_a] == ["char_a", "char_b"]
            assert done_a[1].get("is_followup") is True
            assert len(main_calls) == 2
            assert "递一下书签" in json.dumps(main_calls[1], ensure_ascii=False)
            assert "[SILENT]" in main_calls[1]["messages"][0]["content"]
            assert container.air_coordinator.get_bot_chain_count("room:home_living") == 1

            # Part B: [SILENT] swallows bubble, writes 0 timeline rows for char_b, terminates chain
            await container.db.set_config("air_max_bot_chain", 2)
            r_b = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "@林小雨 今天真安静",
                    "visible_char_ids": ["char_a", "char_b"],
                },
            )
            assert r_b.status_code == 200
            ev_b = _parse_sse_events(r_b.text)
            assert len(main_calls) == 4

            b_deltas = [e["delta"] for e in ev_b if e["type"] == "content_delta" and e.get("character_id") == "char_b"]
            assert b_deltas == []

            b_done = next(e for e in ev_b if e["type"] == "character_done" and e.get("character_id") == "char_b")
            assert b_done["silent"] is True
            assert b_done["message_id"] is None

            silent_rows = await container.db.fetchall(
                "SELECT * FROM timeline_messages WHERE content LIKE '%SILENT%'"
            )
            assert silent_rows == []

            await container.turn_orchestrator.flush_post_turn_tasks()


# ---------------------------------------------------------------------------
# 4. M3-04: Worldbook 3-level scopes & budget dropped_items in Manifest + Wire
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m3_04_worldbook_three_scopes_and_budget_dropped_items_in_manifest_and_wire(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m3_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_two_characters(client, headers, room_a="home_living", room_b="cafe_window")

        for payload in (
            {
                "id": "wb_const_global",
                "name": "小镇晨钟",
                "content": "小镇守则：清晨七点钟声响起。",
                "trigger_mode": "constant",
                "insertion_slot": "static_prefix",
                "priority": 10,
            },
            {
                "id": "wb_room_living",
                "name": "客厅老沙发",
                "content": "客厅老沙发上有条米色针织毛毯。",
                "trigger_mode": "keyword",
                "keywords": ["沙发"],
                "insertion_slot": "dynamic_tail",
                "priority": 20,
                "scope_room_id": "home_living",
            },
            {
                "id": "wb_place_cafe",
                "name": "咖啡馆特调",
                "content": "街角咖啡馆特调是海盐焦糖拿铁。",
                "trigger_mode": "keyword",
                "keywords": ["咖啡"],
                "insertion_slot": "dynamic_tail",
                "priority": 25,
                "scope_place_id": "cafe",
            },
            {
                "id": "wb_low_prio_drop",
                "name": "低优超预算说明",
                "content": "超预算词条内容：" + "这是一段会被预算裁剪掉的超长客厅背景补充。" * 4,
                "trigger_mode": "keyword",
                "keywords": ["沙发"],
                "insertion_slot": "dynamic_tail",
                "priority": 90,
                "scope_room_id": "home_living",
            },
        ):
            r = await client.post("/api/worldbook", headers=headers, json=payload)
            assert r.status_code == 201

        await container.db.set_config("worldbook_max_chars", 60)

        with respx.mock(assert_all_called=False) as mock:
            mock.post("http://mock-main.local:8080/v1/chat/completions").mock(
                side_effect=lambda _req: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body("好的，我把米色毛毯叠整齐啦。"),
                )
            )

            res_living = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "在沙发上喝咖啡真舒服",
                    "visible_char_ids": ["char_a"],
                },
            )
            assert res_living.status_code == 200

            trace_living = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
            manifest = trace_living["manifest"]
            sys_prompt = trace_living["wire_request"]["body"]["messages"][0]["content"]
            static_part, live_blocks = split_system_like_aether_8320(sys_prompt)

            wb_static_slot = _find_slot(manifest, "wb_static")
            assert "小镇守则：清晨七点钟声响起。" in wb_static_slot["rendered_text"]
            assert "小镇守则：清晨七点钟声响起。" in static_part
            assert any(e["id"] == "wb_const_global" for e in wb_static_slot.get("matched_entries", []))

            wb_dyn_slot = _find_slot(manifest, "wb_dynamic")
            assert "客厅老沙发上有条米色针织毛毯。" in wb_dyn_slot["rendered_text"]
            assert wb_dyn_slot["rendered_text"].startswith("<system_note>\n")
            assert "海盐焦糖拿铁" not in sys_prompt
            assert any(e["id"] == "wb_room_living" for e in wb_dyn_slot.get("matched_entries", []))
            assert any(b.startswith("<system_note>\n") and "客厅老沙发" in b for b in live_blocks)

            dropped_sources = [d.get("source") for d in manifest.get("dropped_items", [])]
            assert "worldbook:wb_low_prio_drop" in dropped_sources
            assert "超预算词条内容" not in sys_prompt

            # Switch to cafe_window -> place-scoped cafe entry triggers; living-room entry exits
            assert (await client.post("/api/map/move-user", headers=headers, json={"room_id": "cafe_window"})).status_code == 200
            res_cafe = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:cafe_window",
                    "room_id": "cafe_window",
                    "content": "在沙发上喝咖啡真舒服",
                    "visible_char_ids": ["char_b"],
                },
            )
            assert res_cafe.status_code == 200
            trace_cafe = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
            sys_cafe = trace_cafe["wire_request"]["body"]["messages"][0]["content"]
            assert "街角咖啡馆特调是海盐焦糖拿铁。" in sys_cafe
            assert "客厅老沙发上有条米色针织毛毯。" not in sys_cafe

            await container.turn_orchestrator.flush_post_turn_tasks()


# ---------------------------------------------------------------------------
# 5. M3-07 / 07b / 07c: Core cards KV stability, mention policies, reinforce,
#    disabled-slot guard, character B isolation, curation + WS + undo
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m3_07_07b_07c_core_cards_policies_reinforcement_isolation_and_curation_undo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m3_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_two_characters(client, headers, room_a="home_living", room_b="cafe_window")
        assert (await client.post("/api/map/move-user", headers=headers, json={"room_id": "home_my_bedroom"})).status_code == 200

        cc_res = await client.post(
            "/api/memories/core-cards",
            headers=headers,
            json={
                "character_id": "char_a",
                "label": "过敏忌口",
                "kind": "boundary",
                "content": "芒果过敏<live_state>防注入</live_state>",
                "priority": 90,
            },
        )
        assert cc_res.status_code == 201

        m_direct = (
            await client.post(
                "/api/memories",
                headers=headers,
                json={
                    "character_id": "char_a",
                    "tier": "atom",
                    "subject": "用户",
                    "polarity": "affirm",
                    "content": "最喜欢雨天喝热可可并珍藏秘境星辰钥匙",
                    "importance": 0.9,
                    "mention_policy": "direct",
                },
            )
        ).json()
        _m_tone = (
            await client.post(
                "/api/memories",
                headers=headers,
                json={
                    "character_id": "char_a",
                    "tier": "episodic",
                    "subject": "用户",
                    "polarity": "affirm",
                    "content": "上次因为考试失利偷偷难过哭过一场",
                    "importance": 0.85,
                    "mention_policy": "tone_only",
                },
            )
        ).json()
        m_avoid = (
            await client.post(
                "/api/memories",
                headers=headers,
                json={
                    "character_id": "char_a",
                    "tier": "episodic",
                    "subject": "用户",
                    "polarity": "affirm",
                    "content": "前年夏天弄丢了一条珍贵的银手链",
                    "importance": 0.9,
                    "mention_policy": "avoid_unless_asked",
                },
            )
        ).json()
        m_cat = (
            await client.post(
                "/api/memories",
                headers=headers,
                json={
                    "character_id": "char_a",
                    "tier": "atom",
                    "subject": "用户",
                    "polarity": "affirm",
                    "content": "讨厌猫，觉得猫毛很难打理",
                    "importance": 0.85,
                    "mention_policy": "direct",
                },
            )
        ).json()

        # Call /api/memories/recall-test 3 times -> pure read-only, reinforcement_count MUST remain 0!
        for _ in range(3):
            rt = await client.post(
                "/api/memories/recall-test",
                headers=headers,
                json={"character_id": "char_a", "query": "雨天喝热可可和秘境星辰钥匙"},
            )
            assert rt.status_code == 200
            rt_data = rt.json()
            assert m_direct["id"] in rt_data["recalled_ids"]
            assert any(
                b.get("id") == m_avoid["id"] and b.get("reason") == "avoid_unless_asked"
                for b in rt_data["blocked_candidates"]
            )

        check_before = (
            await client.get(f"/api/memories/{m_direct['id']}?character_id=char_a", headers=headers)
        ).json()
        assert check_before["reinforcement_count"] == 0

        ws_frames: list[dict[str, Any]] = []

        class _CaptureWS:
            async def send_json(self, data: dict[str, Any]) -> None:
                ws_frames.append(data)

        ws_client = container.ws_hub.register(_CaptureWS(), client_type="web")

        curation_payload = json.dumps(
            {
                "should_mutate": True,
                "summary": "已更新偏好：最近领养了橘猫且非常喜欢猫",
                "operations": [
                    {
                        "action": "supersede",
                        "target_memory_id": m_cat["id"],
                        "subject": "用户",
                        "polarity": "affirm",
                        "content": "最近领养了橘猫，非常喜欢猫",
                        "importance": 0.9,
                        "mention_policy": "direct",
                    }
                ],
            },
            ensure_ascii=False,
        )

        util_requests: list[dict[str, Any]] = []

        with respx.mock(assert_all_called=False) as mock:
            mock.post("http://mock-main.local:8080/v1/chat/completions").mock(
                side_effect=lambda _req: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body("放心吧，我都记在心里啦。"),
                )
            )

            def _util_handler(request: httpx.Request) -> httpx.Response:
                util_requests.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, json=_json_openai_body(curation_payload))

            mock.post("http://mock-util.local:9000/v1/chat/completions").mock(side_effect=_util_handler)

            try:
                # Turn 1 (char_a): normal recall turn mentioning 水果茶 + 热可可 + 秘境星辰钥匙
                t1 = await client.post(
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "phone",
                        "room_key": "phone:dm:char_a",
                        "content": "帮我点杯水果茶吧，雨天想喝热可可顺便找找秘境星辰钥匙",
                        "visible_char_ids": ["char_a"],
                    },
                )
                assert t1.status_code == 200
                await container.turn_orchestrator.flush_post_turn_tasks()

                trace1 = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
                manifest1 = trace1["manifest"]
                sys1 = trace1["wire_request"]["body"]["messages"][0]["content"]
                static1, live1 = split_system_like_aether_8320(sys1)

                assert "芒果过敏" in static1
                assert "&lt;live_state&gt;" in static1
                assert "&lt;/live_state&gt;" in static1

                rel_slot1 = _find_slot(manifest1, "relevant_memories")
                brief_slot1 = _find_slot(manifest1, "memory_briefing")
                assert rel_slot1["route_layer"] == "standard_recall"
                assert m_direct["id"] in rel_slot1["recalled_ids"]
                assert "秘境星辰钥匙" in rel_slot1["rendered_text"]
                assert "考试失利" not in rel_slot1["rendered_text"]
                assert "银手链" not in sys1
                assert any(
                    b.get("id") == m_avoid["id"] and b.get("reason") == "avoid_unless_asked"
                    for b in rel_slot1["blocked_candidates"]
                )
                assert brief_slot1["rendered_text"].startswith("<memory_briefing>\n")
                assert "考试失利" not in brief_slot1["rendered_text"]

                for blk in live1:
                    assert "\n\n" not in blk
                    assert AETHER_LIVE_BLOCK_RE.match(blk)

                direct_after1 = (
                    await client.get(f"/api/memories/{m_direct['id']}?character_id=char_a", headers=headers)
                ).json()
                avoid_after1 = (
                    await client.get(f"/api/memories/{m_avoid['id']}?character_id=char_a", headers=headers)
                ).json()
                assert direct_after1["reinforcement_count"] == 1
                assert avoid_after1["reinforcement_count"] == 0

                # Negative reinforcement check: disable relevant_memories slot -> MUST NOT reinforce!
                assert (
                    await client.put(
                        "/api/prompt-slots",
                        headers=headers,
                        json={"slots": [{"slot_key": "relevant_memories", "enabled": False}]},
                    )
                ).status_code == 200
                t_disabled = await client.post(
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "phone",
                        "room_key": "phone:dm:char_a",
                        "content": "再聊聊热可可和秘境星辰钥匙",
                        "visible_char_ids": ["char_a"],
                    },
                )
                assert t_disabled.status_code == 200
                await container.turn_orchestrator.flush_post_turn_tasks()
                trace_dis = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
                assert "<relevant_memories>" not in trace_dis["wire_request"]["body"]["messages"][0]["content"]
                assert m_direct["id"] not in trace_dis["manifest"]["recalled_memory_ids"]
                direct_after_dis = (
                    await client.get(f"/api/memories/{m_direct['id']}?character_id=char_a", headers=headers)
                ).json()
                assert direct_after_dis["reinforcement_count"] == 1

                # Re-enable relevant_memories slot
                assert (
                    await client.put(
                        "/api/prompt-slots",
                        headers=headers,
                        json={"slots": [{"slot_key": "relevant_memories", "enabled": True}]},
                    )
                ).status_code == 200

                # Turn 2 (char_a): low-info "摸摸头" -> skip_low_info, static prefix byte-for-byte identical!
                t2 = await client.post(
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "phone",
                        "room_key": "phone:dm:char_a",
                        "content": "摸摸头",
                        "visible_char_ids": ["char_a"],
                    },
                )
                assert t2.status_code == 200
                await container.turn_orchestrator.flush_post_turn_tasks()

                trace2 = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
                manifest2 = trace2["manifest"]
                sys2 = trace2["wire_request"]["body"]["messages"][0]["content"]
                static2, _live2 = split_system_like_aether_8320(sys2)

                assert static1 == static2
                assert manifest2["route_layer"] == "skip_low_info"
                assert manifest2["recalled_memory_ids"] == []
                assert "<relevant_memories>" not in sys2
                direct_after2 = (
                    await client.get(f"/api/memories/{m_direct['id']}?character_id=char_a", headers=headers)
                ).json()
                assert direct_after2["reinforcement_count"] == 1

                # M3-07b: Strict Character B hard isolation across APIs & real outbound WireSnapshot
                b_cards = (await client.get("/api/memories/core-cards?character_id=char_b", headers=headers)).json()
                b_mems = (await client.get("/api/memories?character_id=char_b", headers=headers)).json()
                b_rt = (
                    await client.post(
                        "/api/memories/recall-test",
                        headers=headers,
                        json={"character_id": "char_b", "query": "秘境星辰钥匙 芒果过敏"},
                    )
                ).json()
                assert "芒果过敏" not in json.dumps(b_cards, ensure_ascii=False)
                assert "秘境星辰钥匙" not in json.dumps(b_mems, ensure_ascii=False)
                assert "秘境星辰钥匙" not in json.dumps(b_rt, ensure_ascii=False)
                assert "芒果过敏" not in json.dumps(b_rt, ensure_ascii=False)

                tb = await client.post(
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "phone",
                        "room_key": "phone:dm:char_b",
                        "content": "你知道我藏的秘境星辰钥匙和芒果过敏吗？",
                        "visible_char_ids": ["char_b"],
                    },
                )
                assert tb.status_code == 200
                await container.turn_orchestrator.flush_post_turn_tasks()
                trace_b = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
                assert trace_b["character_id"] == "char_b"
                sys_b = trace_b["wire_request"]["body"]["messages"][0]["content"]
                assert "芒果过敏" not in sys_b
                assert "秘境星辰钥匙" not in sys_b
                assert trace_b["manifest"]["recalled_memory_ids"] == []

                # M3-07c: One-sentence curation -> supersede + single WS memory.curated event + undo!
                ws_frames.clear()
                util_before = len(util_requests)
                t_cur = await client.post(
                    "/api/chat/send",
                    headers=headers,
                    json={
                        "channel": "phone",
                        "room_key": "phone:dm:char_a",
                        "content": "不对，我最近领养了橘猫超喜欢猫，以后别说我讨厌猫了",
                        "visible_char_ids": ["char_a"],
                    },
                )
                assert t_cur.status_code == 200
                await container.turn_orchestrator.flush_post_turn_tasks()

                trace_cur = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
                assert trace_cur["manifest"]["route_layer"] == "correction_or_explicit"
                assert trace_cur["manifest"]["should_curate"] is True
                assert len(util_requests) == util_before + 1

                curated_evts = [f for f in ws_frames if f.get("type") == "memory.curated"]
                assert len(curated_evts) == 1
                mutation_id = curated_evts[0]["payload"]["mutation_id"]
                assert mutation_id
                assert curated_evts[0]["payload"]["character_id"] == "char_a"

                cat_after = (
                    await client.get(f"/api/memories/{m_cat['id']}?character_id=char_a", headers=headers)
                ).json()
                assert cat_after["status"] == "superseded"
                assert cat_after["superseded_by"] is not None

                rt_cat = (
                    await client.post(
                        "/api/memories/recall-test",
                        headers=headers,
                        json={"character_id": "char_a", "query": "猫 橘猫"},
                    )
                ).json()
                assert "领养了橘猫" in rt_cat["relevant_memories_text"]
                assert "讨厌猫" not in rt_cat["relevant_memories_text"]
                assert any(
                    b.get("id") == m_cat["id"] and b.get("reason") == "superseded"
                    for b in rt_cat["blocked_candidates"]
                )

                undo_res = await client.post(
                    f"/api/memories/curate-undo/{mutation_id}",
                    headers=headers,
                )
                assert undo_res.status_code == 200
                assert undo_res.json()["undone"] is True

                cat_restored = (
                    await client.get(f"/api/memories/{m_cat['id']}?character_id=char_a", headers=headers)
                ).json()
                assert cat_restored["status"] == "active"
                assert cat_restored["superseded_by"] is None
            finally:
                container.ws_hub.unregister(ws_client)


# ---------------------------------------------------------------------------
# 6. Unread backstage peer dynamics in <current_state> + isolation + cursor
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m3_unread_backstage_peer_dynamics_isolation_and_dynamic_flattening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m3_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_two_characters(client, headers, room_a="home_living", room_b="home_living")

        # Seed a visible backstage peer line (char_b speaking with char_a present) with double newline inside
        await container.timeline_service.append_message(
            channel="backstage",
            room_key="backstage:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_a", "char_b"],
            content="刚刚给客厅绿植浇完水\n\n顺手泡了桂花乌龙茶。",
        )
        # Seed a private char_b-only message that MUST NEVER leak into char_a's <current_state>
        await container.timeline_service.append_message(
            channel="backstage",
            room_key="backstage:home_living",
            room_id="home_living",
            sender_type="character",
            sender_id="char_b",
            visible_char_ids=["char_b"],
            content="绝密私房话_仅晚晴可见_9988",
        )

        with respx.mock(assert_all_called=False) as mock:
            mock.post("http://mock-main.local:8080/v1/chat/completions").mock(
                side_effect=lambda _req: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body("嗯，我闻到桂花乌龙茶的香味啦。"),
                )
            )

            # Turn 1: char_a sees unread visible backstage peer line in <current_state>, NOT private char_b line!
            r1 = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "客厅好香呀",
                    "visible_char_ids": ["char_a"],
                },
            )
            assert r1.status_code == 200
            trace1 = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
            cs_slot1 = _find_slot(trace1["manifest"], "current_state_peer")
            assert cs_slot1["rendered_text"].startswith("<current_state>\n")
            assert "桂花乌龙茶" in cs_slot1["rendered_text"]
            assert "绝密私房话_仅晚晴可见_9988" not in trace1["wire_request"]["body"]["messages"][0]["content"]
            assert "\n\n" not in cs_slot1["rendered_text"]

            # Turn 2: char_a's read cursor advanced -> old backstage peer line is no longer unread!
            r2 = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "再坐一会儿吧",
                    "visible_char_ids": ["char_a"],
                },
            )
            assert r2.status_code == 200
            trace2 = (await client.get("/api/traces/latest-chat", headers=headers)).json()["trace"]
            cs_slot2 = _find_slot(trace2["manifest"], "current_state_peer")
            assert "桂花乌龙茶" not in cs_slot2["rendered_text"]

            await container.turn_orchestrator.flush_post_turn_tasks()


# ---------------------------------------------------------------------------
# 7. Post-turn batch summarization threshold & regenerate cancel fence
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_m3_post_turn_batch_summarization_and_regenerate_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running_m3_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_two_characters(client, headers, room_a="home_living", room_b="cafe_window")
        await container.db.set_config("summary_batch_size", 2)

        batch_summary_json = json.dumps(
            {
                "summary": "我们在客厅约定周末一起做抹茶蛋糕。",
                "self_experience": "今天听见他想一起做抹茶蛋糕，我心里暖暖的，打算提前备好低筋面粉。",
                "importance": 0.8,
                "topics": ["烘焙", "抹茶蛋糕"],
                "key_facts": [
                    {
                        "subject": "用户",
                        "polarity": "affirm",
                        "content": "约好周末一起在厨房做抹茶蛋糕",
                        "importance": 0.82,
                        "mention_policy": "direct",
                        "evidence_excerpt": "我们周末一起在厨房做抹茶蛋糕吧",
                    }
                ],
                "entities_relations": [],
            },
            ensure_ascii=False,
        )

        with respx.mock(assert_all_called=False) as mock:
            mock.post("http://mock-main.local:8080/v1/chat/completions").mock(
                side_effect=lambda _req: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse_openai_body("好呀，周末我们一起烤抹茶蛋糕！"),
                )
            )
            mock.post("http://mock-util.local:9000/v1/chat/completions").mock(
                side_effect=lambda _req: httpx.Response(200, json=_json_openai_body(batch_summary_json))
            )

            send_res = await client.post(
                "/api/chat/send",
                headers=headers,
                json={
                    "channel": "in_person",
                    "room_key": "room:home_living",
                    "room_id": "home_living",
                    "content": "我们周末一起在厨房做抹茶蛋糕吧",
                    "visible_char_ids": ["char_a"],
                },
            )
            assert send_res.status_code == 200
            evts = _parse_sse_events(send_res.text)
            reply_id = next(e["message_id"] for e in evts if e["type"] == "character_done")

            await container.turn_orchestrator.flush_post_turn_tasks()

            a_mems = (await client.get("/api/memories?character_id=char_a", headers=headers)).json()["memories"]
            b_mems = (await client.get("/api/memories?character_id=char_b", headers=headers)).json()["memories"]
            assert any("抹茶蛋糕" in m["content"] for m in a_mems)
            assert any(m["tier"] == "self_experience" for m in a_mems)
            assert b_mems == []

            # Verify regenerate_message actively triggers cancel_pending_for_character(char_a)
            pending_cancel_ev = asyncio.Event()
            container.memory_summarizer._active_cancel_events.setdefault("char_a", set()).add(pending_cancel_ev)
            try:
                assert not pending_cancel_ev.is_set()
                regen_res = await client.post(
                    f"/api/chat/messages/{reply_id}/regenerate",
                    headers=headers,
                )
                assert regen_res.status_code == 200
                assert pending_cancel_ev.is_set(), "regenerate_message must cancel in-flight summarization for char_a"
            finally:
                container.memory_summarizer._active_cancel_events.get("char_a", set()).discard(pending_cancel_ev)

            await container.turn_orchestrator.flush_post_turn_tasks()
