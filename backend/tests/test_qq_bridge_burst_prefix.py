"""Unit tests for QQ bridge per-target FIFO outbound locking and Scheme 2A burst prefix optimization."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest

from app.config import Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.qq_bridge import (
    OneBotConnectionHub,
    QqBridgeService,
    load_qq_bridge_config,
    save_qq_bridge_config,
)
from app.qq_bridge import service as qq_service_mod
from app.qq_bridge.service import _PendingVoiceOnly, _parse_burst_index

OWNER_QQ = "100001"
SINGLE_BOT_QQ = "200001"
BOT_BETA_QQ = "200002"
GROUP_QQ = "900001"
DM_GROUP_ALPHA_QQ = "900010"


def _extract_frame_text(frame: dict[str, Any]) -> str:
    params = frame.get("params") if isinstance(frame.get("params"), dict) else {}
    segs = params.get("message")
    if isinstance(segs, str):
        return segs
    if not isinstance(segs, list):
        return ""
    return "".join(
        str(seg.get("data", {}).get("text") or "")
        for seg in segs
        if isinstance(seg, dict) and seg.get("type") == "text"
    )


def _extract_frame_target(bot_qq: str, frame: dict[str, Any]) -> tuple[str, str, str]:
    action = str(frame.get("action") or "")
    params = frame.get("params") if isinstance(frame.get("params"), dict) else {}
    if action == "send_group_msg":
        return (bot_qq, "group", str(params.get("group_id") or ""))
    return (bot_qq, "private", str(params.get("user_id") or ""))


class RecordingFakeWs:
    """Async fake OneBot reverse-WS peer that records outbound order, concurrency, and replies via echo."""

    def __init__(
        self,
        hub: OneBotConnectionHub,
        bot_qq: str,
        *,
        on_before_reply: Callable[[dict[str, Any], tuple[str, str, str], int], Awaitable[bool | None]]
        | None = None,
    ) -> None:
        self.hub = hub
        self.bot_qq = str(bot_qq)
        self._on_before_reply = on_before_reply
        self.records: list[dict[str, Any]] = []
        self.in_flight_by_target: dict[tuple[str, str, str], int] = {}
        self.max_in_flight_by_target: dict[tuple[str, str, str], int] = {}
        self._seq = 70000
        self._tasks: set[asyncio.Task[None]] = set()
        self.closed = False

    async def send_json(self, frame: dict[str, Any]) -> None:
        self._seq += 1
        call_index = len(self.records) + 1
        qq_msg_id = str(self._seq)
        target_key = _extract_frame_target(self.bot_qq, frame)
        text = _extract_frame_text(frame)

        cur_inflight = self.in_flight_by_target.get(target_key, 0) + 1
        self.in_flight_by_target[target_key] = cur_inflight
        self.max_in_flight_by_target[target_key] = max(
            self.max_in_flight_by_target.get(target_key, 0),
            cur_inflight,
        )

        record = {
            "call_index": call_index,
            "bot_qq": self.bot_qq,
            "target_key": target_key,
            "action": str(frame.get("action") or ""),
            "text": text,
            "qq_msg_id": qq_msg_id,
            "frame": frame,
        }
        self.records.append(record)

        async def _reply() -> None:
            should_fail = False
            try:
                if self._on_before_reply is not None:
                    res = await self._on_before_reply(frame, target_key, call_index)
                    should_fail = bool(res)
            finally:
                self.in_flight_by_target[target_key] = max(
                    0,
                    self.in_flight_by_target.get(target_key, 1) - 1,
                )

            echo = frame.get("echo")
            if echo is None:
                return
            if should_fail:
                self.hub.handle_api_response(
                    {
                        "status": "failed",
                        "retcode": 1400,
                        "wording": "synthetic onebot failure",
                        "echo": echo,
                    },
                    bot_qq=self.bot_qq,
                )
            else:
                self.hub.handle_api_response(
                    {
                        "status": "ok",
                        "retcode": 0,
                        "data": {"message_id": int(qq_msg_id)},
                        "echo": echo,
                    },
                    bot_qq=self.bot_qq,
                )

        task = asyncio.create_task(_reply())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    def texts_for_target(self, target_key: tuple[str, str, str]) -> list[str]:
        return [r["text"] for r in self.records if r["target_key"] == target_key]


async def _setup_bridge(
    tmp_path: Path,
    *,
    config_updates: dict[str, Any] | None = None,
    characters: list[tuple[str, str]] | None = None,
    bot_specs: list[tuple[str, Any]] | None = None,
    inflight_wait_timeout_s: float = 20.0,
) -> tuple[Database, QqBridgeService, dict[str, RecordingFakeWs]]:
    db = Database(tmp_path / "rp_town.db")
    await db.connect()
    await run_migrations(db)

    now = utc_now_iso()
    await db.execute_write("DELETE FROM character_states")
    await db.execute_write("DELETE FROM characters")
    char_list = characters if characters is not None else [
        ("char_alpha", "星河"),
        ("char_beta", "晴空"),
    ]
    for idx, (cid, name) in enumerate(char_list, start=1):
        await db.execute_write(
            """
            INSERT INTO characters (
              id, name, aliases_json, avatar_url, short_bio, persona_text,
              default_routine_json, tts_provider, tts_voice_id, tts_config_json,
              sort_order, enabled, created_at, updated_at
            )
            VALUES (?, ?, '[]', NULL, '测试简介', '测试人设', '{}', 'fish_audio', NULL, '{}', ?, 1, ?, ?)
            """,
            (cid, name, idx, now, now),
        )

    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    secrets = SecretManager(tmp_path / "app.secret")

    base_cfg: dict[str, Any] = {
        "enabled": True,
        "mode": "single_bot",
        "owner_qq_ids": [OWNER_QQ],
        "single_bot_qq": SINGLE_BOT_QQ,
        "single_group_id": GROUP_QQ,
        "single_dm_group_map": {},
        "single_default_char_id": "char_alpha",
        "prefix_in_group": True,
        "prefix_in_dm": False,
    }
    if config_updates:
        base_cfg.update(config_updates)
    await save_qq_bridge_config(db, secrets, base_cfg)

    hub = OneBotConnectionHub()
    sockets: dict[str, RecordingFakeWs] = {}
    specs = bot_specs if bot_specs is not None else [(SINGLE_BOT_QQ, None)]
    for bqq, hook in specs:
        ws = RecordingFakeWs(hub, bqq, on_before_reply=hook)
        await hub.register(bqq, ws)
        sockets[bqq] = ws

    svc = QqBridgeService(
        db=db,
        settings=settings,
        secrets=secrets,
        connection_hub=hub,
        inflight_wait_timeout_s=inflight_wait_timeout_s,
    )
    return db, svc, sockets


async def _insert_timeline_message(
    db: Database,
    *,
    message_id: int,
    room_key: str,
    sender_id: str,
    content: str,
) -> None:
    await db.execute_write(
        """
        INSERT INTO timeline_messages (
          id, seq, channel, room_key, room_id, sender_type, sender_id,
          visible_char_ids_json, content, attachments_json, is_proactive, created_at
        )
        VALUES (?, ?, 'phone', ?, NULL, 'character', ?, '[]', ?, '[]', 0, ?)
        """,
        (message_id, message_id, room_key, sender_id, content, utc_now_iso()),
    )


def _make_message_new_payload(
    *,
    message_id: int,
    char_id: str,
    char_name: str,
    content: str,
    room_key: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rk = room_key or f"phone:dm:{char_id}"
    return {
        "room_key": rk,
        "channel": "phone",
        "character_id": char_id,
        "character_name": char_name,
        "message_id": message_id,
        "message": {
            "id": message_id,
            "room_key": rk,
            "sender_type": "character",
            "sender_id": char_id,
            "sender_name": char_name,
            "content": content,
            "metadata": dict(metadata or {}),
        },
    }


async def _drain_bg_tasks(svc: QqBridgeService, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while svc._bg_tasks:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AssertionError(f"Timed out waiting for background tasks: {svc._bg_tasks!r}")
        await asyncio.wait_for(
            asyncio.gather(*list(svc._bg_tasks), return_exceptions=True),
            timeout=remaining,
        )


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------


def test_parse_burst_index_edge_cases() -> None:
    assert _parse_burst_index(0) == 0
    assert _parse_burst_index(1) == 1
    assert _parse_burst_index(2) == 2
    assert _parse_burst_index("0") == 0
    assert _parse_burst_index(" 2 ") == 2
    assert _parse_burst_index(None) is None
    assert _parse_burst_index(True) is None
    assert _parse_burst_index(False) is None
    assert _parse_burst_index(-1) is None
    assert _parse_burst_index("-2") is None
    assert _parse_burst_index("") is None
    assert _parse_burst_index("   ") is None
    assert _parse_burst_index("abc") is None
    assert _parse_burst_index(1.5) is None
    assert _parse_burst_index({}) is None


# ---------------------------------------------------------------------------
# 1. Single-bot multi-char burst: prefix only on bubble #0 + per-bubble id_bridge bind
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_bot_multi_char_burst_prefix_and_quote_binding(tmp_path: Path) -> None:
    db, svc, sockets = await _setup_bridge(tmp_path)
    ws = sockets[SINGLE_BOT_QQ]
    target_key = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    try:
        bubbles = [
            (101, 0, "我刚回屋"),
            (102, 1, "膜到了"),
            (103, 2, "先拆开看看"),
        ]
        for mid, idx, text in bubbles:
            await _insert_timeline_message(
                db,
                message_id=mid,
                room_key="phone:dm:char_alpha",
                sender_id="char_alpha",
                content=text,
            )
            await svc._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=mid,
                    char_id="char_alpha",
                    char_name="星河",
                    content=text,
                    metadata={
                        "burst_group_id": "burst_alpha_001",
                        "burst_index": idx,
                        "burst_total": 3,
                    },
                )
            )

        assert ws.texts_for_target(target_key) == [
            "【星河】我刚回屋",
            "膜到了",
            "先拆开看看",
        ]
        assert svc._last_outbound_burst_by_target[target_key] == ("char_alpha", "burst_alpha_001")

        # Every single bubble must retain its own id_bridge binding for quote-reply routing
        qq_ids = [r["qq_msg_id"] for r in ws.records]
        assert len(qq_ids) == 3
        for qq_id, (mid, _idx, _text) in zip(qq_ids, bubbles, strict=True):
            assert svc.id_bridge.get_timeline_id(SINGLE_BOT_QQ, qq_id) == mid
            assert svc.id_bridge.get_character_id(SINGLE_BOT_QQ, qq_id) == "char_alpha"

        # Even after char_beta speaks and takes single_bot DM focus, quoting bubble #2 or #3
        # routes precisely back to char_alpha and the exact timeline message_id!
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=104,
                char_id="char_beta",
                char_name="晴空",
                content="我这边也刚回来",
            )
        )
        assert svc._active_single_dm_char_id == "char_beta"

        quoted_char_1, quoted_mid_1 = await svc._resolve_single_dm_quoted_character(
            bot_qq=SINGLE_BOT_QQ,
            reply_qq_msg_id=qq_ids[1],
        )
        quoted_char_2, quoted_mid_2 = await svc._resolve_single_dm_quoted_character(
            bot_qq=SINGLE_BOT_QQ,
            reply_qq_msg_id=qq_ids[2],
        )
        assert (quoted_char_1, quoted_mid_1) == ("char_alpha", 102)
        assert (quoted_char_2, quoted_mid_2) == ("char_alpha", 103)
    finally:
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 2. Interleaved other character proactive / message.new restores prefix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interleaved_other_char_proactive_and_message_new_restore_prefix(
    tmp_path: Path,
) -> None:
    db, svc, sockets = await _setup_bridge(tmp_path)
    ws = sockets[SINGLE_BOT_QQ]
    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    group_target = (SINGLE_BOT_QQ, "group", GROUP_QQ)
    try:
        # Part A: deliver_proactive from char_beta lands between char_alpha bubble #0 and #1
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=201,
                char_id="char_alpha",
                char_name="星河",
                content="等我一下",
                metadata={"burst_group_id": "burst_interleave_a", "burst_index": 0, "burst_total": 3},
            )
        )
        proactive_res = await svc.deliver_proactive(
            record_id=11,
            character_id="char_beta",
            character_name="晴空",
            message_id=202,
            content="晚上想吃面吗",
            room_key="phone:dm:char_beta",
        )
        assert proactive_res["delivered"] is True

        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=203,
                char_id="char_alpha",
                char_name="星河",
                content="马上过来",
                metadata={"burst_group_id": "burst_interleave_a", "burst_index": 1, "burst_total": 3},
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=204,
                char_id="char_alpha",
                char_name="星河",
                content="顺手拿件外套",
                metadata={"burst_group_id": "burst_interleave_a", "burst_index": 2, "burst_total": 3},
            )
        )

        # Part B: message.new from char_beta lands between char_alpha's next burst #0 and #1
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=205,
                char_id="char_alpha",
                char_name="星河",
                content="对了",
                metadata={"burst_group_id": "burst_interleave_b", "burst_index": 0, "burst_total": 2},
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=206,
                char_id="char_beta",
                char_name="晴空",
                content="我在厨房呢",
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=207,
                char_id="char_alpha",
                char_name="星河",
                content="钥匙放桌上了",
                metadata={"burst_group_id": "burst_interleave_b", "burst_index": 1, "burst_total": 2},
            )
        )

        assert ws.texts_for_target(dm_target) == [
            "【星河】等我一下",
            "【晴空】晚上想吃面吗",
            "【星河】马上过来",
            "顺手拿件外套",
            "【星河】对了",
            "【晴空】我在厨房呢",
            "【星河】钥匙放桌上了",
        ]

        # Part C: Shared phone:group also restores prefix when another speaker interleaves
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=208,
                char_id="char_alpha",
                char_name="星河",
                room_key="phone:group",
                content="群里说一声",
                metadata={"burst_group_id": "burst_grp_1", "burst_index": 0, "burst_total": 2},
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=209,
                char_id="char_beta",
                char_name="晴空",
                room_key="phone:group",
                content="收到啦",
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=210,
                char_id="char_alpha",
                char_name="星河",
                room_key="phone:group",
                content="七点开饭",
                metadata={"burst_group_id": "burst_grp_1", "burst_index": 1, "burst_total": 2},
            )
        )
        assert ws.texts_for_target(group_target) == [
            "【星河】群里说一声",
            "【晴空】收到啦",
            "【星河】七点开饭",
        ]
    finally:
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 3. Independent non-burst replies (and malformed metadata) always keep prefix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_independent_non_burst_messages_always_keep_prefix(tmp_path: Path) -> None:
    db, svc, sockets = await _setup_bridge(tmp_path)
    ws = sockets[SINGLE_BOT_QQ]
    target_key = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    try:
        # Two independent non-burst messages from the same character
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=301,
                char_id="char_alpha",
                char_name="星河",
                content="刚才忘了说",
                metadata={},
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=302,
                char_id="char_alpha",
                char_name="星河",
                content="明天八点见",
                metadata={},
            )
        )
        # Malformed or non-matching burst metadata must fail-open to keeping prefix
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=303,
                char_id="char_alpha",
                char_name="星河",
                content="索引为布尔不误省",
                metadata={"burst_group_id": "burst_weird", "burst_index": True},
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=304,
                char_id="char_alpha",
                char_name="星河",
                content="新一组首条仍带前缀",
                metadata={"burst_group_id": "burst_weird", "burst_index": 0},
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=305,
                char_id="char_alpha",
                char_name="星河",
                content="不同组号索引1也带前缀",
                metadata={"burst_group_id": "burst_other", "burst_index": 1},
            )
        )

        assert ws.texts_for_target(target_key) == [
            "【星河】刚才忘了说",
            "【星河】明天八点见",
            "【星河】索引为布尔不误省",
            "【星河】新一组首条仍带前缀",
            "【星河】不同组号索引1也带前缀",
        ]
    finally:
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 4. Dedicated bot / dedicated DM group mode (add_name_prefix=False): never add prefix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dedicated_bot_and_dm_group_modes_never_add_prefix(tmp_path: Path) -> None:
    # 4A: multi_bot dedicated bot per character (add_name_prefix=False)
    db1, svc1, sockets1 = await _setup_bridge(
        tmp_path / "multi_bot",
        config_updates={
            "mode": "multi_bot",
            "single_bot_qq": "",
            "multi_group_id": GROUP_QQ,
            "multi_bot_accounts": [
                {"character_id": "char_alpha", "bot_qq": SINGLE_BOT_QQ, "enabled": True},
                {"character_id": "char_beta", "bot_qq": BOT_BETA_QQ, "enabled": True},
            ],
            "prefix_in_dm": False,
        },
        bot_specs=[(SINGLE_BOT_QQ, None), (BOT_BETA_QQ, None)],
    )
    try:
        for idx, (mid, content) in enumerate([(401, "到了"), (402, "刚进门"), (403, "好热")]):
            await svc1._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=mid,
                    char_id="char_alpha",
                    char_name="星河",
                    content=content,
                    metadata={"burst_group_id": "burst_multi_1", "burst_index": idx, "burst_total": 3},
                )
            )
        assert sockets1[SINGLE_BOT_QQ].texts_for_target((SINGLE_BOT_QQ, "private", OWNER_QQ)) == [
            "到了",
            "刚进门",
            "好热",
        ]
    finally:
        await svc1.aclose()
        await db1.close()

    # 4B: single_bot dedicated 2-person DM group (add_name_prefix=False)
    db2, svc2, sockets2 = await _setup_bridge(
        tmp_path / "single_dm_group",
        config_updates={
            "single_dm_group_map": {"char_alpha": DM_GROUP_ALPHA_QQ},
            "prefix_in_dm": False,
        },
    )
    try:
        for idx, (mid, content) in enumerate([(411, "刚下班"), (412, "在地铁上"), (413, "快到家了")]):
            await svc2._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=mid,
                    char_id="char_alpha",
                    char_name="星河",
                    content=content,
                    metadata={"burst_group_id": "burst_dmgrp_1", "burst_index": idx, "burst_total": 3},
                )
            )
        assert sockets2[SINGLE_BOT_QQ].texts_for_target((SINGLE_BOT_QQ, "group", DM_GROUP_ALPHA_QQ)) == [
            "刚下班",
            "在地铁上",
            "快到家了",
        ]
    finally:
        await svc2.aclose()
        await db2.close()


# ---------------------------------------------------------------------------
# 5. Concurrent same-target FIFO lock + no prefix race + cross-target concurrency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_same_target_strict_fifo_and_cross_target_concurrency(
    tmp_path: Path,
) -> None:
    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    group_target = (SINGLE_BOT_QQ, "group", GROUP_QQ)

    first_dm_entered = asyncio.Event()
    release_first_dm = asyncio.Event()
    group_done_while_dm_blocked = False

    async def controlled_reply(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == dm_target and call_index == 1:
            first_dm_entered.set()
            await asyncio.wait_for(release_first_dm.wait(), timeout=3.0)
        return False

    db, svc, sockets = await _setup_bridge(
        tmp_path,
        bot_specs=[(SINGLE_BOT_QQ, controlled_reply)],
    )
    ws = sockets[SINGLE_BOT_QQ]
    try:
        # 5A: Fire 3 burst bubbles via on_ws_event back-to-back (0ms gap) while #0 is paused mid-send
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=501,
                char_id="char_alpha",
                char_name="星河",
                content="第一句",
                metadata={"burst_group_id": "burst_fifo_1", "burst_index": 0, "burst_total": 3},
            ),
        )
        await asyncio.wait_for(first_dm_entered.wait(), timeout=2.0)

        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=502,
                char_id="char_alpha",
                char_name="星河",
                content="第二句",
                metadata={"burst_group_id": "burst_fifo_1", "burst_index": 1, "burst_total": 3},
            ),
        )
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=503,
                char_id="char_alpha",
                char_name="星河",
                content="第三句",
                metadata={"burst_group_id": "burst_fifo_1", "burst_index": 2, "burst_total": 3},
            ),
        )

        # 5B: While private DM target is blocked, a DIFFERENT target (group chat) MUST NOT be blocked!
        await asyncio.wait_for(
            svc._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=504,
                    char_id="char_beta",
                    char_name="晴空",
                    room_key="phone:group",
                    content="群里独立并发发送",
                )
            ),
            timeout=1.5,
        )
        group_done_while_dm_blocked = not release_first_dm.is_set()
        assert group_done_while_dm_blocked is True
        assert ws.texts_for_target(group_target) == ["【晴空】群里独立并发发送"]

        # Bubble #1 and #2 must still be waiting behind bubble #0 on dm_target
        assert ws.texts_for_target(dm_target) == ["【星河】第一句"]
        assert ws.max_in_flight_by_target[dm_target] == 1

        release_first_dm.set()
        await _drain_bg_tasks(svc)

        assert ws.max_in_flight_by_target[dm_target] == 1
        assert ws.texts_for_target(dm_target) == [
            "【星河】第一句",
            "第二句",
            "第三句",
        ]
    finally:
        await svc.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_concurrent_direct_two_bubbles_fifo_lock_prevents_prefix_race(
    tmp_path: Path,
) -> None:
    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    entered_first = asyncio.Event()
    gate_first = asyncio.Event()

    async def pause_first_bubble(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == dm_target and call_index == 1:
            entered_first.set()
            await asyncio.wait_for(gate_first.wait(), timeout=3.0)
        return False

    db, svc, sockets = await _setup_bridge(
        tmp_path,
        bot_specs=[(SINGLE_BOT_QQ, pause_first_bubble)],
    )
    ws = sockets[SINGLE_BOT_QQ]
    try:
        t0 = asyncio.create_task(
            svc._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=541,
                    char_id="char_alpha",
                    char_name="星河",
                    content="刚到家",
                    metadata={"burst_group_id": "burst_direct_fifo", "burst_index": 0, "burst_total": 2},
                )
            )
        )
        await asyncio.wait_for(entered_first.wait(), timeout=2.0)

        # Launch bubble #1 directly while bubble #0 is still mid-send inside target_lock
        t1 = asyncio.create_task(
            svc._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=542,
                    char_id="char_alpha",
                    char_name="星河",
                    content="累死了",
                    metadata={"burst_group_id": "burst_direct_fifo", "burst_index": 1, "burst_total": 2},
                )
            )
        )
        await asyncio.sleep(0.03)
        assert len(ws.records) == 1
        assert ws.max_in_flight_by_target[dm_target] == 1

        gate_first.set()
        await asyncio.gather(t0, t1)

        assert ws.max_in_flight_by_target[dm_target] == 1
        assert ws.texts_for_target(dm_target) == ["【星河】刚到家", "累死了"]
    finally:
        await svc.aclose()
        await db.close()


@pytest.mark.asyncio
async def test_concurrent_direct_calls_and_proactive_interleave_under_lock(
    tmp_path: Path,
) -> None:
    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    gate_first = asyncio.Event()
    entered_first = asyncio.Event()

    async def pause_first_only(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == dm_target and call_index == 1:
            entered_first.set()
            await asyncio.wait_for(gate_first.wait(), timeout=3.0)
        return False

    db, svc, sockets = await _setup_bridge(
        tmp_path,
        bot_specs=[(SINGLE_BOT_QQ, pause_first_only)],
    )
    ws = sockets[SINGLE_BOT_QQ]
    try:
        # Start bubble #0 directly and hold it inside target_lock during send_message
        t0 = asyncio.create_task(
            svc._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=551,
                    char_id="char_alpha",
                    char_name="星河",
                    content="先发一条",
                    metadata={"burst_group_id": "burst_race_1", "burst_index": 0, "burst_total": 2},
                )
            )
        )
        await asyncio.wait_for(entered_first.wait(), timeout=2.0)

        # Queue char_beta proactive first, then char_alpha bubble #1 behind it on the same lock
        t_pro = asyncio.create_task(
            svc.deliver_proactive(
                record_id=21,
                character_id="char_beta",
                character_name="晴空",
                message_id=552,
                content="我插个嘴",
                room_key="phone:dm:char_beta",
            )
        )
        # Wait until deliver_proactive has queued on target_lock before queuing bubble #1
        await asyncio.sleep(0.03)
        t1 = asyncio.create_task(
            svc._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=553,
                    char_id="char_alpha",
                    char_name="星河",
                    content="再补一句",
                    metadata={"burst_group_id": "burst_race_1", "burst_index": 1, "burst_total": 2},
                )
            )
        )
        await asyncio.sleep(0.03)

        # Nothing else should have reached OneBot yet
        assert len(ws.records) == 1
        assert ws.max_in_flight_by_target[dm_target] == 1

        gate_first.set()
        await asyncio.gather(t0, t_pro, t1)

        assert ws.max_in_flight_by_target[dm_target] == 1
        sent = ws.texts_for_target(dm_target)
        assert sent[0] == "【星河】先发一条"
        assert set(sent[1:]) in (
            {"【晴空】我插个嘴", "【星河】再补一句"},
            {"【晴空】我插个嘴", "再补一句"},
        )
        # Verify exact prefix invariant relative to actual serialized arrival order!
        if sent[1] == "【晴空】我插个嘴":
            assert sent[2] == "【星河】再补一句"
        else:
            assert sent[1] == "再补一句"
            assert sent[2] == "【晴空】我插个嘴"
    finally:
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 6. Helper text, voice fallback, send failure, and character disable reset burst state
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_helper_text_voice_fallback_failure_and_disable_reset_burst_state(
    tmp_path: Path,
) -> None:
    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    fail_next_send = False

    async def maybe_fail(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        nonlocal fail_next_send
        if fail_next_send:
            fail_next_send = False
            return True
        return False

    db, svc, sockets = await _setup_bridge(
        tmp_path,
        bot_specs=[(SINGLE_BOT_QQ, maybe_fail)],
    )
    ws = sockets[SINGLE_BOT_QQ]
    try:
        # 6A: _safe_send_qq_text (command reply) clears burst state so bubble #1 restores prefix
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=601,
                char_id="char_alpha",
                char_name="星河",
                content="准备出门",
                metadata={"burst_group_id": "burst_reset_1", "burst_index": 0, "burst_total": 2},
            )
        )
        await svc._safe_send_qq_text(SINGLE_BOT_QQ, "private", OWNER_QQ, "当前私聊对象：星河")
        assert dm_target not in svc._last_outbound_burst_by_target

        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=602,
                char_id="char_alpha",
                char_name="星河",
                content="刚下楼",
                metadata={"burst_group_id": "burst_reset_1", "burst_index": 1, "burst_total": 2},
            )
        )

        # 6B: _send_voice_only_fallback_text breaks burst continuity -> next bubble restores prefix
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=603,
                char_id="char_alpha",
                char_name="星河",
                content="听我说",
                metadata={"burst_group_id": "burst_reset_2", "burst_index": 0, "burst_total": 2},
            )
        )
        fb_ok = await svc._send_voice_only_fallback_text(
            _PendingVoiceOnly(
                message_id=604,
                room_key="phone:dm:char_alpha",
                character_id="char_alpha",
                character_name="星河",
                voice_text="语音转文字回退",
                created_at=0.0,
            ),
            reason="tts_failed",
        )
        assert fb_ok is True
        assert svc._last_outbound_burst_by_target[dm_target] == ("char_alpha", "")

        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=605,
                char_id="char_alpha",
                char_name="星河",
                content="就是这个事",
                metadata={"burst_group_id": "burst_reset_2", "burst_index": 1, "burst_total": 2},
            )
        )

        # 6C: Failed send on bubble #0 must not poison burst state -> bubble #1 restores prefix, #2 omits
        fail_next_send = True
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=606,
                char_id="char_alpha",
                char_name="星河",
                content="发送失败的首条",
                metadata={"burst_group_id": "burst_reset_3", "burst_index": 0, "burst_total": 3},
            )
        )
        assert dm_target not in svc._last_outbound_burst_by_target

        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=607,
                char_id="char_alpha",
                char_name="星河",
                content="第二条自动补前缀",
                metadata={"burst_group_id": "burst_reset_3", "burst_index": 1, "burst_total": 3},
            )
        )
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=608,
                char_id="char_alpha",
                char_name="星河",
                content="第三条紧跟省前缀",
                metadata={"burst_group_id": "burst_reset_3", "burst_index": 2, "burst_total": 3},
            )
        )

        assert svc._outbound_delivery[606] is False
        assert svc._outbound_delivery[607] is True
        assert svc._outbound_delivery[608] is True

        assert ws.texts_for_target(dm_target) == [
            "【星河】准备出门",
            "当前私聊对象：星河",
            "【星河】刚下楼",
            "【星河】听我说",
            "【星河】语音转文字回退",
            "【星河】就是这个事",
            "【星河】发送失败的首条",
            "【星河】第二条自动补前缀",
            "第三条紧跟省前缀",
        ]

        # 6D: on_character_disabled cleans only disabled character's burst entries
        group_target = (SINGLE_BOT_QQ, "group", GROUP_QQ)
        svc._last_outbound_burst_by_target[group_target] = ("char_beta", "burst_beta_keep")
        assert svc._last_outbound_burst_by_target[dm_target] == ("char_alpha", "burst_reset_3")

        await svc.on_character_disabled("char_alpha")
        assert dm_target not in svc._last_outbound_burst_by_target
        assert svc._last_outbound_burst_by_target[group_target] == ("char_beta", "burst_beta_keep")
    finally:
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 7. Codex #2 regression: re-check disabled character & disabled bridge inside target lock
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lock_recheck_aborts_disabled_character_and_disabled_bridge_without_polluting_burst_state(
    tmp_path: Path,
) -> None:
    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)

    # 7A: Character disabled while queued behind an in-flight send on the same target lock
    entered_a = asyncio.Event()
    release_a = asyncio.Event()

    async def pause_first_a(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == dm_target and call_index == 1:
            entered_a.set()
            await asyncio.wait_for(release_a.wait(), timeout=3.0)
        return False

    db1, svc1, sockets1 = await _setup_bridge(
        tmp_path / "disable_char_recheck",
        bot_specs=[(SINGLE_BOT_QQ, pause_first_a)],
    )
    ws1 = sockets1[SINGLE_BOT_QQ]
    try:
        t_alpha = asyncio.create_task(
            svc1._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=701,
                    char_id="char_alpha",
                    char_name="星河",
                    content="我在发消息",
                    metadata={"burst_group_id": "burst_recheck_a", "burst_index": 0, "burst_total": 2},
                )
            )
        )
        await asyncio.wait_for(entered_a.wait(), timeout=2.0)

        # Queue char_beta deliveries across message.new, deliver_proactive, and voice fallback
        t_beta_msg = asyncio.create_task(
            svc1._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=702,
                    char_id="char_beta",
                    char_name="晴空",
                    content="停用前排队的普通消息",
                )
            )
        )
        t_beta_pro = asyncio.create_task(
            svc1.deliver_proactive(
                record_id=71,
                character_id="char_beta",
                character_name="晴空",
                message_id=703,
                content="停用前排队的主动消息",
                room_key="phone:dm:char_beta",
            )
        )
        t_beta_fb = asyncio.create_task(
            svc1._send_voice_only_fallback_text(
                _PendingVoiceOnly(
                    message_id=704,
                    room_key="phone:dm:char_beta",
                    character_id="char_beta",
                    character_name="晴空",
                    voice_text="停用前排队的语音回退",
                    created_at=0.0,
                ),
                reason="tts_failed",
            )
        )
        # Allow queued tasks to finish pre-lock checks and block on dm_target lock
        await asyncio.sleep(0.05)

        # Disable char_beta while char_alpha still holds the target lock
        await db1.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_beta'")
        await svc1.on_character_disabled("char_beta")

        release_a.set()
        _a_res, _b_msg_res, b_pro_res, b_fb_res = await asyncio.gather(
            t_alpha,
            t_beta_msg,
            t_beta_pro,
            t_beta_fb,
        )

        # char_beta must NEVER send and must NEVER pollute _last_outbound_burst_by_target
        assert ws1.texts_for_target(dm_target) == ["【星河】我在发消息"]
        assert svc1._outbound_delivery[702] is False
        assert svc1._outbound_delivery[703] is False
        assert b_pro_res["delivered"] is False
        assert b_pro_res["error"] == "character_disabled"
        assert b_fb_res is False
        assert svc1._last_outbound_burst_by_target[dm_target] == ("char_alpha", "burst_recheck_a")

        # Follow-up bubble #1 of char_alpha continues seamlessly without prefix pollution
        await svc1._handle_ws_message_new(
            _make_message_new_payload(
                message_id=705,
                char_id="char_alpha",
                char_name="星河",
                content="刚发完",
                metadata={"burst_group_id": "burst_recheck_a", "burst_index": 1, "burst_total": 2},
            )
        )
        assert ws1.texts_for_target(dm_target) == ["【星河】我在发消息", "刚发完"]
    finally:
        await svc1.aclose()
        await db1.close()

    # 7B: QQ bridge disabled while queued behind an in-flight send on the same target lock
    entered_b = asyncio.Event()
    release_b = asyncio.Event()

    async def pause_first_b(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == dm_target and call_index == 1:
            entered_b.set()
            await asyncio.wait_for(release_b.wait(), timeout=3.0)
        return False

    db2, svc2, sockets2 = await _setup_bridge(
        tmp_path / "disable_bridge_recheck",
        bot_specs=[(SINGLE_BOT_QQ, pause_first_b)],
    )
    ws2 = sockets2[SINGLE_BOT_QQ]
    try:
        t_first = asyncio.create_task(
            svc2._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=711,
                    char_id="char_alpha",
                    char_name="星河",
                    content="关桥前已在发的消息",
                    metadata={"burst_group_id": "burst_bridge_off", "burst_index": 0, "burst_total": 2},
                )
            )
        )
        await asyncio.wait_for(entered_b.wait(), timeout=2.0)

        t_queued_msg = asyncio.create_task(
            svc2._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=712,
                    char_id="char_beta",
                    char_name="晴空",
                    content="关桥前排队的普通消息",
                )
            )
        )
        t_queued_pro = asyncio.create_task(
            svc2.deliver_proactive(
                record_id=72,
                character_id="char_beta",
                character_name="晴空",
                message_id=713,
                content="关桥前排队的主动消息",
                room_key="phone:dm:char_beta",
            )
        )
        await asyncio.sleep(0.05)

        # Disable QQ bridge in persisted config while t_first still holds dm_target lock
        await save_qq_bridge_config(db2, svc2.secrets, {"enabled": False})

        release_b.set()
        _first_res, _q_msg_res, q_pro_res = await asyncio.gather(
            t_first,
            t_queued_msg,
            t_queued_pro,
        )

        assert ws2.texts_for_target(dm_target) == ["【星河】关桥前已在发的消息"]
        assert svc2._outbound_delivery[712] is False
        assert svc2._outbound_delivery[713] is False
        assert q_pro_res["delivered"] is False
        assert q_pro_res["error"] == "qq_bridge_disabled"
        assert svc2._last_outbound_burst_by_target[dm_target] == ("char_alpha", "burst_bridge_off")
    finally:
        await svc2.aclose()
        await db2.close()


# ---------------------------------------------------------------------------
# 8. Codex #5 regression: cross-character DM arrival order A1 -> A2 -> B1 + group concurrency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cross_char_dm_arrival_order_a1_a2_b1_strict_fifo_and_group_concurrent(
    tmp_path: Path,
) -> None:
    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    group_target = (SINGLE_BOT_QQ, "group", GROUP_QQ)

    first_dm_entered = asyncio.Event()
    release_first_dm = asyncio.Event()

    async def pause_a1_only(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == dm_target and call_index == 1:
            first_dm_entered.set()
            await asyncio.wait_for(release_first_dm.wait(), timeout=3.0)
        return False

    db, svc, sockets = await _setup_bridge(
        tmp_path,
        bot_specs=[(SINGLE_BOT_QQ, pause_a1_only)],
    )
    ws = sockets[SINGLE_BOT_QQ]
    try:
        # A1 arrives first and pauses mid-send while holding dm_target lock
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=801,
                char_id="char_alpha",
                char_name="星河",
                content="刚到车站",
                metadata={"burst_group_id": "burst_cross_order", "burst_index": 0, "burst_total": 2},
            ),
        )
        await asyncio.wait_for(first_dm_entered.wait(), timeout=2.0)

        # A2 arrives second, then B1 (different character in same shared DM) arrives third
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=802,
                char_id="char_alpha",
                char_name="星河",
                content="车马上进站",
                metadata={"burst_group_id": "burst_cross_order", "burst_index": 1, "burst_total": 2},
            ),
        )
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=803,
                char_id="char_beta",
                char_name="晴空",
                content="路上小心",
            ),
        )
        await asyncio.sleep(0.03)

        # Group message via on_ws_event must still execute concurrently while DM chain is blocked!
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=804,
                char_id="char_beta",
                char_name="晴空",
                room_key="phone:group",
                content="群里先发一条",
            ),
        )
        group_entry = svc._outbound_delivery[804]
        if isinstance(group_entry, asyncio.Future):
            assert await asyncio.wait_for(asyncio.shield(group_entry), timeout=1.5) is True
        else:
            assert group_entry is True
        assert not release_first_dm.is_set()
        assert ws.texts_for_target(group_target) == ["【晴空】群里先发一条"]

        # Neither A2 nor B1 should have sent yet
        assert ws.texts_for_target(dm_target) == ["【星河】刚到车站"]

        # Release A1 -> MUST deliver strictly A1 -> A2 (prefix omitted) -> B1 (with prefix)!
        release_first_dm.set()
        await _drain_bg_tasks(svc)

        assert ws.max_in_flight_by_target[dm_target] == 1
        assert ws.texts_for_target(dm_target) == [
            "【星河】刚到车站",
            "车马上进站",
            "【晴空】路上小心",
        ]
        # Verify enqueue chain and per-target FIFO queues/workers cleaned up with zero leaks
        assert svc._enqueue_order_tail is None
        assert svc._outbound_target_queues == {}
        assert svc._outbound_target_workers == {}
    finally:
        await svc.aclose()
        await db.close()



# ---------------------------------------------------------------------------
# 9. Codex Round-2 P1-4 regression: config target change while queued rebinds cleanly
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_4_target_change_while_queued_rebinds_lock_and_never_leaks_to_old_owner(
    tmp_path: Path,
) -> None:
    old_owner = OWNER_QQ
    new_owner = "100002"
    old_target = (SINGLE_BOT_QQ, "private", old_owner)
    new_target = (SINGLE_BOT_QQ, "private", new_owner)

    # 9A: owner_qq_ids changed old_owner -> new_owner while old_owner lock is held
    entered_old = asyncio.Event()
    release_old = asyncio.Event()

    async def pause_first_old(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == old_target and call_index == 1:
            entered_old.set()
            await asyncio.wait_for(release_old.wait(), timeout=3.0)
        return False

    db1, svc1, sockets1 = await _setup_bridge(
        tmp_path / "rebind_owner",
        bot_specs=[(SINGLE_BOT_QQ, pause_first_old)],
    )
    ws1 = sockets1[SINGLE_BOT_QQ]
    try:
        # Hold old_owner target lock via on_ws_event
        await svc1.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=901,
                char_id="char_alpha",
                char_name="星河",
                content="发给旧主人",
                metadata={"burst_group_id": "burst_old_owner", "burst_index": 0, "burst_total": 2},
            ),
        )
        await asyncio.wait_for(entered_old.wait(), timeout=2.0)

        # Queue 3 deliveries before config change: target FIFO queue item, direct message.new, and proactive
        await svc1.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=902,
                char_id="char_beta",
                char_name="晴空",
                content="队列重绑定消息",
            ),
        )
        t_direct = asyncio.create_task(
            svc1._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=903,
                    char_id="char_beta",
                    char_name="晴空",
                    content="直调重绑定消息",
                )
            )
        )
        t_pro = asyncio.create_task(
            svc1.deliver_proactive(
                record_id=91,
                character_id="char_beta",
                character_name="晴空",
                message_id=904,
                content="主动重绑定消息",
                room_key="phone:dm:char_beta",
            )
        )
        await asyncio.sleep(0.05)

        # Admin changes owner_qq_ids while old_owner lock is still held
        await save_qq_bridge_config(db1, svc1.secrets, {"owner_qq_ids": [new_owner]})

        release_old.set()
        _direct_res, pro_res = await asyncio.gather(t_direct, t_pro)
        await _drain_bg_tasks(svc1)

        # Queued deliveries must NEVER leak to old_owner and must arrive cleanly at new_owner
        assert ws1.texts_for_target(old_target) == ["【星河】发给旧主人"]
        new_owner_texts = ws1.texts_for_target(new_target)
        assert set(new_owner_texts) == {
            "【晴空】队列重绑定消息",
            "【晴空】直调重绑定消息",
            "【晴空】主动重绑定消息",
        }
        assert len(new_owner_texts) == 3
        assert pro_res["delivered"] is True
        assert svc1._outbound_delivery[902] is True
        assert svc1._outbound_delivery[903] is True
        assert svc1._outbound_delivery[904] is True
        assert svc1._last_outbound_burst_by_target[old_target] == ("char_alpha", "burst_old_owner")
    finally:
        await svc1.aclose()
        await db1.close()

    # 9B: Target switched to an offline bot (resolve_outbound_target -> None) while queued -> safely abort
    entered_off = asyncio.Event()
    release_off = asyncio.Event()

    async def pause_first_off(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == old_target and call_index == 1:
            entered_off.set()
            await asyncio.wait_for(release_off.wait(), timeout=3.0)
        return False

    db2, svc2, sockets2 = await _setup_bridge(
        tmp_path / "rebind_offline",
        bot_specs=[(SINGLE_BOT_QQ, pause_first_off)],
    )
    ws2 = sockets2[SINGLE_BOT_QQ]
    try:
        t_first = asyncio.create_task(
            svc2._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=911,
                    char_id="char_alpha",
                    char_name="星河",
                    content="切换离线前首条",
                    metadata={"burst_group_id": "burst_offline", "burst_index": 0, "burst_total": 2},
                )
            )
        )
        await asyncio.wait_for(entered_off.wait(), timeout=2.0)

        t_msg_off = asyncio.create_task(
            svc2._handle_ws_message_new(
                _make_message_new_payload(
                    message_id=912,
                    char_id="char_beta",
                    char_name="晴空",
                    content="离线后应放弃的普通消息",
                )
            )
        )
        t_pro_off = asyncio.create_task(
            svc2.deliver_proactive(
                record_id=92,
                character_id="char_beta",
                character_name="晴空",
                message_id=913,
                content="离线后应放弃的主动消息",
                room_key="phone:dm:char_beta",
            )
        )
        await asyncio.sleep(0.05)

        # Switch configured single_bot_qq to an offline bot so no online target remains
        await save_qq_bridge_config(db2, svc2.secrets, {"single_bot_qq": "299999"})

        release_off.set()
        _first_res, _msg_off_res, pro_off_res = await asyncio.gather(t_first, t_msg_off, t_pro_off)

        assert ws2.texts_for_target(old_target) == ["【星河】切换离线前首条"]
        assert svc2._outbound_delivery[912] is False
        assert svc2._outbound_delivery[913] is False
        assert pro_off_res["delivered"] is False
        assert pro_off_res["error"] == "no_online_bot_target"
        assert svc2._last_outbound_burst_by_target[old_target] == ("char_alpha", "burst_offline")
    finally:
        await svc2.aclose()
        await db2.close()


# ---------------------------------------------------------------------------
# 10. Codex Round-2 P2-2 regression: no timeout overtaking + multi_bot DM concurrency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_2a_slow_first_send_exceeding_inflight_timeout_never_overtakes_fifo(
    tmp_path: Path,
) -> None:
    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)

    async def slow_first_send(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == dm_target and call_index == 1:
            # Exceed both passed timeout (0.05s) and clamped minimum (0.1s) by >2.5x to prove zero timeout overtaking
            await asyncio.sleep(0.28)
        return False

    db, svc, sockets = await _setup_bridge(
        tmp_path,
        bot_specs=[(SINGLE_BOT_QQ, slow_first_send)],
        inflight_wait_timeout_s=0.05,
    )
    ws = sockets[SINGLE_BOT_QQ]
    try:
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=921,
                char_id="char_alpha",
                char_name="星河",
                content="慢首条消息",
                metadata={"burst_group_id": "burst_slow_fifo", "burst_index": 0, "burst_total": 2},
            ),
        )
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=922,
                char_id="char_alpha",
                char_name="星河",
                content="紧跟第二条省前缀",
                metadata={"burst_group_id": "burst_slow_fifo", "burst_index": 1, "burst_total": 2},
            ),
        )
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=923,
                char_id="char_beta",
                char_name="晴空",
                content="第三条不插队",
            ),
        )

        await _drain_bg_tasks(svc)

        assert ws.max_in_flight_by_target[dm_target] == 1
        assert ws.texts_for_target(dm_target) == [
            "【星河】慢首条消息",
            "紧跟第二条省前缀",
            "【晴空】第三条不插队",
        ]
        assert svc._enqueue_order_tail is None
        assert svc._outbound_target_queues == {}
        assert svc._outbound_target_workers == {}
    finally:
        await svc.aclose()
        await db.close()



@pytest.mark.asyncio
async def test_p2_2b_multi_bot_distinct_dm_bots_deliver_concurrently_without_blocking(
    tmp_path: Path,
) -> None:
    bot_a_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    bot_b_target = (BOT_BETA_QQ, "private", OWNER_QQ)

    alpha_entered = asyncio.Event()
    release_alpha = asyncio.Event()

    async def pause_bot_a_first(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        if target_key == bot_a_target and call_index == 1:
            alpha_entered.set()
            await asyncio.wait_for(release_alpha.wait(), timeout=3.0)
        return False

    db, svc, sockets = await _setup_bridge(
        tmp_path,
        config_updates={
            "mode": "multi_bot",
            "single_bot_qq": "",
            "multi_group_id": GROUP_QQ,
            "multi_bot_accounts": [
                {"character_id": "char_alpha", "bot_qq": SINGLE_BOT_QQ, "enabled": True},
                {"character_id": "char_beta", "bot_qq": BOT_BETA_QQ, "enabled": True},
            ],
            "prefix_in_dm": False,
        },
        bot_specs=[(SINGLE_BOT_QQ, pause_bot_a_first), (BOT_BETA_QQ, None)],
    )
    ws_a = sockets[SINGLE_BOT_QQ]
    ws_b = sockets[BOT_BETA_QQ]
    try:
        # Block char_alpha's dedicated botA mid-send and queue a second bubble behind it
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=931,
                char_id="char_alpha",
                char_name="星河",
                content="专号甲第一条",
                metadata={"burst_group_id": "burst_multibot_a", "burst_index": 0, "burst_total": 2},
            ),
        )
        await asyncio.wait_for(alpha_entered.wait(), timeout=2.0)

        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=932,
                char_id="char_alpha",
                char_name="星河",
                content="专号甲第二条",
                metadata={"burst_group_id": "burst_multibot_a", "burst_index": 1, "burst_total": 2},
            ),
        )

        # char_beta uses dedicated botB -> MUST NOT be blocked by botA!
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=933,
                char_id="char_beta",
                char_name="晴空",
                content="另一个专号立刻送达",
            ),
        )
        beta_entry = svc._outbound_delivery[933]
        if isinstance(beta_entry, asyncio.Future):
            assert await asyncio.wait_for(asyncio.shield(beta_entry), timeout=1.5) is True
        else:
            assert beta_entry is True
        assert not release_alpha.is_set()
        assert ws_b.texts_for_target(bot_b_target) == ["另一个专号立刻送达"]
        assert ws_a.texts_for_target(bot_a_target) == ["专号甲第一条"]

        release_alpha.set()
        await _drain_bg_tasks(svc)

        assert ws_a.max_in_flight_by_target[bot_a_target] == 1
        assert ws_a.texts_for_target(bot_a_target) == ["专号甲第一条", "专号甲第二条"]
        assert svc._enqueue_order_tail is None
        assert svc._outbound_target_queues == {}
        assert svc._outbound_target_workers == {}
    finally:
        await svc.aclose()
        await db.close()



# ---------------------------------------------------------------------------
# 11. Codex Round-3 R3-P1-3 regression: mid-resolve update_config caught by _routing_revision
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r3_p1_3_mid_resolve_update_config_restarts_under_routing_revision_and_never_leaks_old_owner(
    tmp_path: Path,
) -> None:
    old_owner = OWNER_QQ
    new_owner = "100002"
    third_owner = "100003"
    old_target = (SINGLE_BOT_QQ, "private", old_owner)
    new_target = (SINGLE_BOT_QQ, "private", new_owner)
    third_target = (SINGLE_BOT_QQ, "private", third_owner)

    db, svc, sockets = await _setup_bridge(tmp_path)
    ws = sockets[SINGLE_BOT_QQ]
    orig_load_enabled = svc._load_enabled_characters
    try:
        # 11A: _handle_ws_message_new experiences update_config(old -> new) right during _load_enabled_characters()
        mutated_msg = False

        async def _intercept_load_chars_msg() -> list[dict[str, Any]]:
            nonlocal mutated_msg
            chars = await orig_load_enabled()
            if not mutated_msg and svc._get_outbound_target_lock(*old_target).locked():
                mutated_msg = True
                await svc.update_config({"owner_qq_ids": [new_owner]})
            return chars

        svc._load_enabled_characters = _intercept_load_chars_msg  # type: ignore[method-assign]
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=941,
                char_id="char_alpha",
                char_name="星河",
                content="中途改主人也不泄露",
            )
        )
        assert mutated_msg is True
        assert svc._outbound_delivery[941] is True
        assert ws.texts_for_target(old_target) == []
        assert ws.texts_for_target(new_target) == ["【星河】中途改主人也不泄露"]
        assert svc._routing_revision >= 2
        assert svc._routing_mutations_inflight == 0

        # 11B: deliver_proactive experiences update_config(new -> third) right during _load_enabled_characters()
        mutated_pro = False

        async def _intercept_load_chars_pro() -> list[dict[str, Any]]:
            nonlocal mutated_pro
            chars = await orig_load_enabled()
            if not mutated_pro and svc._get_outbound_target_lock(*new_target).locked():
                mutated_pro = True
                await svc.update_config({"owner_qq_ids": [third_owner]})
            return chars

        svc._load_enabled_characters = _intercept_load_chars_pro  # type: ignore[method-assign]
        pro_res = await svc.deliver_proactive(
            record_id=94,
            character_id="char_beta",
            character_name="晴空",
            message_id=942,
            content="主动消息中途改主人也不泄露",
            room_key="phone:dm:char_beta",
        )
        assert mutated_pro is True
        assert pro_res["delivered"] is True
        assert svc._outbound_delivery[942] is True
        assert ws.texts_for_target(old_target) == []
        assert ws.texts_for_target(new_target) == ["【星河】中途改主人也不泄露"]
        assert ws.texts_for_target(third_target) == ["【晴空】主动消息中途改主人也不泄露"]
        assert svc._routing_mutations_inflight == 0
    finally:
        svc._load_enabled_characters = orig_load_enabled  # type: ignore[method-assign]
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 12. Codex Round-3 P2-2 regression: migrated item enqueues at destination FIFO tail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r3_target_migration_enqueues_at_destination_fifo_tail_without_cutting_in_line(
    tmp_path: Path,
) -> None:
    target_x = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    new_owner = "100002"
    target_y = (SINGLE_BOT_QQ, "private", new_owner)

    x1_entered = asyncio.Event()
    release_x1 = asyncio.Event()
    y1_entered = asyncio.Event()
    release_y1 = asyncio.Event()
    seen_x = 0
    seen_y = 0

    async def gate_x1_and_y1(
        frame: dict[str, Any],
        target_key: tuple[str, str, str],
        call_index: int,
    ) -> bool:
        nonlocal seen_x, seen_y
        if target_key == target_x:
            seen_x += 1
            if seen_x == 1:
                x1_entered.set()
                await asyncio.wait_for(release_x1.wait(), timeout=3.0)
        elif target_key == target_y:
            seen_y += 1
            if seen_y == 1:
                y1_entered.set()
                await asyncio.wait_for(release_y1.wait(), timeout=3.0)
        return False

    db, svc, sockets = await _setup_bridge(
        tmp_path,
        bot_specs=[(SINGLE_BOT_QQ, gate_x1_and_y1)],
    )
    ws = sockets[SINGLE_BOT_QQ]
    try:
        # Step 1: X1 pauses mid-send on target_x; X2 queues behind X1 in target_x FIFO
        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=951,
                char_id="char_alpha",
                char_name="星河",
                content="旧目标第一条",
            ),
        )
        await asyncio.wait_for(x1_entered.wait(), timeout=2.0)

        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=952,
                char_id="char_beta",
                char_name="晴空",
                content="从旧目标迁移过来",
            ),
        )
        await asyncio.sleep(0.03)

        # Step 2: Update routing to target_y; enqueue Y1 (paused) + Y2 (queued behind Y1 in target_y FIFO)
        await svc.update_config({"owner_qq_ids": [new_owner]})

        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=953,
                char_id="char_alpha",
                char_name="星河",
                content="新目标第一条",
                metadata={"burst_group_id": "burst_dest_y", "burst_index": 0, "burst_total": 2},
            ),
        )
        await asyncio.wait_for(y1_entered.wait(), timeout=2.0)

        await svc.on_ws_event(
            "message.new",
            _make_message_new_payload(
                message_id=954,
                char_id="char_alpha",
                char_name="星河",
                content="新目标第二条省前缀",
                metadata={"burst_group_id": "burst_dest_y", "burst_index": 1, "burst_total": 2},
            ),
        )
        await asyncio.sleep(0.03)

        # Step 3: Release X1 -> X2 re-resolves to target_y, exits X lock, and enqueues at TAIL of target_y FIFO!
        release_x1.set()
        await asyncio.sleep(0.06)

        # target_x worker has already drained cleanly without blocking on target_y; X2 did NOT cut ahead of Y1/Y2
        assert target_x not in svc._outbound_target_workers
        assert ws.texts_for_target(target_x) == ["【星河】旧目标第一条"]
        assert ws.texts_for_target(target_y) == ["【星河】新目标第一条"]

        # Step 4: Release Y1 -> target_y drains strictly Y1 -> Y2 (burst prefix omitted!) -> X2!
        release_y1.set()
        await _drain_bg_tasks(svc)

        assert ws.max_in_flight_by_target[target_y] == 1
        assert ws.texts_for_target(target_y) == [
            "【星河】新目标第一条",
            "新目标第二条省前缀",
            "【晴空】从旧目标迁移过来",
        ]
        assert svc._outbound_delivery[951] is True
        assert svc._outbound_delivery[952] is True
        assert svc._outbound_delivery[953] is True
        assert svc._outbound_delivery[954] is True
        assert svc._enqueue_order_tail is None
        assert svc._outbound_target_queues == {}
        assert svc._outbound_target_workers == {}
    finally:
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 13. Codex Round-4 R4-P1-1 regression: concurrent update_config / rotate_token no lost update
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r4_p1_1_concurrent_update_config_and_rotate_token_preserve_all_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    new_owner = "100002"
    old_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    new_target = (SINGLE_BOT_QQ, "private", new_owner)

    db, svc, sockets = await _setup_bridge(tmp_path)
    ws = sockets[SINGLE_BOT_QQ]
    orig_save = qq_service_mod.save_qq_bridge_config

    # Inject a deterministic yield before save so unprotected concurrent update_config calls would clobber each other
    async def _slow_save(db_arg: Database, secrets_arg: SecretManager, updates: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return await orig_save(db_arg, secrets_arg, updates)

    monkeypatch.setattr(qq_service_mod, "save_qq_bridge_config", _slow_save)
    try:
        await asyncio.gather(
            svc.update_config({"owner_qq_ids": [new_owner]}),
            svc.update_config({"send_images": False}),
        )

        cfg_after = await load_qq_bridge_config(db, svc.secrets, include_decrypted_token=False)
        assert cfg_after["owner_qq_ids"] == [new_owner]
        assert cfg_after["send_images"] is False

        # Subsequent outbound message must go exclusively to new_owner, never old_owner
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=961,
                char_id="char_alpha",
                char_name="星河",
                content="并发配置保存不丢主人",
            )
        )
        assert ws.texts_for_target(old_target) == []
        assert ws.texts_for_target(new_target) == ["【星河】并发配置保存不丢主人"]

        # Also verify concurrent update_config + rotate_token stay serialized cleanly
        await asyncio.gather(
            svc.update_config({"prefix_in_dm": True}),
            svc.rotate_token(),
        )
        cfg_final = await load_qq_bridge_config(db, svc.secrets, include_decrypted_token=False)
        assert cfg_final["owner_qq_ids"] == [new_owner]
        assert cfg_final["send_images"] is False
        assert cfg_final["prefix_in_dm"] is True
        assert cfg_final["has_access_token"] is True
        assert svc._routing_mutations_inflight == 0
        assert svc._routing_idle_event.is_set() is True
    finally:
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 14. Codex Round-4 R4-P1-2 regression: routing_mutation_guard fences DB disable before on_character_disabled
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r4_p1_2_routing_mutation_guard_blocks_stale_send_between_db_disable_and_callback(
    tmp_path: Path,
) -> None:
    import ast

    dm_target = (SINGLE_BOT_QQ, "private", OWNER_QQ)
    db, svc, sockets = await _setup_bridge(tmp_path)
    ws = sockets[SINGLE_BOT_QQ]
    orig_load_enabled = svc._load_enabled_characters

    load_entered = asyncio.Event()
    db_disabled_before_callback = asyncio.Event()
    allow_callback_finish = asyncio.Event()
    intercepted = False

    async def _intercept_stale_load() -> list[dict[str, Any]]:
        nonlocal intercepted
        chars = await orig_load_enabled()
        if not intercepted and svc._get_outbound_target_lock(*dm_target).locked():
            intercepted = True
            load_entered.set()
            # Resume with stale pre-disable char list AFTER DB wrote enabled=0 inside routing_mutation_guard
            # but BEFORE on_character_disabled() has even run!
            await asyncio.wait_for(db_disabled_before_callback.wait(), timeout=2.0)
        return chars

    async def _simulate_character_disable_endpoint() -> None:
        await asyncio.wait_for(load_entered.wait(), timeout=2.0)
        with svc.routing_mutation_guard():
            await db.execute_write("UPDATE characters SET enabled = 0 WHERE id = 'char_beta'")
            db_disabled_before_callback.set()
            # Hold inside routing_mutation_guard before invoking on_character_disabled()
            await asyncio.sleep(0.03)
            await svc.on_character_disabled("char_beta")
            allow_callback_finish.set()

    svc._load_enabled_characters = _intercept_stale_load  # type: ignore[method-assign]
    try:
        disable_task = asyncio.create_task(_simulate_character_disable_endpoint())
        await svc._handle_ws_message_new(
            _make_message_new_payload(
                message_id=971,
                char_id="char_beta",
                char_name="晴空",
                content="停用写库瞬间绝不应发出",
            )
        )
        await disable_task

        assert intercepted is True
        assert allow_callback_finish.is_set() is True
        assert ws.texts_for_target(dm_target) == []
        assert svc._outbound_delivery[971] is False
        assert svc._routing_mutations_inflight == 0
        assert svc._routing_idle_event.is_set() is True

        # Static verification that characters.py brackets BOTH enabled write endpoints with routing_mutation_guard
        chars_api_path = Path(__file__).resolve().parents[1] / "app" / "api" / "characters.py"
        chars_tree = ast.parse(chars_api_path.read_text(encoding="utf-8"))
        for fn_name in ("update_character", "set_character_enabled"):
            fn_node = next(
                n for n in chars_tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == fn_name
            )
            found_guard_wrapping_write = False
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.With):
                    header = ast.unparse(sub.items[0])
                    body_src = "\n".join(ast.unparse(stmt) for stmt in sub.body)
                    if (
                        ("routing_guard" in header or "_qq_bridge_routing_mutation_guard" in header)
                        and "write_transaction" in body_src
                        and "_apply_character_enabled_transition" in body_src
                    ):
                        found_guard_wrapping_write = True
                        break
            assert found_guard_wrapping_write is True, (
                f"{fn_name} in characters.py must bracket write_transaction and "
                "_apply_character_enabled_transition inside _qq_bridge_routing_mutation_guard"
            )
    finally:
        svc._load_enabled_characters = orig_load_enabled  # type: ignore[method-assign]
        await svc.aclose()
        await db.close()


# ---------------------------------------------------------------------------
# 15. Codex Round-4 R4-P1-3 regression: cancel after commit still revokes old OneBot sessions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r4_p1_3_cancel_after_config_or_token_commit_still_closes_old_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_save = qq_service_mod.save_qq_bridge_config
    orig_rotate = qq_service_mod.rotate_qq_bridge_token

    # 15A: update_config(access_token=...) cancelled right after save_qq_bridge_config commits
    db1, svc1, sockets1 = await _setup_bridge(
        tmp_path / "cancel_token_update",
        config_updates={"access_token": "qqb_initial_token_1111"},
    )
    ws1 = sockets1[SINGLE_BOT_QQ]
    task_ref_1: list[asyncio.Task[Any]] = []

    async def _save_then_cancel_1(
        db_arg: Database,
        secrets_arg: SecretManager,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        saved = await orig_save(db_arg, secrets_arg, updates)
        if task_ref_1:
            task_ref_1[0].cancel()
        return saved

    monkeypatch.setattr(qq_service_mod, "save_qq_bridge_config", _save_then_cancel_1)
    try:
        t1 = asyncio.create_task(svc1.update_config({"access_token": "qqb_updated_token_2222"}))
        task_ref_1.append(t1)
        with pytest.raises(asyncio.CancelledError):
            await t1

        assert ws1.closed is True
        assert svc1.hub.online_bot_qqs == []
        assert svc1._routing_mutations_inflight == 0
        assert svc1._routing_idle_event.is_set() is True
        assert svc1._config_write_lock.locked() is False
    finally:
        monkeypatch.setattr(qq_service_mod, "save_qq_bridge_config", orig_save)
        await svc1.aclose()
        await db1.close()

    # 15B: update_config(enabled=False) cancelled right after save_qq_bridge_config commits
    db2, svc2, sockets2 = await _setup_bridge(tmp_path / "cancel_disable_bridge")
    ws2 = sockets2[SINGLE_BOT_QQ]
    task_ref_2: list[asyncio.Task[Any]] = []

    async def _save_then_cancel_2(
        db_arg: Database,
        secrets_arg: SecretManager,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        saved = await orig_save(db_arg, secrets_arg, updates)
        if task_ref_2:
            task_ref_2[0].cancel()
        return saved

    monkeypatch.setattr(qq_service_mod, "save_qq_bridge_config", _save_then_cancel_2)
    try:
        t2 = asyncio.create_task(svc2.update_config({"enabled": False}))
        task_ref_2.append(t2)
        with pytest.raises(asyncio.CancelledError):
            await t2

        assert ws2.closed is True
        assert svc2.hub.online_bot_qqs == []
        assert svc2._routing_mutations_inflight == 0
        assert svc2._routing_idle_event.is_set() is True
        assert svc2._config_write_lock.locked() is False
    finally:
        monkeypatch.setattr(qq_service_mod, "save_qq_bridge_config", orig_save)
        await svc2.aclose()
        await db2.close()

    # 15C: rotate_token() cancelled right after rotate_qq_bridge_token commits
    db3, svc3, sockets3 = await _setup_bridge(tmp_path / "cancel_rotate_token")
    ws3 = sockets3[SINGLE_BOT_QQ]
    task_ref_3: list[asyncio.Task[Any]] = []

    async def _rotate_then_cancel_3(
        db_arg: Database,
        secrets_arg: SecretManager,
    ) -> dict[str, Any]:
        rotated = await orig_rotate(db_arg, secrets_arg)
        if task_ref_3:
            task_ref_3[0].cancel()
        return rotated

    monkeypatch.setattr(qq_service_mod, "rotate_qq_bridge_token", _rotate_then_cancel_3)
    try:
        t3 = asyncio.create_task(svc3.rotate_token())
        task_ref_3.append(t3)
        with pytest.raises(asyncio.CancelledError):
            await t3

        assert ws3.closed is True
        assert svc3.hub.online_bot_qqs == []
        assert svc3._routing_mutations_inflight == 0
        assert svc3._routing_idle_event.is_set() is True
        assert svc3._config_write_lock.locked() is False
    finally:
        monkeypatch.setattr(qq_service_mod, "rotate_qq_bridge_token", orig_rotate)
        await svc3.aclose()
        await db3.close()


# ---------------------------------------------------------------------------
# 16. Codex Round-5 R5-P1-1 & R5-P1-2 regressions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r5_p1_1_delete_character_uses_toggle_lock_and_routing_mutation_guard() -> None:
    """Verify delete_character brackets deletion with _get_char_toggle_lock, routing_mutation_guard, and QQ cleanup."""
    import ast

    chars_api_path = Path(__file__).resolve().parents[1] / "app" / "api" / "characters.py"
    source = chars_api_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    del_fn = next(
        (n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "delete_character"),
        None,
    )
    assert del_fn is not None
    fn_src = ast.get_source_segment(source, del_fn) or ""
    assert "_get_char_toggle_lock" in fn_src
    assert "_qq_bridge_routing_mutation_guard" in fn_src
    assert "on_character_disabled" in fn_src
    assert fn_src.index("_qq_bridge_routing_mutation_guard") < fn_src.index("write_transaction")


@pytest.mark.asyncio
async def test_r5_p1_2_post_commit_read_failure_fails_closed_and_revokes_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a post-commit DB read fails during a security-sensitive token/disable write, old sessions still close."""
    import sqlite3

    db, svc, sockets = await _setup_bridge(tmp_path)
    ws = sockets[SINGLE_BOT_QQ]
    orig_load = qq_service_mod.load_qq_bridge_config
    load_calls = 0

    async def _fail_second_load(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal load_calls
        load_calls += 1
        if load_calls == 2:
            raise sqlite3.OperationalError("simulated transient read failure after commit")
        return await orig_load(*args, **kwargs)

    monkeypatch.setattr(qq_service_mod, "load_qq_bridge_config", _fail_second_load)
    try:
        with pytest.raises(sqlite3.OperationalError):
            await svc.update_config({"access_token": "new-secret-token-after-err"})

        # Fail-closed revocation MUST have disconnected the old OneBot session immediately
        assert ws.closed is True
        assert svc.hub.online_bot_qqs == []
        assert svc._routing_mutations_inflight == 0
        assert svc._routing_idle_event.is_set() is True
        assert svc._config_write_lock.locked() is False
    finally:
        monkeypatch.setattr(qq_service_mod, "load_qq_bridge_config", orig_load)
        await svc.aclose()
        await db.close()
