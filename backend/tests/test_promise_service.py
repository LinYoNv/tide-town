"""Unit and concurrency tests for app.world.promise_service."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from app.db.database import Database
from app.db.migrations import run_migrations
from app.world.promise_service import (
    MAX_PENDING_PER_CHAR,
    MAX_STORED_PROMISES,
    PROMISE_EXPIRE_GRACE_MINUTES,
    PROMISE_MAX_ATTEMPTS,
    PROMISE_RETRY_COOLDOWN_MINUTES,
    PROMISE_SUPERSEDE_WINDOW_MINUTES,
    USER_PROMISES_CONFIG_KEY,
    VALID_PROMISE_STATUSES,
    cancel_user_promise_in_conn,
    expire_stale_user_promises,
    extract_fallback_promises_from_revisions,
    get_user_promise,
    get_user_promise_in_conn,
    has_user_promise_cancel_cue,
    has_user_promise_notify_cue,
    has_user_promise_reschedule_cue,
    list_due_user_promises,
    list_pending_user_promises,
    mark_user_promise_delivered_in_conn,
    normalize_promise_item,
    read_user_promises_in_conn,
    sanitize_promise_error_code,
    update_user_promise_status,
    upsert_user_promises,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")


async def _make_db(tmp_path: Path, name: str = "promise_test.db") -> Database:
    db = Database(tmp_path / name)
    await db.connect()
    await run_migrations(db)
    return db


def _make_normalized(
    *,
    character_id: str = "char_a",
    local_date: str = "2026-12-24",
    trigger_time: str = "18:30",
    purpose: str = "晚饭做好了叫用户下楼",
    target_room_id: str | None = "home_kitchen",
    now_utc: datetime | None = None,
    source_room_key: str = "phone:char_a",
    source_message_id: int | None = 100,
    reply_message_id: int | None = 101,
) -> dict:
    ref = now_utc or datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)  # 17:30 Shanghai
    item = normalize_promise_item(
        {
            "local_date": local_date,
            "trigger_time": trigger_time,
            "purpose": purpose,
            "target_room_id": target_room_id,
        },
        character_id=character_id,
        tz=SHANGHAI,
        now_utc=ref,
        source_room_key=source_room_key,
        source_message_id=source_message_id,
        reply_message_id=reply_message_id,
    )
    assert item is not None
    return item


# ---------------------------------------------------------------------------
# 1. Constants contract
# ---------------------------------------------------------------------------


def test_public_constants_contract() -> None:
    assert USER_PROMISES_CONFIG_KEY == "user_promises_v1"
    assert MAX_STORED_PROMISES == 100
    assert MAX_PENDING_PER_CHAR == 10
    assert PROMISE_EXPIRE_GRACE_MINUTES == 120
    assert PROMISE_RETRY_COOLDOWN_MINUTES == 3
    assert PROMISE_MAX_ATTEMPTS == 3
    assert PROMISE_SUPERSEDE_WINDOW_MINUTES == 15


# ---------------------------------------------------------------------------
# 2. 0ms heuristic: has_user_promise_notify_cue positives & negatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "user_text,reply_text",
    [
        ("叫我", ""),
        ("喊我", ""),
        ("提醒我", ""),
        ("通知我", ""),
        ("告诉我", ""),
        ("发消息叫我", ""),
        ("发消息给我", ""),
        ("发信息叫我", ""),
        ("做好了叫我", ""),
        ("煮好饭叫我", ""),
        ("煮好饭发消息叫我下楼", ""),
        ("弄好叫我", ""),
        ("到了叫我", ""),
        ("醒了叫我", ""),
        ("完事叫我", ""),
        ("记得叫", ""),
        ("别忘了叫", ""),
        ("别忘了叫我吃饭", ""),
        ("不要忘记提醒我吃药", ""),
        ("记得喊", ""),
        ("记得提醒", ""),
        ("喊我下楼", ""),
        ("叫我吃饭", ""),
        ("半小时后提醒我吃药", ""),
        ("明天七点叫醒我", ""),
        ("做好了告诉我一声", ""),
        ("晚饭好了，记得发个消息给我", ""),
        ("做好了能喊我一声吗？", ""),
        ("现在不用叫我，六点半做好饭再叫我", ""),
        ("我先上楼歇会儿，你慢慢做", "好呀，等晚饭做好了我发消息叫你下楼！"),
        ("你先忙吧", "嗯嗯，忙完我会提醒你的"),
        # P1#2 colloquial positives & reply_text channels
        ("做好了叫我吃", ""),
        ("热好了叫我喝", ""),
        ("泡好茶了叫我喝", ""),
        ("饭好了说一声", ""),
        ("做好了跟我说一声", ""),
        ("做好了给我说一声", ""),
        ("煮好了叫一声", ""),
        ("做好饭联系我", ""),
        ("做好了私聊我", ""),
        ("弄好饭了告诉我一下", ""),
        ("煮完饭记得喊我下楼", ""),
        ("等会做好饭发消息叫我", ""),
        ("你先弄吧", "好，做好了我发微信给你"),
        ("你先弄吧", "好，做好了我跟你说一声"),
        ("你先弄吧", "行，到了我发QQ叫你"),
        ("医生提醒我多喝水，你下午三点记得提醒我喝水", ""),
        ("等快递员到了通知我", ""),
        ("我跟他说了你9点提醒我", ""),
    ],
)
def test_notify_cue_positives(user_text: str, reply_text: str) -> None:
    assert has_user_promise_notify_cue(user_text, reply_text) is True


@pytest.mark.parametrize(
    "user_text,reply_text",
    [
        ("", ""),
        ("   ", "   "),
        ("不用叫我", ""),
        ("别叫我", ""),
        ("不用提醒我", ""),
        ("别发消息", ""),
        ("别给我发消息", ""),
        ("不要发信息叫我", ""),
        ("先别喊我，我自己下去", ""),
        ("不用你叫我", ""),
        ("千万别叫我吃饭", ""),
        ("不叫我", ""),
        ("不用叫我啦", "好的，那晚饭做好了我就不叫你了"),
        ("别叫我了", "好呀，等晚饭做好了我发消息叫你下楼！"),  # user explicit cancel overrides reply
        ("你叫我干嘛", ""),
        ("干嘛叫我", ""),
        ("谁叫我", ""),
        ("怎么叫我", ""),
        ("为什么叫我", ""),
        ("你叫我？", ""),
        ("你是不是叫我了？", ""),
        ("刚才叫我了吗", ""),
        ("你叫我小明就好", ""),
        ("以后叫我小A吧", ""),
        ("平时大家都叫我阿明", ""),
        ("叫我名字", ""),
        ("叫我一声哥哥", ""),
        ("叫我宝宝", ""),
        ("谢谢你提醒我", ""),
        ("还好你提醒我了", ""),
        ("告诉我你今天吃了什么", ""),
        ("快告诉我发生什么事了", ""),
        ("告诉我一个秘密", ""),
        ("老实告诉我", ""),
        ("记得叫外卖", ""),
        ("别忘了叫车", ""),
        ("记得提醒他带伞", ""),
        ("别忘了通知她开会", ""),
        ("记得叫你朋友来", ""),
        ("我等会叫你吃饭", ""),
        # P1#2 third-person subjects, word-boundary, negation modifiers, 一声 nicknames, compound cancel vs reply
        ("我妈叫我下楼拿快递", ""),
        ("领导叫我过去一下", ""),
        ("她叫我过去", ""),
        ("有人叫我", ""),
        ("他明天叫我吃饭", ""),
        ("老板下午叫我开会", ""),
        ("刚才他叫我吃饭了", ""),
        ("昨晚妈妈提醒我吃药了", ""),
        ("医生提醒我多喝水", ""),
        ("他告诉我明天放假", ""),
        ("我今天通知我妈了", ""),
        ("我没让你叫我", ""),
        ("我没让你提醒我", ""),
        ("叫我一声学长", ""),
        ("叫我一声好听的", ""),
        ("叫我一声宝贝", ""),
        ("我想听你叫我一声", ""),
        ("他叫我去的", ""),
        ("不要再给我发消息", "好呀，做好了我发消息叫你"),
        ("别再主动叫我了", "好呀，做好了我发消息叫你"),
        ("不要过来叫我", "好呀，做好了我发微信给你"),
        ("我没让你叫我", "好的，做好了我跟你说一声"),
        ("别跟我说一声", ""),
        ("随便说一声", ""),
        ("叫我吃货", ""),
        # P1-06 third-person + time/causative phrases & P1-H Round 3 counterexamples
        ("他9点提醒我吃药", ""),
        ("我同学九点提醒我上课", ""),
        ("让他9点叫我起床", ""),
        ("我没说让你提醒我吃药", ""),
        ("我没说让你提醒我吃药", "好呀，到时候我提醒你"),
        ("我没说过不用叫我", ""),
        ("他刚刚说做好饭会叫我", ""),
        ("他刚刚说做好饭会叫我", "好呀，做好饭了我发消息叫你"),
        ("小王明天会提醒我吃药", ""),
        ("小王明天会提醒我吃药", "好，明天我提醒你吃药"),
        ("他说，不用提醒我了", ""),
        ("他说，做好了会叫我", ""),
        ("张三说不用提醒我了", ""),
        ("提醒我的事算了", ""),
        ("叫我的事算了", ""),
        ("提醒的事算了", ""),
        ("取消提醒我吃药", ""),
        ("今天天气真好，一起看剧吧", "好呀，我也想看"),
    ],
)
def test_notify_cue_negatives(user_text: str, reply_text: str) -> None:
    assert has_user_promise_notify_cue(user_text, reply_text) is False


@pytest.mark.parametrize(
    "user_text",
    [
        "不用叫我",
        "晚饭不用叫我了",
        "别叫我",
        "别再主动叫我了",
        "不要过来叫我",
        "不要再给我发消息",
        "别发消息给我",
        "不用提醒我了",
        "不要提醒我吃药了",
        "取消提醒",
        "取消刚才那个提醒吧",
        "把刚才的提醒取消吧",
        "约定取消掉",
        "我没让你叫我",
        "不用叫了",
        # P1-E topic-bearing cancellation & affair dismissal
        "取消吃药的提醒",
        "取消开会提醒",
        "取消晚饭那个提醒",
        "提醒我的事算了",
        "叫我的事算了",
        "提醒的事算了",
        "取消提醒我吃药",
    ],
)
def test_cancel_cue_positives(user_text: str) -> None:
    assert has_user_promise_cancel_cue(user_text) is True


@pytest.mark.parametrize(
    "user_text",
    [
        "",
        "   ",
        "做好了叫我",
        "别忘了叫我",
        "不要忘记提醒我",
        "别忘了发消息叫我",
        "别叫我全名",
        "别叫我宝宝了",
        "不要叫我小明",
        "不用通知我妈了",
        # P1-06 & P1-H anti-cancel / meta-negation / third-person / comma reported speech
        "别取消提醒",
        "别取消吃药的提醒",
        "不要取消之前的提醒",
        "我没有说不用提醒我了",
        "我没说过不用叫我",
        "他不用提醒我了",
        "我妈说不用叫我了",
        "他说，不用提醒我了",
        "张三说不用提醒我了",
        "不用发消息叫我妈了",
        "今天天气真好",
    ],
)
def test_cancel_cue_negatives(user_text: str) -> None:
    assert has_user_promise_cancel_cue(user_text) is False


@pytest.mark.parametrize(
    "user_text,reply_text",
    [
        ("改到9点再叫我", ""),
        ("推迟半小时提醒我", ""),
        ("把提醒改到晚上九点", ""),
        ("那个提醒延后20分钟吧", ""),
        ("提前十分钟喊我下楼", ""),
        ("改成20点发消息叫我", ""),
        # P1-E relative shift expressions
        ("把之前那个提醒往后挪一挪", ""),
        ("往后推一下提醒", ""),
        ("晚点再提醒我", ""),
        ("改一下提醒时间", ""),
        ("先忙吧", "好呀，我把提醒改到9点再叫你"),
    ],
)
def test_reschedule_cue_positives(user_text: str, reply_text: str) -> None:
    assert has_user_promise_reschedule_cue(user_text, reply_text) is True


@pytest.mark.parametrize(
    "user_text,reply_text",
    [
        ("", ""),
        ("今天天气真好", ""),
        ("9点叫我吃饭", ""),
        ("别推迟提醒", ""),
        ("不要把提醒改到9点", ""),
        ("老板把会议推迟到下午了", ""),
        ("他改到9点开会了", ""),
        ("不用叫我了", "好呀，我把提醒改到9点再叫你"),
    ],
)
def test_reschedule_cue_negatives(user_text: str, reply_text: str) -> None:
    assert has_user_promise_reschedule_cue(user_text, reply_text) is False


# ---------------------------------------------------------------------------
# 3. Fallback extraction from revisions (60m rollover, cross-day, contiguous)
# ---------------------------------------------------------------------------


def test_extract_fallback_real_case_and_contiguous_dedupe() -> None:
    now_utc = datetime(2026, 12, 24, 9, 45, tzinfo=timezone.utc)  # 17:45 Shanghai
    revisions = [
        {
            "local_date": "2026-12-24",
            "hour": 17,
            "start_minute": 30,
            "duration_minutes": 30,
            "room_id": "home_kitchen",
            "activity": "准备晚餐",
            "detail_note": "开始做晚饭，做好后准备叫用户",
        },
        {
            "local_date": "2026-12-24",
            "hour": 18,
            "start_minute": 0,
            "duration_minutes": 30,
            "room_id": "home_kitchen",
            "activity": "完成晚餐烹制",
            "detail_note": "完成晚餐烹制并准备发消息叫用户下楼",
        },
    ]

    extracted = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="煮好饭叫我下楼",
        reply_text="好呀，做好了我发消息叫你",
        applied_revisions=revisions,
        tz=SHANGHAI,
        now_utc=now_utc,
        source_room_key="phone:char_a",
        source_message_id=501,
        reply_message_id=502,
    )

    assert len(extracted) == 1
    p = extracted[0]
    assert p["id"].startswith("prm_")
    assert p["character_id"] == "char_a"
    assert p["local_date"] == "2026-12-24"
    assert p["trigger_local_time"] == "18:30"
    assert p["trigger_at_utc"] == "2026-12-24T10:30:00.000000Z"
    assert p["purpose"] == "完成晚餐烹制并准备发消息叫用户下楼"
    assert p["target_room_id"] == "home_kitchen"
    assert p["source_room_key"] == "phone:char_a"
    assert p["source_message_id"] == 501
    assert p["reply_message_id"] == 502
    assert p["status"] == "pending"
    assert p["attempts"] == 0


def test_extract_fallback_60m_cross_hour_and_cross_day_rollover() -> None:
    # Case A: 18:00 + 60m -> 19:00 same day; 18:45 + 30m -> 19:15 same day
    now_evening = datetime(2026, 12, 24, 9, 50, tzinfo=timezone.utc)  # 17:50 Shanghai
    res_hour = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="做好了叫我",
        reply_text="好的",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 0,
                "duration_minutes": 60,
                "room_id": "home_kitchen",
                "activity": "炖汤并提醒用户",
                "detail_note": "",
            }
        ],
        tz=SHANGHAI,
        now_utc=now_evening,
    )
    assert len(res_hour) == 1
    assert res_hour[0]["local_date"] == "2026-12-24"
    assert res_hour[0]["trigger_local_time"] == "19:00"
    assert res_hour[0]["trigger_at_utc"] == "2026-12-24T11:00:00.000000Z"

    # Case B: 23:30 + 30m -> next day 00:00
    now_late = datetime(2026, 12, 24, 15, 20, tzinfo=timezone.utc)  # 23:20 Shanghai
    res_midnight = extract_fallback_promises_from_revisions(
        character_id="char_b",
        user_text="宵夜煮好发消息叫我",
        reply_text="嗯，煮好就喊你",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 23,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "煮宵夜",
                "detail_note": "宵夜出锅后发消息通知用户下来吃",
            }
        ],
        tz=SHANGHAI,
        now_utc=now_late,
    )
    assert len(res_midnight) == 1
    assert res_midnight[0]["local_date"] == "2026-12-25"
    assert res_midnight[0]["trigger_local_time"] == "00:00"
    assert res_midnight[0]["trigger_at_utc"] == "2026-12-24T16:00:00.000000Z"

    # Case C: Year rollover 2026-12-31 23:45 + 30m -> 2027-01-01 00:15
    now_nye = datetime(2026, 12, 31, 15, 30, tzinfo=timezone.utc)  # 23:30 Shanghai
    res_nye = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="跨完年记得提醒我",
        reply_text="好呀",
        applied_revisions=[
            {
                "local_date": "2026-12-31",
                "hour": 23,
                "start_minute": 45,
                "duration_minutes": 30,
                "room_id": "home_living",
                "activity": "倒数跨年",
                "detail_note": "跨年结束发消息提醒用户看烟花",
            }
        ],
        tz=SHANGHAI,
        now_utc=now_nye,
    )
    assert len(res_nye) == 1
    assert res_nye[0]["local_date"] == "2027-01-01"
    assert res_nye[0]["trigger_local_time"] == "00:15"
    assert res_nye[0]["trigger_at_utc"] == "2026-12-31T16:15:00.000000Z"


def test_extract_fallback_skips_when_no_cue_or_past_slot() -> None:
    now_utc = datetime(2026, 12, 24, 10, 35, tzinfo=timezone.utc)  # 18:35 Shanghai
    # Past slot ended at 18:30 (5 minutes ago > 60s grace) -> skipped
    res_past = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="煮好饭叫我",
        reply_text="好",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "做晚饭",
                "detail_note": "完成晚餐并准备发消息叫用户下楼",
            }
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert res_past == []

    # User explicitly negated ("不用叫我") -> skipped even if revision mentions 叫用户
    res_neg = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="不用叫我，我自己看时间",
        reply_text="好的",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 19,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "做晚饭",
                "detail_note": "完成晚餐并准备叫用户",
            }
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert res_neg == []

    # Negated detail_note ("不叫用户") -> skipped
    res_note_neg = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="好了叫我",
        reply_text="好的",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 19,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "做晚饭",
                "detail_note": "独自做饭不叫用户",
            }
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert res_note_neg == []


def test_extract_fallback_same_room_extension_user_name_bool_and_roommate_guard() -> None:
    now_utc = datetime(2026, 12, 24, 9, 25, tzinfo=timezone.utc)  # 17:25 Shanghai

    # 1) Head slot has fulfillment note, immediately contiguous same-room follow-up slot does NOT ->
    #    extends trigger time to end of the contiguous same-room run (18:30), stops at room change (home_living).
    res_ext = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="煮好饭叫我下楼",
        reply_text="好呀",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 17,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "准备晚餐",
                "detail_note": "准备晚餐，做好后发消息叫用户下楼",
            },
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "大火收汁装盘",
                "detail_note": "大火收汁装盘",
            },
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_living",
                "activity": "客厅吃晚饭",
                "detail_note": "一起吃晚饭",
            },
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert len(res_ext) == 1
    assert res_ext[0]["trigger_local_time"] == "18:30"
    assert res_ext[0]["target_room_id"] == "home_kitchen"

    # 2) Custom user_name matching & WeChat/QQ messaging cues
    res_named = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="煮好叫我",
        reply_text="好的",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "炖汤",
                "detail_note": "汤炖好后发微信叫阿明下楼",
            }
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
        user_name="阿明",
    )
    assert len(res_named) == 1
    assert res_named[0]["trigger_local_time"] == "18:30"

    # 3) Non-user targets & third-party agent ("明天由同事提醒用户吃药") MUST be rejected
    for non_user_note in [
        "在客厅喊她一起看电视",
        "发消息叫她吃饭",
        "主动提醒同事开会",
        "稍后发消息通知室友",
        "给阿明准备午餐",
        "明天由同事提醒用户吃药",
        "请室友叫用户起床",
    ]:
        res_peer = extract_fallback_promises_from_revisions(
            character_id="char_a",
            user_text="好了叫我",
            reply_text="好",
            applied_revisions=[
                {
                    "local_date": "2026-12-24",
                    "hour": 18,
                    "start_minute": 0,
                    "duration_minutes": 30,
                    "room_id": "home_living",
                    "activity": "日常安排",
                    "detail_note": non_user_note,
                }
            ],
            tz=SHANGHAI,
            now_utc=now_utc,
            user_name="阿明",
        )
        assert res_peer == [], f"Unexpected fallback match for {non_user_note!r}"

    # P1-H: Third-person / meta-negation in user_text blocks fallback even if reply_text echoes notify
    for blocked_user_text in [
        "我没说让你提醒我吃药",
        "他刚刚说做好饭会叫我",
        "小王明天会提醒我吃药",
        "提醒我的事算了",
    ]:
        res_blocked_ut = extract_fallback_promises_from_revisions(
            character_id="char_a",
            user_text=blocked_user_text,
            reply_text="好呀，做好饭我发消息叫你下楼",
            applied_revisions=[
                {
                    "local_date": "2026-12-24",
                    "hour": 18,
                    "start_minute": 0,
                    "duration_minutes": 30,
                    "room_id": "home_kitchen",
                    "activity": "做晚饭",
                    "detail_note": "完成晚餐并准备发消息叫用户下楼",
                }
            ],
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert res_blocked_ut == [], f"Fallback should be blocked for user_text={blocked_user_text!r}"

    # P1-I: Same-room unmatched follow-up of a DIFFERENT activity (cooking -> meeting) MUST NOT extend trigger!
    res_cook_then_meet = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="晚饭做好了叫我",
        reply_text="好呀",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "做晚饭",
                "detail_note": "完成晚餐烹制并准备发消息叫用户下楼",
            },
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "线上开会",
                "detail_note": "参加项目组会议",
            },
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert len(res_cook_then_meet) == 1
    assert res_cook_then_meet[0]["trigger_local_time"] == "18:30"

    # 4) P1-07: Contiguous different-room / different-topic slots MUST produce 2 independent reminders
    res_two_rooms = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="汤好了叫我，开会前也提醒我",
        reply_text="好呀",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "炖汤",
                "detail_note": "汤好了叫用户喝汤",
            },
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_study",
                "activity": "准备开会",
                "detail_note": "开会前提醒用户开会",
            },
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert len(res_two_rooms) == 2
    assert [(p["trigger_local_time"], p["target_room_id"]) for p in res_two_rooms] == [
        ("18:30", "home_kitchen"),
        ("19:00", "home_study"),
    ]

    # Even in the SAME room, two consecutive matched slots with DIFFERENT topics stay independent
    res_same_room_diff_topic = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="汤好了叫我，记得提醒我吃药",
        reply_text="好呀",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 0,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "炖汤",
                "detail_note": "汤好了叫用户喝汤",
            },
            {
                "local_date": "2026-12-24",
                "hour": 18,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "备药",
                "detail_note": "准备提醒用户吃药",
            },
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert len(res_same_room_diff_topic) == 2
    assert [p["trigger_local_time"] for p in res_same_room_diff_topic] == ["18:30", "19:00"]

    # 5) Boolean values in hour/start_minute/duration_minutes are strictly rejected
    res_bool = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="好了叫我",
        reply_text="好",
        applied_revisions=[
            {
                "local_date": "2026-12-24",
                "hour": True,
                "start_minute": False,
                "duration_minutes": True,
                "room_id": "home_kitchen",
                "activity": "做饭",
                "detail_note": "发消息叫用户",
            }
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert res_bool == []


# ---------------------------------------------------------------------------
# 4. normalize_promise_item validation
# ---------------------------------------------------------------------------


def test_normalize_promise_item_validation_and_bounds() -> None:
    now_utc = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)  # 18:00 Shanghai

    # Valid with default local_date, truncation to 120 chars, valid_room_ids filtering
    long_purpose = "  提醒用户\n\t喝温水  " + ("啊" * 150)
    ok = normalize_promise_item(
        {
            "trigger_time": "18:15",
            "purpose": long_purpose,
            "target_room_id": "home_living",
        },
        character_id="char_a",
        tz=SHANGHAI,
        now_utc=now_utc,
        valid_room_ids={"home_living", "home_kitchen"},
    )
    assert ok is not None
    assert ok["local_date"] == "2026-12-24"
    assert ok["trigger_local_time"] == "18:15"
    assert ok["trigger_at_utc"] == "2026-12-24T10:15:00.000000Z"
    assert len(ok["purpose"]) <= 120
    assert "\n" not in ok["purpose"]
    assert ok["target_room_id"] == "home_living"
    assert ok["status"] == "pending"
    assert ok["attempts"] == 0
    assert ok["last_attempt_at"] is None
    assert ok["last_error"] is None
    assert ok["delivered_message_id"] is None

    # Unknown room cleared to None when valid_room_ids is given
    bad_room = normalize_promise_item(
        {"trigger_time": "18:15", "purpose": "叫我下楼", "target_room_id": "nonexistent_room"},
        character_id="char_a",
        tz=SHANGHAI,
        now_utc=now_utc,
        valid_room_ids={"home_living"},
    )
    assert bad_room is not None
    assert bad_room["target_room_id"] is None

    # Past within 2 min (17:58 -> -120s) allowed; past > 2 min (17:57 -> -180s) rejected
    assert (
        normalize_promise_item(
            {"trigger_time": "17:58", "purpose": "叫我"},
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        is not None
    )
    assert (
        normalize_promise_item(
            {"trigger_time": "17:57", "purpose": "叫我"},
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        is None
    )

    # Beyond 72h rejected; within 72h allowed
    assert (
        normalize_promise_item(
            {"local_date": "2026-12-27", "trigger_time": "18:00", "purpose": "72h边界"},
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        is not None
    )
    assert (
        normalize_promise_item(
            {"local_date": "2026-12-27", "trigger_time": "18:01", "purpose": "超过72h"},
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        is None
    )

    # Invalid times, dates, and empty purpose rejected
    for bad_raw in [
        {"trigger_time": "24:00", "purpose": "x"},
        {"trigger_time": "23:60", "purpose": "x"},
        {"trigger_time": "-01:00", "purpose": "x"},
        {"trigger_time": "18:5", "purpose": "x"},
        {"trigger_time": "invalid", "purpose": "x"},
        {"local_date": "2026-02-30", "trigger_time": "18:30", "purpose": "x"},
        {"local_date": "tomorrow", "trigger_time": "18:30", "purpose": "x"},
        {"trigger_time": "18:30", "purpose": "   "},
    ]:
        assert (
            normalize_promise_item(bad_raw, character_id="char_a", tz=SHANGHAI, now_utc=now_utc)
            is None
        )


# ---------------------------------------------------------------------------
# 5. Persistence: supersede (+/-15m & same source_message_id), cancel, caps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upsert_supersede_window_and_same_message_id(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        p1 = _make_normalized(trigger_time="18:30", purpose="18:30叫我吃饭", now_utc=t0, source_message_id=10)
        saved1 = await upsert_user_promises(db, character_id="char_a", new_promises=[p1], now_utc=t0)
        assert len(saved1) == 1

        # Insert a second promise 15 min later (18:45) -> supersedes p1!
        p2 = _make_normalized(trigger_time="18:45", purpose="改到18:45叫我吃饭", now_utc=t0, source_message_id=11)
        saved2 = await upsert_user_promises(db, character_id="char_a", new_promises=[p2], now_utc=t0)
        assert len(saved2) == 1

        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [p["id"] for p in pending] == [saved2[0]["id"]]

        # Verify raw DB row recorded p1 as superseded
        stored = await db.get_config(USER_PROMISES_CONFIG_KEY)
        by_id = {x["id"]: x for x in stored}
        assert by_id[saved1[0]["id"]]["status"] == "superseded"
        assert by_id[saved2[0]["id"]]["status"] == "pending"

        # Insert a third promise >15m away (20:00) from DIFFERENT message -> BOTH pending
        p3 = _make_normalized(trigger_time="20:00", purpose="20:00提醒吃药", now_utc=t0, source_message_id=12)
        saved3 = await upsert_user_promises(db, character_id="char_a", new_promises=[p3], now_utc=t0)
        assert len(saved3) == 1
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [p["trigger_local_time"] for p in pending] == ["18:45", "20:00"]

        # Re-upsert with SAME source_message_id=12 at 21:30 -> supersedes p3 (even though >15m apart)
        p4 = _make_normalized(trigger_time="21:30", purpose="改到21:30提醒吃药", now_utc=t0, source_message_id=12)
        saved4 = await upsert_user_promises(db, character_id="char_a", new_promises=[p4], now_utc=t0)
        assert len(saved4) == 1
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert [p["trigger_local_time"] for p in pending] == ["18:45", "21:30"]
        stored = await db.get_config(USER_PROMISES_CONFIG_KEY)
        assert {x["id"]: x["status"] for x in stored}[saved3[0]["id"]] == "superseded"

        # Different character (char_b) at exact same 18:45 is NOT affected
        pb = _make_normalized(
            character_id="char_b", trigger_time="18:45", purpose="char_b叫吃饭", now_utc=t0, source_message_id=20
        )
        await upsert_user_promises(db, character_id="char_b", new_promises=[pb], now_utc=t0)
        assert len(await list_pending_user_promises(db, character_id="char_a")) == 2
        assert len(await list_pending_user_promises(db, character_id="char_b")) == 1

        # Single message producing 2 distinct promises (>15m apart) in one batch keeps BOTH
        pm1 = _make_normalized(
            character_id="char_b", trigger_time="20:00", purpose="20:00提醒喝水", now_utc=t0, source_message_id=30
        )
        pm2 = _make_normalized(
            character_id="char_b", trigger_time="22:00", purpose="22:00提醒睡觉", now_utc=t0, source_message_id=30
        )
        saved_multi = await upsert_user_promises(
            db, character_id="char_b", new_promises=[pm1, pm2], now_utc=t0
        )
        assert len(saved_multi) == 2
        assert [p["trigger_local_time"] for p in await list_pending_user_promises(db, character_id="char_b")] == [
            "18:45",
            "20:00",
            "22:00",
        ]

        # Same-batch closely spaced promises (<=15m apart, e.g. 19:00 & 19:10) are NOT self-superseded
        pc1 = _make_normalized(
            character_id="char_c", trigger_time="19:00", purpose="19:00关火", now_utc=t0, source_message_id=40
        )
        pc2 = _make_normalized(
            character_id="char_c", trigger_time="19:10", purpose="19:10吃药", now_utc=t0, source_message_id=40
        )
        saved_close = await upsert_user_promises(
            db, character_id="char_c", new_promises=[pc1, pc2], now_utc=t0
        )
        assert len(saved_close) == 2
        assert [p["trigger_local_time"] for p in await list_pending_user_promises(db, character_id="char_c")] == [
            "19:00",
            "19:10",
        ]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_cancel_existing_only_affects_target_character(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        pa1 = _make_normalized(character_id="char_a", trigger_time="18:30", purpose="a1", now_utc=t0, source_message_id=1)
        pa2 = _make_normalized(character_id="char_a", trigger_time="20:00", purpose="a2", now_utc=t0, source_message_id=2)
        pb1 = _make_normalized(character_id="char_b", trigger_time="18:30", purpose="b1", now_utc=t0, source_message_id=3)
        await upsert_user_promises(db, character_id="char_a", new_promises=[pa1, pa2], now_utc=t0)
        await upsert_user_promises(db, character_id="char_b", new_promises=[pb1], now_utc=t0)

        cancelled_ret = await upsert_user_promises(
            db, character_id="char_a", new_promises=[], cancel_existing=True, now_utc=t0 + timedelta(minutes=1)
        )
        assert cancelled_ret == []
        assert await list_pending_user_promises(db, character_id="char_a") == []
        assert len(await list_pending_user_promises(db, character_id="char_b")) == 1

        stored = await db.get_config(USER_PROMISES_CONFIG_KEY)
        a_statuses = {x["status"] for x in stored if x["character_id"] == "char_a"}
        assert a_statuses == {"cancelled_by_user"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_per_char_cap_and_total_cap_never_drops_unexpired_pending(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        base_now = datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)  # 09:00 Shanghai

        # 1) Insert MAX_PENDING_PER_CHAR + 2 promises for char_a spaced 1h apart
        created_ids: list[str] = []
        for idx in range(MAX_PENDING_PER_CHAR + 2):
            created_at = base_now + timedelta(seconds=idx)
            trigger_dt = base_now + timedelta(hours=idx + 1)
            trigger_local = trigger_dt.astimezone(SHANGHAI)
            p = _make_normalized(
                character_id="char_a",
                local_date=trigger_local.strftime("%Y-%m-%d"),
                trigger_time=trigger_local.strftime("%H:%M"),
                purpose=f"提醒 #{idx}",
                now_utc=created_at,
                source_message_id=1000 + idx,
            )
            saved = await upsert_user_promises(db, character_id="char_a", new_promises=[p], now_utc=created_at)
            assert len(saved) == 1
            created_ids.append(saved[0]["id"])

        pending_a = await list_pending_user_promises(db, character_id="char_a")
        assert len(pending_a) == MAX_PENDING_PER_CHAR
        # Earliest 2 created promises evicted; newest MAX_PENDING_PER_CHAR retained
        assert {p["id"] for p in pending_a} == set(created_ids[2:])

        # 2) Seed 98 recent terminal records + 1 stale (>48h) terminal record, then add 5 pending for char_b.
        #    Total would exceed MAX_STORED_PROMISES (100): >48h terminal & oldest recent terminals must be pruned,
        #    while ALL unexpired pending records (char_a + char_b) survive untouched.
        existing = await db.get_config(USER_PROMISES_CONFIG_KEY)
        now_t = base_now + timedelta(minutes=10)
        stale_terminal = {
            "id": "prm_old_terminal",
            "character_id": "char_z",
            "local_date": "2026-12-20",
            "trigger_local_time": "10:00",
            "trigger_at_utc": "2026-12-20T02:00:00.000000Z",
            "purpose": "两天前已完成",
            "status": "delivered",
            "attempts": 1,
            "created_at": (now_t - timedelta(hours=50)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "updated_at": (now_t - timedelta(hours=49)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        }
        recent_terminals = [
            {
                "id": f"prm_term_{i:03d}",
                "character_id": "char_z",
                "local_date": "2026-12-24",
                "trigger_local_time": "08:00",
                "trigger_at_utc": "2026-12-24T00:00:00.000000Z",
                "purpose": f"终态 {i}",
                "status": "delivered",
                "attempts": 1,
                "created_at": (now_t - timedelta(minutes=200 - i)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "updated_at": (now_t - timedelta(minutes=200 - i)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            }
            for i in range(98)
        ]
        await db.set_config(USER_PROMISES_CONFIG_KEY, [stale_terminal, *recent_terminals, *existing])

        b_promises = []
        for idx in range(5):
            tdt = now_t + timedelta(hours=idx + 1)
            tl = tdt.astimezone(SHANGHAI)
            b_promises.append(
                _make_normalized(
                    character_id="char_b",
                    local_date=tl.strftime("%Y-%m-%d"),
                    trigger_time=tl.strftime("%H:%M"),
                    purpose=f"b提醒 #{idx}",
                    now_utc=now_t,
                    source_message_id=2000 + idx,
                )
            )
        await upsert_user_promises(db, character_id="char_b", new_promises=b_promises, now_utc=now_t)

        stored_after = await db.get_config(USER_PROMISES_CONFIG_KEY)
        assert len(stored_after) == MAX_STORED_PROMISES
        stored_ids = {x["id"] for x in stored_after}
        assert "prm_old_terminal" not in stored_ids  # >48h terminal cleaned
        assert "prm_term_000" not in stored_ids  # oldest terminal trimmed first
        # Every single unexpired pending promise for char_a (10) and char_b (5) preserved!
        all_pending = await list_pending_user_promises(db)
        assert len(all_pending) == MAX_PENDING_PER_CHAR + 5
        assert {p["id"] for p in all_pending if p["character_id"] == "char_a"} == set(created_ids[2:])
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_unexpired_pending_never_dropped_even_over_total_cap(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        base_now = datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)
        # 11 characters * 10 unexpired pending each = 110 > MAX_STORED_PROMISES (100)
        for char_idx in range(11):
            cid = f"char_{char_idx:02d}"
            batch = []
            for slot_idx in range(MAX_PENDING_PER_CHAR):
                tdt = base_now + timedelta(hours=slot_idx + 1)
                tl = tdt.astimezone(SHANGHAI)
                batch.append(
                    _make_normalized(
                        character_id=cid,
                        local_date=tl.strftime("%Y-%m-%d"),
                        trigger_time=tl.strftime("%H:%M"),
                        purpose=f"{cid}-p{slot_idx}",
                        now_utc=base_now,
                        source_message_id=char_idx * 100 + slot_idx,
                    )
                )
            await upsert_user_promises(db, character_id=cid, new_promises=batch, now_utc=base_now)

        all_pending = await list_pending_user_promises(db)
        assert len(all_pending) == 11 * MAX_PENDING_PER_CHAR
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Due listing, retry cooldown, max attempts -> failed, expiry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_due_listing_retry_cooldown_and_max_attempts_failure(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)  # 17:30 Shanghai
        p_early = _make_normalized(trigger_time="18:00", purpose="18:00提醒", now_utc=t0, source_message_id=1)
        p_late = _make_normalized(trigger_time="18:30", purpose="18:30提醒", now_utc=t0, source_message_id=2)
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_late, p_early], now_utc=t0)

        # At 17:59 Shanghai -> nothing due
        assert (
            await list_due_user_promises(db, now_utc=datetime(2026, 12, 24, 9, 59, tzinfo=timezone.utc))
            == []
        )

        # At 18:30 Shanghai -> both due, strictly sorted by trigger_at_utc ASC
        t_due = datetime(2026, 12, 24, 10, 30, tzinfo=timezone.utc)
        due = await list_due_user_promises(db, now_utc=t_due)
        assert [p["purpose"] for p in due] == ["18:00提醒", "18:30提醒"]

        pid = due[0]["id"]

        # Attempt 1 fails -> attempts=1, stays pending, enters 3-min cooldown
        u1 = await update_user_promise_status(
            db, pid, increment_attempts=True, last_error="upstream_429", now_utc=t_due
        )
        assert u1 is not None
        assert u1["status"] == "pending"
        assert u1["attempts"] == 1
        assert u1["last_error"] == "upstream_429"

        # 2m59s later -> still in cooldown (skipped!)
        due_in_cooldown = await list_due_user_promises(db, now_utc=t_due + timedelta(seconds=179))
        assert [p["id"] for p in due_in_cooldown] == [due[1]["id"]]

        # Exactly 3m00s later -> cooldown elapsed, eligible again
        t_retry2 = t_due + timedelta(minutes=PROMISE_RETRY_COOLDOWN_MINUTES)
        due_after_cooldown = await list_due_user_promises(db, now_utc=t_retry2)
        assert [p["id"] for p in due_after_cooldown] == [pid, due[1]["id"]]

        # Attempt 2 fails -> still pending
        u2 = await update_user_promise_status(
            db, pid, increment_attempts=True, last_error="timeout", now_utc=t_retry2
        )
        assert u2 is not None and u2["status"] == "pending" and u2["attempts"] == 2

        # Attempt 3 fails without explicit terminal status -> auto-marked "failed"!
        t_retry3 = t_retry2 + timedelta(minutes=PROMISE_RETRY_COOLDOWN_MINUTES)
        u3 = await update_user_promise_status(
            db, pid, increment_attempts=True, last_error="timeout_3", now_utc=t_retry3
        )
        assert u3 is not None
        assert u3["attempts"] == PROMISE_MAX_ATTEMPTS
        assert u3["status"] == "failed"

        # No longer due or pending
        assert all(p["id"] != pid for p in await list_due_user_promises(db, now_utc=t_retry3 + timedelta(minutes=10)))
        assert all(p["id"] != pid for p in await list_pending_user_promises(db))

        # On another promise, 3rd attempt succeeding with explicit status="delivered" stays "delivered"!
        pid2 = due[1]["id"]
        await update_user_promise_status(db, pid2, increment_attempts=True, last_error="err1", now_utc=t_due)
        await update_user_promise_status(db, pid2, increment_attempts=True, last_error="err2", now_utc=t_retry2)
        u_ok = await update_user_promise_status(
            db,
            pid2,
            status="delivered",
            delivered_message_id=999,
            increment_attempts=True,
            now_utc=t_retry3,
        )
        assert u_ok is not None
        assert u_ok["status"] == "delivered"
        assert u_ok["attempts"] == 3
        assert u_ok["delivered_message_id"] == 999
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_update_status_terminal_cas_guard_and_validation(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        p = _make_normalized(trigger_time="18:30", purpose="CAS防覆写测试", now_utc=t0)
        saved = await upsert_user_promises(db, character_id="char_a", new_promises=[p], now_utc=t0)
        pid = saved[0]["id"]

        # Cancel concurrently while an in-flight delivery is running
        await upsert_user_promises(db, character_id="char_a", new_promises=[], cancel_existing=True, now_utc=t0)

        # In-flight attempts / delivered / resurrect-to-pending MUST all be rejected by default expected_status="pending"
        for i in range(3):
            res = await update_user_promise_status(
                db, pid, increment_attempts=True, last_error=f"err{i}", now_utc=t0 + timedelta(minutes=i + 1)
            )
            assert res is not None
            assert res["status"] == "cancelled_by_user"
            assert res["attempts"] == 0

        res_delivered = await update_user_promise_status(
            db, pid, status="delivered", delivered_message_id=777, now_utc=t0 + timedelta(minutes=5)
        )
        assert res_delivered is not None
        assert res_delivered["status"] == "cancelled_by_user"
        assert res_delivered["delivered_message_id"] is None

        res_revive = await update_user_promise_status(db, pid, status="pending", now_utc=t0 + timedelta(minutes=6))
        assert res_revive is not None
        assert res_revive["status"] == "cancelled_by_user"
        assert await list_pending_user_promises(db) == []

        # Explicit invalid status raises ValueError
        assert "cancelled_same_room" in VALID_PROMISE_STATUSES
        assert "cancelled_recalled" in VALID_PROMISE_STATUSES
        with pytest.raises(ValueError):
            await update_user_promise_status(db, pid, status="not_a_real_status", now_utc=t0)
        with pytest.raises(ValueError):
            await update_user_promise_status(db, pid, expected_status="not_a_real_status", now_utc=t0)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_expire_stale_user_promises_boundary(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        p_stale = _make_normalized(trigger_time="18:00", purpose="超时约定", now_utc=t0, source_message_id=1)
        p_fresh = _make_normalized(trigger_time="18:30", purpose="未超时约定", now_utc=t0, source_message_id=2)
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_stale, p_fresh], now_utc=t0)

        # Exactly 120 min after 18:00 Shanghai (20:00 Shanghai = 12:00 UTC): NOT expired yet (strict >)
        exact_boundary = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
        assert await expire_stale_user_promises(db, now_utc=exact_boundary) == []

        # 120 min + 1 sec after 18:00 Shanghai -> p_stale expires, p_fresh remains pending
        past_boundary = datetime(2026, 12, 24, 12, 0, 1, tzinfo=timezone.utc)
        expired = await expire_stale_user_promises(db, now_utc=past_boundary)
        assert len(expired) == 1
        assert expired[0]["id"] == p_stale["id"]
        assert expired[0]["status"] == "expired"

        remaining = await list_pending_user_promises(db)
        assert [p["id"] for p in remaining] == [p_fresh["id"]]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_expire_stale_skips_write_lock_when_idle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        p_fresh = _make_normalized(trigger_time="18:30", purpose="未超时", now_utc=t0)
        await upsert_user_promises(db, character_id="char_a", new_promises=[p_fresh], now_utc=t0)

        write_tx_calls = 0
        orig_write_tx = db.write_transaction

        def _counting_write_tx():
            nonlocal write_tx_calls
            write_tx_calls += 1
            return orig_write_tx()

        monkeypatch.setattr(db, "write_transaction", _counting_write_tx)

        # Idle check (not expired): 0 write transactions acquired!
        assert await expire_stale_user_promises(db, now_utc=datetime(2026, 12, 24, 11, 0, tzinfo=timezone.utc)) == []
        assert write_tx_calls == 0

        # Once genuinely stale (>120m past 18:30 Shanghai = 10:30 UTC): acquires 1 write transaction and expires
        expired = await expire_stale_user_promises(db, now_utc=datetime(2026, 12, 24, 12, 31, tzinfo=timezone.utc))
        assert len(expired) == 1
        assert write_tx_calls == 1

        # Subsequent idle tick: 0 additional write transactions!
        assert await expire_stale_user_promises(db, now_utc=datetime(2026, 12, 24, 13, 0, tzinfo=timezone.utc)) == []
        assert write_tx_calls == 1
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. Corrupt JSON resilience & high-concurrency atomic writes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_corrupt_json_recovery(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        # Inject raw malformed JSON directly into system_config
        await db.execute_write(
            "INSERT OR REPLACE INTO system_config (key, value_json, updated_at) VALUES (?, ?, ?)",
            (USER_PROMISES_CONFIG_KEY, "{not valid json!!!", "2026-12-24T00:00:00.000000Z"),
        )
        assert await list_pending_user_promises(db) == []
        assert await list_due_user_promises(db) == []
        assert await expire_stale_user_promises(db) == []
        assert await update_user_promise_status(db, "prm_missing", status="delivered") is None

        # Upsert recovers cleanly and persists valid JSON
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        p = _make_normalized(trigger_time="18:30", purpose="自愈测试", now_utc=t0)
        saved = await upsert_user_promises(db, character_id="char_a", new_promises=[p], now_utc=t0)
        assert len(saved) == 1
        assert len(await list_pending_user_promises(db)) == 1

        # Also tolerate wrong top-level JSON type (object instead of list)
        await db.execute_write(
            "INSERT OR REPLACE INTO system_config (key, value_json, updated_at) VALUES (?, ?, ?)",
            (USER_PROMISES_CONFIG_KEY, json.dumps({"unexpected": True}), "2026-12-24T00:00:00.000000Z"),
        )
        assert await list_pending_user_promises(db) == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_high_concurrency_atomic_writes_no_lost_updates(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        base_now = datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)  # 09:00 Shanghai

        # Launch 20 concurrent upserts across 4 characters (5 non-colliding promises each = 20 total)
        async def _worker(char_idx: int, slot_idx: int) -> dict:
            cid = f"char_{chr(ord('a') + char_idx)}"
            trigger_dt = base_now + timedelta(hours=slot_idx + 1)
            tl = trigger_dt.astimezone(SHANGHAI)
            item = _make_normalized(
                character_id=cid,
                local_date=tl.strftime("%Y-%m-%d"),
                trigger_time=tl.strftime("%H:%M"),
                purpose=f"{cid}-约定-{slot_idx}",
                now_utc=base_now,
                source_message_id=char_idx * 100 + slot_idx,
            )
            saved = await upsert_user_promises(db, character_id=cid, new_promises=[item], now_utc=base_now)
            assert len(saved) == 1
            return saved[0]

        tasks = [_worker(c, s) for c in range(4) for s in range(5)]
        results = await asyncio.gather(*tasks)
        assert len(results) == 20

        pending = await list_pending_user_promises(db)
        assert len(pending) == 20
        assert {p["id"] for p in pending} == {r["id"] for r in results}

        # Concurrently update 10 promises to delivered while inserting 4 new promises
        update_tasks = [
            update_user_promise_status(
                db,
                results[i]["id"],
                status="delivered",
                delivered_message_id=5000 + i,
                now_utc=base_now + timedelta(minutes=5),
            )
            for i in range(10)
        ]
        extra_insert_tasks = [_worker(c, 6) for c in range(4)]
        updated, inserted = await asyncio.gather(
            asyncio.gather(*update_tasks),
            asyncio.gather(*extra_insert_tasks),
        )
        assert all(u is not None and u["status"] == "delivered" for u in updated)
        assert len(inserted) == 4

        final_pending = await list_pending_user_promises(db)
        expected_pending_ids = {r["id"] for r in results[10:]} | {r["id"] for r in inserted}
        assert {p["id"] for p in final_pending} == expected_pending_ids
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 8. P0-01: In-transaction atomic primitives & zero-deadlock verification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_in_conn_atomic_primitives_and_zero_deadlock(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        p1 = _make_normalized(trigger_time="18:30", purpose="18:30叫用户吃饭", now_utc=t0, source_message_id=1)
        p2 = _make_normalized(trigger_time="20:00", purpose="20:00提醒吃药", now_utc=t0, source_message_id=2)
        saved = await upsert_user_promises(db, character_id="char_a", new_promises=[p1, p2], now_utc=t0)
        pid1, pid2 = saved[0]["id"], saved[1]["id"]

        # Read-only lookup via get_user_promise
        got1 = await get_user_promise(db, pid1)
        assert got1 is not None and got1["id"] == pid1
        assert await get_user_promise(db, "prm_nonexistent") is None

        # Inside caller-held write_transaction: read, get, deliver with updated_at CAS (zero deadlock!)
        async with db.write_transaction() as conn:
            all_rows = await read_user_promises_in_conn(conn)
            assert {r["id"] for r in all_rows} == {pid1, pid2}

            in_conn = await get_user_promise_in_conn(conn, pid1)
            assert in_conn is not None

            # Wrong expected_updated_at -> rejected without mutating
            ok_bad_ts, rec_bad_ts = await mark_user_promise_delivered_in_conn(
                conn,
                pid1,
                delivered_message_id=9001,
                now_iso="2026-12-24T10:30:05.000000Z",
                expected_status="pending",
                expected_updated_at="1999-01-01T00:00:00.000000Z",
            )
            assert ok_bad_ts is False
            assert rec_bad_ts is not None and rec_bad_ts["status"] == "pending"

            # Matching expected_status + expected_updated_at -> atomically marked delivered
            ok_deliver, rec_deliv = await mark_user_promise_delivered_in_conn(
                conn,
                pid1,
                delivered_message_id=9001,
                now_iso="2026-12-24T10:30:05.000000Z",
                expected_status="pending",
                expected_updated_at=in_conn["updated_at"],
            )
            assert ok_deliver is True
            assert rec_deliv is not None
            assert rec_deliv["status"] == "delivered"
            assert rec_deliv["delivered_message_id"] == 9001

            # Second deliver attempt fails CAS
            ok_again, rec_again = await mark_user_promise_delivered_in_conn(
                conn,
                pid1,
                delivered_message_id=9002,
                now_iso="2026-12-24T10:30:06.000000Z",
            )
            assert ok_again is False
            assert rec_again is not None and rec_again["delivered_message_id"] == 9001

            # cancel_user_promise_in_conn on p2 succeeds and rejects invalid/pending statuses
            with pytest.raises(ValueError):
                await cancel_user_promise_in_conn(
                    conn, pid2, status="pending", now_iso="2026-12-24T10:30:07.000000Z"
                )

            ok_cancel, rec_cancel = await cancel_user_promise_in_conn(
                conn,
                pid2,
                status="cancelled_recalled",
                now_iso="2026-12-24T10:30:07.000000Z",
            )
            assert ok_cancel is True
            assert rec_cancel is not None and rec_cancel["status"] == "cancelled_recalled"

            # Cancelling already-cancelled p2 fails CAS
            ok_cancel2, rec_cancel2 = await cancel_user_promise_in_conn(
                conn,
                pid2,
                status="cancelled_same_room",
                now_iso="2026-12-24T10:30:08.000000Z",
            )
            assert ok_cancel2 is False
            assert rec_cancel2 is not None and rec_cancel2["status"] == "cancelled_recalled"

        # Transaction rollback cleanly rolls back mark_user_promise_delivered_in_conn
        p3 = _make_normalized(trigger_time="21:00", purpose="21:00回滚验证", now_utc=t0, source_message_id=3)
        saved3 = await upsert_user_promises(db, character_id="char_a", new_promises=[p3], now_utc=t0)
        pid3 = saved3[0]["id"]
        with pytest.raises(RuntimeError, match="force_rollback"):
            async with db.write_transaction() as conn:
                ok_rb, _ = await mark_user_promise_delivered_in_conn(
                    conn, pid3, delivered_message_id=9999, now_iso="2026-12-24T13:00:00.000000Z"
                )
                assert ok_rb is True
                raise RuntimeError("force_rollback")
        still_pending = await get_user_promise(db, pid3)
        assert still_pending is not None and still_pending["status"] == "pending"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 9. P1-05: Targeted cancel, replaces_promise_id aliases & topic-aware supersede
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_targeted_cancel_replaces_id_and_topic_aware_supersede(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)  # 17:30 Shanghai

        # Verify replaces_promise_id + all 3 compatibility aliases in normalize_promise_item
        for alias_key in ("replaces_promise_id", "replace_promise_id", "supersedes_promise_id", "target_promise_id"):
            norm = normalize_promise_item(
                {"trigger_time": "19:00", "purpose": "改期测试", alias_key: "prm_old123"},
                character_id="char_a",
                tz=SHANGHAI,
                now_utc=t0,
            )
            assert norm is not None
            assert norm["replaces_promise_id"] == "prm_old123"

        # 1) ±15 min window with DIFFERENT topics (18:00 吃药 + 18:10 开会) MUST coexist!
        p_med = _make_normalized(trigger_time="18:00", purpose="18:00提醒吃药", now_utc=t0, source_message_id=101)
        p_meet = _make_normalized(trigger_time="18:10", purpose="18:10提醒开会", now_utc=t0, source_message_id=102)
        s_med = await upsert_user_promises(db, character_id="char_a", new_promises=[p_med], now_utc=t0)
        s_meet = await upsert_user_promises(db, character_id="char_a", new_promises=[p_meet], now_utc=t0)
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert {p["id"] for p in pending} == {s_med[0]["id"], s_meet[0]["id"]}

        # 2) Default allow_topic_reschedule=False: same-day same-domain independent reminders COEXIST!
        #    (e.g. 18:00 吃药 + 22:00 吃药; 18:00 项目组会议 + 21:00 家长会议)
        p_med_night = _make_normalized(trigger_time="22:00", purpose="22:00提醒吃药", now_utc=t0, source_message_id=1025)
        s_med_night = await upsert_user_promises(db, character_id="char_a", new_promises=[p_med_night], now_utc=t0)
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert {p["id"] for p in pending} == {s_med[0]["id"], s_meet[0]["id"], s_med_night[0]["id"]}

        # Same-day reschedule with allow_topic_reschedule=True supersedes matching meeting (18:10 -> 20:00),
        # while leaving both medicine reminders untouched.
        p_meet_late = _make_normalized(trigger_time="20:00", purpose="20:00提醒开会", now_utc=t0, source_message_id=103)
        s_meet_late = await upsert_user_promises(
            db, character_id="char_a", new_promises=[p_meet_late], allow_topic_reschedule=True, now_utc=t0
        )
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert {p["id"] for p in pending} == {s_med[0]["id"], s_med_night[0]["id"], s_meet_late[0]["id"]}
        old_meet = await get_user_promise(db, s_meet[0]["id"])
        assert old_meet is not None and old_meet["status"] == "superseded"

        # Distinct qualified meetings (参加项目组会议 vs 参加家长会议, 参加线上会议 vs 参加线下会议,
        # 服用降压药 vs 服用感冒药) coexist EVEN with allow_topic_reschedule=True, while rescheduling
        # 参加项目组会议 (18:30 -> 19:30) supersedes ONLY the matching 项目组会议!
        p_proj_meet = _make_normalized(
            character_id="char_c", trigger_time="18:30", purpose="提醒用户参加项目组会议", now_utc=t0, source_message_id=150
        )
        p_parent_meet = _make_normalized(
            character_id="char_c", trigger_time="21:00", purpose="提醒用户参加家长会议", now_utc=t0, source_message_id=151
        )
        s_proj = await upsert_user_promises(db, character_id="char_c", new_promises=[p_proj_meet], now_utc=t0)
        s_parent = await upsert_user_promises(
            db, character_id="char_c", new_promises=[p_parent_meet], allow_topic_reschedule=True, now_utc=t0
        )
        assert {p["id"] for p in await list_pending_user_promises(db, character_id="char_c")} == {
            s_proj[0]["id"],
            s_parent[0]["id"],
        }

        p_proj_resched = _make_normalized(
            character_id="char_c", trigger_time="19:30", purpose="提醒用户参加项目组会议", now_utc=t0, source_message_id=152
        )
        s_proj2 = await upsert_user_promises(
            db, character_id="char_c", new_promises=[p_proj_resched], allow_topic_reschedule=True, now_utc=t0
        )
        assert {p["id"] for p in await list_pending_user_promises(db, character_id="char_c")} == {
            s_proj2[0]["id"],
            s_parent[0]["id"],
        }
        old_proj = await get_user_promise(db, s_proj[0]["id"])
        assert old_proj is not None and old_proj["status"] == "superseded"

        # Shared prefix verb + conflicting qualifiers in other domains (服用降压药 vs 服用感冒药; 线上会议 vs 线下会议)
        p_med1 = _make_normalized(
            character_id="char_d", trigger_time="18:00", purpose="提醒用户服用降压药", now_utc=t0, source_message_id=160
        )
        p_med2 = _make_normalized(
            character_id="char_d", trigger_time="20:00", purpose="提醒用户服用感冒药", now_utc=t0, source_message_id=161
        )
        p_online = _make_normalized(
            character_id="char_d", trigger_time="18:30", purpose="提醒用户参加线上会议", now_utc=t0, source_message_id=162
        )
        p_offline = _make_normalized(
            character_id="char_d", trigger_time="21:30", purpose="提醒用户参加线下会议", now_utc=t0, source_message_id=163
        )
        for item in (p_med1, p_med2, p_online, p_offline):
            await upsert_user_promises(
                db, character_id="char_d", new_promises=[item], allow_topic_reschedule=True, now_utc=t0
            )
        assert len(await list_pending_user_promises(db, character_id="char_d")) == 4

        # 3) Explicit replaces_promise_id: strict CAS + surgical replacement (does NOT touch unrelated B!)
        #    Replace s_meet_late (20:00) -> 18:05 (within 15m of s_med 18:00, and even if same topic!) -> s_med untouched!
        p_replaced = normalize_promise_item(
            {
                "local_date": "2026-12-24",
                "trigger_time": "18:05",
                "purpose": "18:05提醒吃药复盘",
                "replaces_promise_id": s_meet_late[0]["id"],
            },
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=t0,
            source_message_id=104,
        )
        assert p_replaced is not None
        s_replaced = await upsert_user_promises(db, character_id="char_a", new_promises=[p_replaced], now_utc=t0)
        assert len(s_replaced) == 1
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert {p["id"] for p in pending} == {s_med[0]["id"], s_med_night[0]["id"], s_replaced[0]["id"]}
        prev_meet_late = await get_user_promise(db, s_meet_late[0]["id"])
        assert prev_meet_late is not None and prev_meet_late["status"] == "superseded"

        # Stale/out-of-order replaces_promise_id targeting already-superseded ID MUST be dropped (0 inserted, no duplicate!)
        p_stale_replace = normalize_promise_item(
            {
                "local_date": "2026-12-25",
                "trigger_time": "09:00",
                "purpose": "乱序迟到改期",
                "replaces_promise_id": s_meet_late[0]["id"],  # already superseded!
            },
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=t0,
            source_message_id=105,
        )
        assert p_stale_replace is not None
        s_stale = await upsert_user_promises(db, character_id="char_a", new_promises=[p_stale_replace], now_utc=t0)
        assert s_stale == []
        assert {p["id"] for p in await list_pending_user_promises(db, character_id="char_a")} == {
            s_med[0]["id"],
            s_med_night[0]["id"],
            s_replaced[0]["id"],
        }

        # 4) Targeted cancel_promise_ids cancels ONLY the specified reminder (preserves other pending promises!)
        await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[],
            cancel_existing=True,  # targeted cancel_promise_ids takes precedence over bulk cancel_existing
            cancel_promise_ids=[s_med[0]["id"]],
            now_utc=t0 + timedelta(minutes=1),
        )
        pending = await list_pending_user_promises(db, character_id="char_a")
        assert {p["id"] for p in pending} == {s_med_night[0]["id"], s_replaced[0]["id"]}
        med_after = await get_user_promise(db, s_med[0]["id"])
        assert med_after is not None and med_after["status"] == "cancelled_by_user"

        # Late replacement targeting cancelled reminder MUST be dropped (never resurrects cancelled promise!)
        p_resurrect = normalize_promise_item(
            {
                "local_date": "2026-12-24",
                "trigger_time": "19:30",
                "purpose": "取消后迟到改期",
                "replaces_promise_id": s_med[0]["id"],  # already cancelled_by_user!
            },
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=t0 + timedelta(minutes=2),
            source_message_id=106,
        )
        assert p_resurrect is not None
        assert (
            await upsert_user_promises(db, character_id="char_a", new_promises=[p_resurrect], now_utc=t0 + timedelta(minutes=2))
            == []
        )
        assert {p["id"] for p in await list_pending_user_promises(db, character_id="char_a")} == {
            s_med_night[0]["id"],
            s_replaced[0]["id"],
        }

        # 5) Conflicting specific meals on same day (早饭 vs 晚饭) do NOT supersede even with allow_topic_reschedule=True
        t_morning = datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc)  # 08:00 Shanghai
        p_bf = _make_normalized(
            character_id="char_b", local_date="2026-12-25", trigger_time="08:30", purpose="叫用户吃早饭", now_utc=t_morning, source_message_id=201
        )
        p_dn = _make_normalized(
            character_id="char_b", local_date="2026-12-25", trigger_time="18:30", purpose="叫用户吃晚饭", now_utc=t_morning, source_message_id=202
        )
        await upsert_user_promises(db, character_id="char_b", new_promises=[p_bf], now_utc=t_morning)
        await upsert_user_promises(
            db, character_id="char_b", new_promises=[p_dn], allow_topic_reschedule=True, now_utc=t_morning
        )
        assert len(await list_pending_user_promises(db, character_id="char_b")) == 2
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 10. P1-J: Strict allowlist error-code sanitization & zero-privacy log verification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sanitize_promise_error_code_and_zero_privacy_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Trusted allowlisted codes & multi-route compounds pass through
    assert sanitize_promise_error_code("upstream_429") == "upstream_429"
    assert sanitize_promise_error_code("draft_failed:utility_default:TimeoutError") == "draft_failed:utility_default:TimeoutError"
    assert (
        sanitize_promise_error_code("draft_failed:utility_default:TimeoutError/backstage:empty_or_invalid_draft")
        == "draft_failed:utility_default:TimeoutError/backstage:empty_or_invalid_draft"
    )
    assert sanitize_promise_error_code("RuntimeError: 晚饭做好叫我下楼 secret=xyz") == "RuntimeError"
    assert sanitize_promise_error_code("persona_judge:persona_judge_drop") == "persona_judge:persona_judge_drop"
    assert sanitize_promise_error_code("http_502") == "http_502"
    for new_code in (
        "pre_commit_check_failed",
        "pre_commit_check_invalid",
        "atomic_commit_unsupported",
        "missing_delivery_receipt",
        "llm_client_unavailable",
        "draft_skipped",
    ):
        assert sanitize_promise_error_code(new_code) == new_code

    # Arbitrary ASCII sentinels & free-form text MUST be rejected to fallback!
    assert sanitize_promise_error_code("CallDrLee-5551234") == "unknown_error"
    assert sanitize_promise_error_code("CallDrLee-5551234 confidential") == "unknown_error"
    assert sanitize_promise_error_code("draft_failed:CallDrLee-5551234", fallback="draft_failed") == "draft_failed"
    assert sanitize_promise_error_code("纯中文隐私异常内容") == "unknown_error"
    assert sanitize_promise_error_code("纯中文隐私异常内容", fallback="draft_failed") == "draft_failed"
    assert sanitize_promise_error_code(None) == "unknown_error"
    assert sanitize_promise_error_code("CallDrLee-5551234", fallback="CallDrLee-5551234") == "unknown_error"

    secret_purpose = "PRIVACY_MARKER_吃降压药密码1234"
    ascii_sentinel = "CallDrLee-5551234"
    room_sentinel = "ROOM_SECRET_9876"
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        with caplog.at_level("DEBUG", logger="app.world.promise_service"):
            # Unknown room clearing must NOT log target_room_id raw value
            p_room = normalize_promise_item(
                {"trigger_time": "18:30", "purpose": secret_purpose, "target_room_id": room_sentinel},
                character_id="char_a",
                tz=SHANGHAI,
                now_utc=t0,
                valid_room_ids={"home_kitchen"},
            )
            assert p_room is not None and p_room["target_room_id"] is None

            # Incoming dirty last_error on upsert MUST be sanitized by _prepare_incoming_promise
            p_room["last_error"] = f"{ascii_sentinel} confidential"
            saved = await upsert_user_promises(db, character_id="char_a", new_promises=[p_room], now_utc=t0)
            pid = saved[0]["id"]
            assert saved[0]["last_error"] == "unknown_error"

            # Trigger fallback skip log with sensitive detail_note & bad timing
            extract_fallback_promises_from_revisions(
                character_id="char_a",
                user_text="做好了叫我",
                reply_text="好",
                applied_revisions=[
                    {"local_date": "bad", "hour": 99, "detail_note": secret_purpose, ascii_sentinel: "x"}
                ],
                tz=SHANGHAI,
                now_utc=t0,
            )

            # Update with raw ASCII sentinel / sensitive text -> strictly sanitized
            u_sentinel = await update_user_promise_status(
                db,
                pid,
                increment_attempts=True,
                last_error=f"{ascii_sentinel} confidential",
                now_utc=t0 + timedelta(minutes=1),
            )
            assert u_sentinel is not None
            assert u_sentinel["last_error"] == "unknown_error"

            u = await update_user_promise_status(
                db,
                pid,
                increment_attempts=True,
                last_error=f"runner_error:RuntimeError: {secret_purpose} {ascii_sentinel}",
                now_utc=t0 + timedelta(minutes=2),
            )
            assert u is not None
            assert u["last_error"] == "runner_error:RuntimeError"

            # Expire log must also not contain purpose
            await expire_stale_user_promises(db, now_utc=datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc))

        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert secret_purpose not in all_logs
        assert "PRIVACY_MARKER" not in all_logs
        assert ascii_sentinel not in all_logs
        assert room_sentinel not in all_logs
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 11. Round 4: Scoped cancel (stale cancel never deletes newer) & 3rd-party guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scoped_cancel_and_max_source_message_id_protect_newer_promises(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        p_old = _make_normalized(trigger_time="18:30", purpose="旧提醒吃药", now_utc=t0, source_message_id=100)
        p_new = _make_normalized(trigger_time="20:00", purpose="新提醒开会", now_utc=t0, source_message_id=200)
        s_old = await upsert_user_promises(db, character_id="char_a", new_promises=[p_old], now_utc=t0)
        s_new = await upsert_user_promises(db, character_id="char_a", new_promises=[p_new], now_utc=t0)
        old_id, new_id = s_old[0]["id"], s_new[0]["id"]

        # 1) Stale turn whose baseline snapshot was EMPTY set() calls cancel_existing=True -> 0 cancelled!
        await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[],
            cancel_existing=True,
            cancel_scope_ids=set(),
            cancel_max_source_message_id=150,
            now_utc=t0 + timedelta(seconds=10),
        )
        assert {p["id"] for p in await list_pending_user_promises(db, character_id="char_a")} == {old_id, new_id}

        # 2) Targeted cancel_promise_ids with cancel_max_source_message_id=150 refuses to cancel newer p_new (mid=200)!
        await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[],
            cancel_promise_ids=[new_id],
            cancel_max_source_message_id=150,
            now_utc=t0 + timedelta(seconds=20),
        )
        assert {p["id"] for p in await list_pending_user_promises(db, character_id="char_a")} == {old_id, new_id}

        # 3) Bulk cancel with cancel_scope_ids={old_id} and cancel_max_source_message_id=150 cancels ONLY old_id!
        await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[],
            cancel_existing=True,
            cancel_scope_ids={old_id},
            cancel_max_source_message_id=150,
            now_utc=t0 + timedelta(seconds=30),
        )
        assert [p["id"] for p in await list_pending_user_promises(db, character_id="char_a")] == [new_id]
        old_after = await get_user_promise(db, old_id)
        assert old_after is not None and old_after["status"] == "cancelled_by_user"

        # 4) Bulk cancel without cancel_scope_ids but with cancel_max_source_message_id=150 STILL protects p_new (mid=200)!
        await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[],
            cancel_existing=True,
            cancel_max_source_message_id=150,
            now_utc=t0 + timedelta(seconds=40),
        )
        assert [p["id"] for p in await list_pending_user_promises(db, character_id="char_a")] == [new_id]

        # 5) P1-01: Out-of-order turn 101 (cancel_existing=True + new 11:00 吃药, snapshot={prm_99}) arriving AFTER
        #    turn 102 (11:10 吃药) cancels 99, preserves 102 pending, and drops stale 101!
        t_morning = datetime(2026, 12, 25, 2, 0, tzinfo=timezone.utc)  # 10:00 Shanghai
        p99 = _make_normalized(
            character_id="char_b", local_date="2026-12-25", trigger_time="11:00", purpose="提醒用户吃药", now_utc=t_morning, source_message_id=99
        )
        s99 = await upsert_user_promises(db, character_id="char_b", new_promises=[p99], now_utc=t_morning)
        id99 = s99[0]["id"]

        # Turn 102 finishes first and registers 11:10 吃药
        p102 = _make_normalized(
            character_id="char_b", local_date="2026-12-25", trigger_time="11:10", purpose="提醒用户吃药", now_utc=t_morning, source_message_id=102
        )
        s102 = await upsert_user_promises(
            db,
            character_id="char_b",
            new_promises=[p102],
            cancel_scope_ids={id99},
            cancel_max_source_message_id=102,
            now_utc=t_morning + timedelta(seconds=5),
        )
        id102 = s102[0]["id"]
        assert [p["id"] for p in await list_pending_user_promises(db, character_id="char_b")] == [id102]

        # Reset 99 to pending on a parallel char_c to test simultaneous cancel(99) + preserve(102) + drop(101)
        p99c = _make_normalized(
            character_id="char_c", local_date="2026-12-25", trigger_time="10:30", purpose="旧提醒喝水", now_utc=t_morning, source_message_id=99
        )
        s99c = await upsert_user_promises(db, character_id="char_c", new_promises=[p99c], now_utc=t_morning)
        id99c = s99c[0]["id"]
        p102c = _make_normalized(
            character_id="char_c", local_date="2026-12-25", trigger_time="11:10", purpose="提醒用户吃药", now_utc=t_morning, source_message_id=102
        )
        s102c = await upsert_user_promises(db, character_id="char_c", new_promises=[p102c], now_utc=t_morning + timedelta(seconds=5))
        id102c = s102c[0]["id"]

        p101c = _make_normalized(
            character_id="char_c", local_date="2026-12-25", trigger_time="11:00", purpose="提醒用户吃药", now_utc=t_morning, source_message_id=101
        )
        saved_101 = await upsert_user_promises(
            db,
            character_id="char_c",
            new_promises=[p101c],
            cancel_existing=True,
            cancel_scope_ids={id99c},
            cancel_max_source_message_id=101,
            now_utc=t_morning + timedelta(seconds=10),
        )
        assert saved_101 == []  # stale 101 dropped!
        rec99c = await get_user_promise(db, id99c)
        rec102c = await get_user_promise(db, id102c)
        assert rec99c is not None and rec99c["status"] == "cancelled_by_user"
        assert rec102c is not None and rec102c["status"] == "pending"
        assert [p["id"] for p in await list_pending_user_promises(db, character_id="char_c")] == [id102c]
    finally:
        await db.close()


def test_third_party_promise_purpose_guard_in_normalize_and_fallback() -> None:
    now_utc = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)  # 17:30 Shanghai

    # Third-party executed purposes MUST be rejected by normalize_promise_item (LLM & fallback alike)
    for bad_purpose in [
        "由同事提醒用户吃药",
        "明天由同事提醒用户吃药",
        "小王明天提醒用户吃药",
        "小王明天9点提醒用户吃药",
        "同事明天提醒用户开会",
        "请室友叫用户起床",
        "张三明天通知用户交作业",
        "老李下午提醒用户喝水",
        "做好饭后请室友叫用户吃饭",
        # P1-02 direct name without time word & modal/communication bridges
        "张三提醒用户吃药",
        "小王叫用户吃饭",
        "老李通知用户开会",
        "妈妈会打电话提醒用户吃药",
        "朋友要发微信叫用户起床",
        "医生待会儿会联系用户复诊",
    ]:
        assert (
            normalize_promise_item(
                {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": bad_purpose},
                character_id="char_a",
                tz=SHANGHAI,
                now_utc=now_utc,
            )
            is None
        ), f"normalize_promise_item should reject third-party purpose={bad_purpose!r}"

        # Also rejected in 0ms fallback extraction
        assert (
            extract_fallback_promises_from_revisions(
                character_id="char_a",
                user_text="明天9点提醒我",
                reply_text="好的",
                applied_revisions=[
                    {
                        "local_date": "2026-12-25",
                        "hour": 8,
                        "start_minute": 30,
                        "duration_minutes": 30,
                        "room_id": "home_living",
                        "activity": "日常安排",
                        "detail_note": bad_purpose,
                    }
                ],
                tz=SHANGHAI,
                now_utc=now_utc,
            )
            == []
        ), f"extract_fallback_promises_from_revisions should reject third-party note={bad_purpose!r}"

    # Self-performed reminders mentioning third parties as topic/object MUST remain allowed!
    for ok_purpose in [
        "提醒用户和同事开会",
        "提醒用户给小王发消息",
        "提醒用户给妈妈打电话",
        "完成晚餐烹制并准备发消息叫用户下楼",
        "周六9点提醒用户吃药",
        "提醒用户帮老李拿快递",
        "准备打电话提醒用户吃药",
    ]:
        norm = normalize_promise_item(
            {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": ok_purpose},
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert norm is not None, f"normalize_promise_item falsely rejected {ok_purpose!r}"


@pytest.mark.asyncio
async def test_unverified_replaces_promise_id_format_and_zero_log_leak(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        canary_opaque = "PRIVACY_CANARY_1632"
        canary_illegal = "提醒吃药 PRIVACY_CANARY_1632"

        with caplog.at_level("DEBUG", logger="app.world.promise_service"):
            # Illegal characters in replaces_promise_id are discarded at normalize time
            norm_illegal = normalize_promise_item(
                {"trigger_time": "18:30", "purpose": "提醒吃药", "replaces_promise_id": canary_illegal},
                character_id="char_a",
                tz=SHANGHAI,
                now_utc=t0,
            )
            assert norm_illegal is not None
            assert norm_illegal["replaces_promise_id"] is None

            # Opaque ASCII canary that doesn't exist in DB is dropped on upsert AND never logged!
            norm_opaque = normalize_promise_item(
                {"trigger_time": "18:30", "purpose": "提醒吃药", "replaces_promise_id": canary_opaque},
                character_id="char_a",
                tz=SHANGHAI,
                now_utc=t0,
            )
            assert norm_opaque is not None
            assert norm_opaque["replaces_promise_id"] == canary_opaque
            res = await upsert_user_promises(db, character_id="char_a", new_promises=[norm_opaque], now_utc=t0)
            assert res == []

            # Missing lookup in update/in_conn also never logs unverified canary ID
            assert await update_user_promise_status(db, canary_opaque, status="delivered", now_utc=t0) is None

        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert canary_opaque not in all_logs
        assert "PRIVACY_CANARY_1632" not in all_logs
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 12. Round 5 (Codex Final Sign-off): P1-01 explicit replaces_promise_id
#     generational guard & P1-02 root-cause generic third-party bridge/Baijiaxing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explicit_replaces_promise_id_generational_protection(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        t0 = datetime(2026, 12, 25, 2, 0, tzinfo=timezone.utc)  # 10:00 Shanghai

        # Turn 102 commits first (11:10 med)
        p102 = _make_normalized(
            character_id="char_a",
            local_date="2026-12-25",
            trigger_time="11:10",
            purpose="提醒用户吃药",
            now_utc=t0,
            source_message_id=102,
        )
        s102 = await upsert_user_promises(db, character_id="char_a", new_promises=[p102], now_utc=t0)
        id_102 = s102[0]["id"]

        # Case A: Stale turn 101 tries explicit replaces_promise_id=id_102 (without scope/cap)
        # -> target_src_mid (102) > incoming_src_mid (101) MUST reject!
        p101_explicit = normalize_promise_item(
            {
                "local_date": "2026-12-25",
                "trigger_time": "11:00",
                "purpose": "提醒用户吃药",
                "replaces_promise_id": id_102,
            },
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=t0,
            source_message_id=101,
        )
        assert p101_explicit is not None
        res_a = await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[p101_explicit],
            now_utc=t0 + timedelta(seconds=5),
        )
        assert res_a == []
        rec_102 = await get_user_promise(db, id_102)
        assert rec_102 is not None and rec_102["status"] == "pending"

        # Case B: Incoming has source_message_id=None, but cancel_max_source_message_id=101
        # -> target_src_mid (102) > cancel_max_source_message_id (101) MUST reject!
        p_no_mid = normalize_promise_item(
            {
                "local_date": "2026-12-25",
                "trigger_time": "11:00",
                "purpose": "提醒用户吃药",
                "replaces_promise_id": id_102,
            },
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=t0,
            source_message_id=None,
        )
        assert p_no_mid is not None
        res_b = await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[p_no_mid],
            cancel_max_source_message_id=101,
            now_utc=t0 + timedelta(seconds=10),
        )
        assert res_b == []
        assert [p["id"] for p in await list_pending_user_promises(db, character_id="char_a")] == [id_102]

        # Case C: Target was created outside caller's baseline cancel_scope_ids snapshot (even with mid=None)
        p_concurrent = _make_normalized(
            character_id="char_b",
            local_date="2026-12-25",
            trigger_time="11:10",
            purpose="提醒用户吃药",
            now_utc=t0,
            source_message_id=None,
        )
        s_conc = await upsert_user_promises(db, character_id="char_b", new_promises=[p_concurrent], now_utc=t0)
        id_conc = s_conc[0]["id"]
        p_stale_scope = normalize_promise_item(
            {
                "local_date": "2026-12-25",
                "trigger_time": "11:00",
                "purpose": "提醒用户吃药",
                "replaces_promise_id": id_conc,
            },
            character_id="char_b",
            tz=SHANGHAI,
            now_utc=t0,
            source_message_id=None,
        )
        assert p_stale_scope is not None
        res_c = await upsert_user_promises(
            db,
            character_id="char_b",
            new_promises=[p_stale_scope],
            cancel_scope_ids=set(),
            now_utc=t0 + timedelta(seconds=12),
        )
        assert res_c == []
        assert [p["id"] for p in await list_pending_user_promises(db, character_id="char_b")] == [id_conc]

        # Case D: Stale turn 101 replaces older id_99 with 11:00 吃药, which collides within ±15m
        # of already-committed newer id_102 (11:10 吃药) -> stale 101 dropped, 102 stays untouched!
        p99 = _make_normalized(
            character_id="char_c",
            local_date="2026-12-25",
            trigger_time="10:30",
            purpose="旧吃药提醒",
            now_utc=t0,
            source_message_id=99,
        )
        s99 = await upsert_user_promises(db, character_id="char_c", new_promises=[p99], now_utc=t0)
        id_99 = s99[0]["id"]
        p102c = _make_normalized(
            character_id="char_c",
            local_date="2026-12-25",
            trigger_time="11:10",
            purpose="提醒用户吃药",
            now_utc=t0,
            source_message_id=102,
        )
        s102c = await upsert_user_promises(
            db, character_id="char_c", new_promises=[p102c], now_utc=t0 + timedelta(seconds=2)
        )
        id_102c = s102c[0]["id"]
        p101c = normalize_promise_item(
            {
                "local_date": "2026-12-25",
                "trigger_time": "11:00",
                "purpose": "提醒用户吃药",
                "replaces_promise_id": id_99,
            },
            character_id="char_c",
            tz=SHANGHAI,
            now_utc=t0,
            source_message_id=101,
        )
        assert p101c is not None
        res_d = await upsert_user_promises(
            db,
            character_id="char_c",
            new_promises=[p101c],
            cancel_scope_ids={id_99},
            cancel_max_source_message_id=101,
            now_utc=t0 + timedelta(seconds=15),
        )
        assert res_d == []
        rec_102c = await get_user_promise(db, id_102c)
        assert rec_102c is not None and rec_102c["status"] == "pending"

        # Case E (Positive): Legitimate newer turn 103 replacing id_102 SUCCEEDS!
        p103 = normalize_promise_item(
            {
                "local_date": "2026-12-25",
                "trigger_time": "12:00",
                "purpose": "提醒用户吃药",
                "replaces_promise_id": id_102,
            },
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=t0,
            source_message_id=103,
        )
        assert p103 is not None
        res_e = await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[p103],
            cancel_scope_ids={id_102},
            cancel_max_source_message_id=103,
            now_utc=t0 + timedelta(seconds=20),
        )
        assert len(res_e) == 1
        id_103 = res_e[0]["id"]
        rec_102_after = await get_user_promise(db, id_102)
        assert rec_102_after is not None and rec_102_after["status"] == "superseded"
        assert [p["id"] for p in await list_pending_user_promises(db, character_id="char_a")] == [id_103]

        # Case F (Positive): Same-turn idempotent re-run (mid=103 replacing id_103) SUCCEEDS!
        p103_retry = normalize_promise_item(
            {
                "local_date": "2026-12-25",
                "trigger_time": "12:05",
                "purpose": "提醒用户吃药",
                "replaces_promise_id": id_103,
            },
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=t0,
            source_message_id=103,
        )
        assert p103_retry is not None
        res_f = await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[p103_retry],
            cancel_scope_ids={id_103},
            cancel_max_source_message_id=103,
            now_utc=t0 + timedelta(seconds=25),
        )
        assert len(res_f) == 1
        assert res_f[0]["trigger_local_time"] == "12:05"
    finally:
        await db.close()


def test_p1_02_generic_third_party_bridge_and_baijiaxing_full_names() -> None:
    now_utc = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)  # 17:30 Shanghai

    # Generic short bridges & Baijiaxing full names MUST be rejected in BOTH normalize & fallback
    third_party_cases = [
        "妈妈会打个电话提醒用户吃药",
        "妈妈会给用户打电话提醒用户吃药",
        "妈妈待会儿会给用户发个微信叫用户吃饭",
        "妈妈待会儿会发短信给用户",
        "妈妈18:30会提醒用户吃药",
        "周明远提醒用户吃药",
        "周明远 18:30 提醒用户吃药",
        "周明远会给用户发消息",
        "陈晓东明天提醒用户开会",
        "林婉清会发短信通知用户",
        "苏晚晴待会儿会给用户发短信",
        "顾沉舟晚上9点会联系用户",
        "明天9点周明远提醒用户吃药",
        "9点半陈晓东叫用户起床",
        "韩梅提醒用户吃药",
        "傅沉通知用户开会",
        "欧阳明会发微信提醒用户",
        "诸葛亮明天提醒用户开会",
        "由助理明天打个电话提醒用户",
        "请邻居帮忙发微信叫用户下楼",
        "让表哥待会儿给用户发消息",
        "医生说好了下午打个电话通知用户复诊",
        "妈妈说好了提醒用户吃药",
        "妈妈约好提醒用户吃药",
        "周明远之后提醒用户吃药",
        "妈妈稍后提醒用户吃药",
        "妈妈会提前提醒用户吃药",
        "妈妈目前提醒用户吃药",
        "妈妈眼前提醒用户吃药",
        "周明远会亲自提醒用户吃药",
        "周明远会自行发消息提醒用户吃药",
        "闹钟会自动提醒用户吃药",
        "妈妈自然会提醒用户吃药",
        "由助理亲自提醒用户吃药",
        "周明远刚好提醒用户吃药",
        "周明远正好提醒用户吃药",
        "妈妈会帮我提醒用户吃药",
        # Round 6 (#1153): reflexive / object-clause / post-boundary third-party bypasses
        "妈妈会自己提醒用户吃药",
        "周明远会自己发消息提醒用户吃药",
        "由助理自己提醒用户吃药",
        "妈妈答应我会提前提醒用户吃药",
        "妈妈会按我说的提前提醒用户吃药",
        "周明远会按你说的亲自提醒用户吃药",
        "妈妈做好饭后她自己提醒用户吃药",
        "妈妈做好饭后自己提醒用户吃药",
        "妈妈回来前会提醒用户写作业",
        "妈妈做好饭后会提前提醒用户吃药",
        # Round 7 (#1157): delegation + executor/modal/temporal-prep before event boundary
        "由助理负责在开会前提醒用户准备材料",
        "由助理在用户睡觉前提醒用户吃药",
        "妈妈答应我会在用户睡觉前提醒用户吃药",
        "妈妈会自己在用户睡前提醒用户吃药",
        "妈妈负责在开会前提醒用户准备材料",
        "请室友在用户睡觉前提醒用户吃药",
        "让妈妈在开会前提醒用户准备材料",
        "妈妈在开会前提醒用户准备材料",
        "妈妈到时提醒用户吃药",
        # Round 8 (#1159): possessive causative, 2-char name before 负责, 于/按照 markers
        "请我的助理开会前提醒用户准备材料",
        "让我的助理开会前提醒用户准备材料",
        "拜托我朋友开会前提醒用户",
        "李明负责开会前提醒用户准备材料",
        "李明于开会前提醒用户准备材料",
        "李明按我说的开会前提醒用户准备材料",
        "周明远于开会前提醒用户准备材料",
        "周明远按约定开会前提醒用户准备材料",
        "周明远按照计划开会前提醒用户吃药",
        "周明远按照约定开会前提醒用户吃药",
        # Round 9 (#1163): 按时间表/按时刻表, 照着清单/照约定, 2-char 照 name, 于8点前
        "周明远按时间表开会前提醒用户准备材料",
        "周明远按时刻表开会前提醒用户准备材料",
        "李明照着清单开会前提醒用户准备材料",
        "李明照约定开会前提醒用户准备材料",
        "李照提醒用户吃药",
        "周明远于8点前提醒用户吃药",
        # Round 10 (#1165): fail-closed 2-structure whitelist (blocks arbitrary pre-event modifiers)
        "李明于用户睡觉前提醒用户吃药",
        "李明照医嘱睡觉前提醒用户吃药",
        "李明按医嘱睡觉前提醒用户吃药",
        "陈于提醒用户吃药",
        # Round 11 (#1167): P1-01 tail re-delegation, P1-02 unbounded long delegation, P2-01 modal 3rd char
        "妈妈回来了我托人提醒用户吃药",
        "妈妈回来了我让人提醒用户吃药",
        "妈妈回来了我请人提醒用户吃药",
        "妈妈回来了我叫人提醒用户吃药",
        "妈妈回来了我派人提醒用户吃药",
        "妈妈回来了我找人提醒用户吃药",
        "妈妈回来了我安排人提醒用户吃药",
        "我托人提醒用户吃药",
        "准备请人提醒用户吃药",
        "委托我的助理在明天上午开会前按照公司制定的工作时间表提前十分钟提醒用户吃药",
        "周明远在明天上午开会前按照公司制定的工作时间表与部门最新通知安排提前十分钟提醒用户吃药",
        "妈妈说明天上午吃完早饭收拾完客厅打扫完卧室后会在开会前打个电话发微信提醒用户吃药",
        "李明会回来前提醒用户吃药",
        # Round 12 (#1169): 600+ char pre-truncation validation, quantifier re-delegation, single-char modals
        "委托我的助理" + "在明天上午开会前按照公司制定的工作时间表" * 30 + "提醒用户吃药",
        "周明远" + "在明天上午开会前按照公司制定的工作时间表" * 30 + "提醒用户吃药",
        "我请个人提醒用户吃药",
        "我请一个人提醒用户吃药",
        "我请一位熟人提醒用户吃药",
        "我让旁边的人提醒用户吃药",
        "我叫一个人督促用户吃药",
        "委托我的助理跟进用户吃药，我联系药店确认库存",
        "委托我的助理跟进用户吃药，我联系我妈确认药量",
        "委托我的助理跟进用户吃药，我联系我的妈妈确认药量",
        "委托我的助理跟进用户吃药，我联系我的医生确认药量",
        "我找个人提醒用户吃药",
        "我让别人提醒用户吃药",
        "我安排专人提醒用户吃药",
        "李明须下班前提醒用户吃药",
        "李明需下班前提醒用户吃药",
        "李明应下班前提醒用户吃药",
        "李明得下班前提醒用户吃药",
        "李明该下班前提醒用户吃药",
        "李明能下班前提醒用户吃药",
    ]
    for bad in third_party_cases:
        assert (
            normalize_promise_item(
                {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": bad},
                character_id="char_a",
                tz=SHANGHAI,
                now_utc=now_utc,
            )
            is None
        ), f"normalize_promise_item failed to reject third-party purpose={bad!r}"

        assert (
            extract_fallback_promises_from_revisions(
                character_id="char_a",
                user_text="明天9点提醒我",
                reply_text="好的",
                applied_revisions=[
                    {
                        "local_date": "2026-12-25",
                        "hour": 8,
                        "start_minute": 30,
                        "duration_minutes": 30,
                        "room_id": "home_living",
                        "activity": "日常安排",
                        "detail_note": bad,
                    }
                ],
                tz=SHANGHAI,
                now_utc=now_utc,
            )
            == []
        ), f"extract_fallback_promises_from_revisions failed to reject third-party note={bad!r}"

    # Self-performed reminders (including non-name event/time/food/discourse words & prepositional
    # third-party objects & 1st-person subject switchback) MUST 100% pass in BOTH normalize & fallback!
    self_performed_cases = [
        "提醒用户和周明远开会",
        "提醒用户给妈妈打电话",
        "提醒用户给周明远发消息",
        "提醒用户同陈晓东联系",
        "提醒用户与林婉清沟通",
        "周日提醒用户吃药",
        "周一提醒用户开会",
        "周末9点提醒用户吃药",
        "晚上做好饭叫用户下楼",
        "准备提醒用户吃药",
        "晚饭做好叫用户吃饭",
        "午饭做好叫用户下来",
        "早饭做好叫用户起床",
        "做饭完成后叫用户下楼",
        "记得提醒用户吃药",
        "主动发消息提醒用户",
        "完成晚餐烹制并准备发消息叫用户下楼",
        "汤好了叫用户下楼",
        "汤热好后叫用户喝汤",
        "汤熬好后叫用户喝",
        "汤凉了提醒用户喝",
        "水开了提醒用户泡茶",
        "水开后叫用户泡茶",
        "米蒸熟后叫用户吃饭",
        "花浇好后叫用户来看",
        "羊肉炖好叫用户吃饭",
        "开会前提醒用户准备材料",
        "吃饭前提醒用户洗手",
        "起床后提醒用户喝水",
        "下楼前提醒用户带钥匙",
        "上楼后叫用户休息",
        "出门前提醒用户带伞",
        "明天提醒用户吃药",
        "今天提醒用户吃药",
        "稍后发消息叫用户",
        "待会提醒用户吃药",
        "半小时后提醒用户吃药",
        "十分钟后提醒用户吃药",
        "马上提醒用户吃药",
        "及时提醒用户吃药",
        "准时提醒用户吃药",
        "按时提醒用户吃药",
        "顺便提醒用户拿快递",
        "尽量提醒用户早睡",
        "一定提醒用户吃药",
        "如果汤煮好了叫用户吃饭",
        "要是水开了叫用户关火",
        "不过还是记得提醒用户吃药",
        "但是晚上记得叫用户吃药",
        "而且还要提醒用户带伞",
        "并且发消息叫用户下楼",
        "因为快开会了提醒用户准备",
        "所以9点提醒用户吃药",
        "然后发消息叫用户吃饭",
        "接着发短信通知用户",
        "米饭煮好叫用户下楼",
        "牛肉炖好叫用户吃饭",
        "红烧肉做好叫用户下楼",
        "关火后叫用户下楼",
        "盛好饭叫用户吃饭",
        "温水倒好提醒用户吃药",
        "时间到了提醒用户吃药",
        "和周明远开完会后提醒用户吃药",
        "跟小王聊完天提醒用户吃饭",
        "帮妈妈做完饭叫用户下楼",
        "从厨房出来叫用户吃饭",
        "其他菜做好叫用户吃饭",
        "等快递员到了通知用户",
        "妈妈回来前提醒用户写作业",
        "妈妈回来之前提醒用户写作业",
        "老板来之前提醒用户关游戏",
        "妈妈做好饭后我自己发消息叫用户下楼",
        "妈妈回来了我自己提醒用户吃药",
        "妈妈终于回来了我自己提醒用户吃药",
        "周明远下班了我亲自提醒用户吃药",
        "周明远按时下班了我亲自提醒用户吃药",
        "李清照按时下班了我亲自提醒用户吃药",
        "陈思于下班了我亲自提醒用户吃药",
        "陈思于回来了我自己提醒用户吃药",
        "陈思于按时下班了我亲自提醒用户吃药",
        "妈妈按期完成后我自己提醒用户吃药",
        "妈妈照顾完孩子后我自己提醒用户吃药",
        "李明回来前提醒用户写作业",
        "周明远回来前提醒用户吃药",
        "周明远开完会后提醒用户吃药",
        "陈思于回来前提醒用户吃药",
        "李清照回来前提醒用户写作业",
        "等周明远到了通知用户",
        "周明远开完会后我亲自提醒用户吃药",
        "妈妈写完作业后我提醒用户休息",
        "完成做饭后提醒用户给妈妈发短信",
        "完成做饭后提醒用户和周明远联系",
        "完成做饭后提醒用户请人修水管",
        "我请人修水管，晚点我亲自提醒用户吃药",
        "由于今天加班，晚点提醒用户吃药",
        "妈妈睡着之前提醒用户关灯",
        "妈妈到达之前提醒用户关灯",
        "18:30 提醒用户吃药",
    ]
    for ok in self_performed_cases:
        norm = normalize_promise_item(
            {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": ok},
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert norm is not None, f"normalize_promise_item falsely rejected self-performed purpose={ok!r}"

        fb = extract_fallback_promises_from_revisions(
            character_id="char_a",
            user_text="明天9点提醒我",
            reply_text="好的",
            applied_revisions=[
                {
                    "local_date": "2026-12-25",
                    "hour": 8,
                    "start_minute": 30,
                    "duration_minutes": 30,
                    "room_id": "home_living",
                    "activity": "日常安排",
                    "detail_note": ok,
                }
            ],
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert len(fb) == 1, f"extract_fallback_promises_from_revisions falsely rejected self-performed note={ok!r}"

    # 0ms user_text heuristic alignment
    for bad_user in [
        "妈妈会打个电话提醒我吃药",
        "妈妈会给我打电话提醒我吃药",
        "周明远提醒我吃药",
        "陈晓东明天提醒我开会",
        "小王18:30会提醒我吃药",
        "林婉清明天会给我发微信提醒我",
        "妈妈会提前提醒我吃药",
        "周明远会亲自提醒我吃药",
        "周明远会自行发消息提醒我吃药",
        "妈妈会自己提醒我吃药",
        "周明远会自己发消息提醒我吃药",
        "妈妈答应我会提前提醒我吃药",
        "妈妈会按我说的提前提醒我吃药",
        "周明远会按你说的亲自提醒我吃药",
        "妈妈做好饭后她自己提醒我吃药",
        "请我的助理开会前提醒我准备材料",
        "让我的助理开会前提醒我准备材料",
        "李明负责开会前提醒我准备材料",
        "李明于开会前提醒我准备材料",
        "李明按我说的开会前提醒我准备材料",
        "周明远按约定开会前提醒我准备材料",
        "周明远按时间表开会前提醒我准备材料",
        "李明照着清单开会前提醒我准备材料",
        "李照提醒我吃药",
        "李明于用户睡觉前提醒我吃药",
        "李明照医嘱睡觉前提醒我吃药",
        "陈于提醒我吃药",
        "妈妈回来了你托人提醒我吃药",
        "妈妈回来了我托人提醒我吃药",
        "我托人提醒我吃药",
        "委托我的助理在明天上午开会前按照公司制定的工作时间表提前十分钟提醒我吃药",
        "之前你叫过我",
        "之前提醒我了",
        "你之前提醒我了",
        "以前提醒我",
    ]:
        assert has_user_promise_notify_cue(bad_user, "") is False, f"notify cue falsely matched {bad_user!r}"

    for ok_user in [
        "周日提醒我吃药",
        "晚上做好饭叫我下楼",
        "提醒我和周明远开会",
        "提醒我给妈妈打电话",
        "等快递员到了通知我",
        "妈妈回来前提醒我写作业",
        "妈妈回来之前提醒我吃药",
        "妈妈睡着之前提醒我关灯",
        "妈妈到达之前提醒我关灯",
        "妈妈醒来之前提醒我关闹钟",
        "老板来之前提醒我关游戏",
        "开会之前提醒我准备材料",
        "出发之前提醒我带伞",
        "下班之前提醒我打卡",
        "睡觉之前提醒我吃药",
        "吃饭之前提醒我洗手",
        "周明远回来前提醒我吃药",
        "陈思于回来前提醒我吃药",
        "妈妈做好饭了你叫我吃饭",
        "妈妈终于回来了你提醒我吃药",
        "周明远按时下班了你提醒我吃药",
        "李清照按时下班了你提醒我吃药",
        "陈思于下班了你提醒我吃药",
        "陈思于回来了你提醒我吃药",
        "陈思于按时下班了你提醒我吃药",
        "和周明远开完会后提醒我吃药",
        "请你到人民广场后提醒我吃药",
        "请到人民广场后提醒我吃药",
        "安排去人民公园后提醒我吃药",
        "找人工智能助手前提醒我吃药",
        "18:30提醒我吃药",
    ]:
        assert has_user_promise_notify_cue(ok_user, "") is True, f"notify cue falsely rejected {ok_user!r}"

    # P2-02 end-to-end fallback check for future "<event>之前" deadlines
    for user_deadline, rev_note in [
        ("老板来之前提醒我关游戏", "老板来之前提醒用户关游戏"),
        ("妈妈回来之前提醒我吃药", "妈妈回来之前提醒用户吃药"),
        ("妈妈睡着之前提醒我关灯", "妈妈睡着之前提醒用户关灯"),
        ("妈妈到达之前提醒我关灯", "妈妈到达之前提醒用户关灯"),
    ]:
        fb_deadline = extract_fallback_promises_from_revisions(
            character_id="char_a",
            user_text=user_deadline,
            reply_text="好的",
            applied_revisions=[
                {
                    "local_date": "2026-12-25",
                    "hour": 8,
                    "start_minute": 30,
                    "duration_minutes": 30,
                    "room_id": "home_living",
                    "activity": "日常安排",
                    "detail_note": rev_note,
                }
            ],
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert len(fb_deadline) == 1, f"fallback failed for future deadline {user_deadline!r}"

    # P1-01 reply_text delegation/re-delegation MUST NOT trigger notify cue or fallback extraction
    for bad_reply in [
        "妈妈回来了我托人提醒你吃药",
        "好的，到时候我请个人提醒你吃药",
        "好的，到时候我请一个人提醒你吃药",
        "好的，到时候我找个人通知你",
        "好的，到时候我让同事提醒你吃药",
    ]:
        assert has_user_promise_notify_cue("你先忙吧", bad_reply) is False, f"bad reply matched: {bad_reply!r}"
        assert (
            extract_fallback_promises_from_revisions(
                character_id="char_a",
                user_text="你先忙吧",
                reply_text=bad_reply,
                applied_revisions=[
                    {
                        "local_date": "2026-12-25",
                        "hour": 8,
                        "start_minute": 30,
                        "duration_minutes": 30,
                        "room_id": "home_living",
                        "activity": "准备安排",
                        "detail_note": "到时候发消息提醒用户吃药",
                    }
                ],
                tz=SHANGHAI,
                now_utc=now_utc,
            )
            == []
        )
    assert has_user_promise_notify_cue("你先忙吧", "妈妈回来了我亲自提醒你吃药") is True

    # P1-02 valid >120-char self-performed purpose passes full validation then truncates to <= 120 chars
    long_valid = (
        "晚上先把客厅、卧室、阳台、书房和厨房的桌面全部收拾整理干净，然后慢慢把排骨焯水炖汤、"
        "择好青菜翻炒出锅、把米饭焖到松软香甜，再把碗筷餐具和热茶都端上餐桌摆放整齐确认温度刚刚合适之后，"
        "认真检查窗户和燃气灶安全，确认一切妥当后主动发消息叫用户下楼一起吃晚饭"
    )
    assert len(long_valid) > 120
    norm_long_valid = normalize_promise_item(
        {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": long_valid},
        character_id="char_a",
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert norm_long_valid is not None
    assert len(norm_long_valid["purpose"]) <= 120

    fb_long_valid = extract_fallback_promises_from_revisions(
        character_id="char_a",
        user_text="做好晚饭叫我下楼",
        reply_text="好呀",
        applied_revisions=[
            {
                "local_date": "2026-12-25",
                "hour": 8,
                "start_minute": 30,
                "duration_minutes": 30,
                "room_id": "home_kitchen",
                "activity": "准备晚饭",
                "detail_note": long_valid,
            }
        ],
        tz=SHANGHAI,
        now_utc=now_utc,
    )
    assert len(fb_long_valid) == 1
    assert len(fb_long_valid[0]["purpose"]) <= 120


@pytest.mark.asyncio
async def test_600_char_long_delegation_zero_db_writes(tmp_path: Path) -> None:
    db = await _make_db(tmp_path)
    try:
        now_utc = datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
        long_600 = "委托我的助理" + "在明天上午开会前按照公司制定的工作时间表" * 30 + "提醒用户吃药"
        assert len(long_600) >= 600

        assert (
            normalize_promise_item(
                {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": long_600},
                character_id="char_a",
                tz=SHANGHAI,
                now_utc=now_utc,
            )
            is None
        )

        # Even bypassing normalize_promise_item, direct upsert_user_promises rejects it with 0 DB writes!
        saved = await upsert_user_promises(
            db,
            character_id="char_a",
            new_promises=[
                {
                    "local_date": "2026-12-25",
                    "trigger_local_time": "09:00",
                    "trigger_at_utc": "2026-12-25T01:00:00.000000Z",
                    "purpose": long_600,
                }
            ],
            now_utc=now_utc,
        )
        assert saved == []
        assert await list_pending_user_promises(db, character_id="char_a") == []

        # P1-02 fallback reading `_raw_detail_note` when DB `detail_note` was truncated to 120 chars:
        # 1) 600-char delegation in `_raw_detail_note` -> 0 extracted!
        assert (
            extract_fallback_promises_from_revisions(
                character_id="char_a",
                user_text="明天9点提醒我吃药",
                reply_text="好的",
                applied_revisions=[
                    {
                        "local_date": "2026-12-25",
                        "hour": 8,
                        "start_minute": 30,
                        "duration_minutes": 30,
                        "room_id": "home_living",
                        "activity": "日常安排",
                        "detail_note": long_600[:120],
                        "_raw_detail_note": long_600,
                    }
                ],
                tz=SHANGHAI,
                now_utc=now_utc,
            )
            == []
        )
        # 2) Valid >120-char self-performed `_raw_detail_note` (cue appears after char 120) -> extracted & truncated <= 120!
        long_valid_raw = (
            "晚上先把客厅、卧室、阳台、书房和厨房的桌面全部收拾整理干净，然后慢慢把排骨焯水炖汤、"
            "择好青菜翻炒出锅、把米饭焖到松软香甜，再把碗筷餐具和热茶都端上餐桌摆放整齐确认温度刚刚合适之后，"
            "认真检查窗户和燃气灶安全，确认一切妥当后主动发消息叫用户下楼一起吃晚饭"
        )
        fb_raw = extract_fallback_promises_from_revisions(
            character_id="char_a",
            user_text="做好晚饭叫我下楼",
            reply_text="好呀",
            applied_revisions=[
                {
                    "local_date": "2026-12-25",
                    "hour": 8,
                    "start_minute": 30,
                    "duration_minutes": 30,
                    "room_id": "home_kitchen",
                    "activity": "准备晚饭",
                    "detail_note": long_valid_raw[:120],
                    "_raw_detail_note": long_valid_raw,
                }
            ],
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert len(fb_raw) == 1
        assert len(fb_raw[0]["purpose"]) <= 120
        assert "主动发消息叫用户下楼一起吃晚饭" in fb_raw[0]["purpose"]

        # P1-02-A: Codex 153-char background delegation + trailing self-notify clause
        # MUST extract 1, persist 1, and become due 1 on BOTH explicit & 0ms fallback paths!
        codex_153 = "我请人修水管，" + "在厨房整理餐具并核对采购清单，" * 9 + "晚点我亲自提醒用户吃药"
        assert len(codex_153) == 153
        due_utc = datetime(2026, 12, 25, 1, 0, tzinfo=timezone.utc)  # 09:00 Shanghai

        # Path 1: Explicit normalize -> upsert -> due
        norm_153 = normalize_promise_item(
            {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": codex_153},
            character_id="char_a",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert norm_153 is not None
        assert len(norm_153["purpose"]) <= 120
        assert "晚点我亲自提醒用户吃药" in norm_153["purpose"]
        saved_153 = await upsert_user_promises(
            db, character_id="char_a", new_promises=[norm_153], now_utc=now_utc
        )
        assert len(saved_153) == 1
        due_153 = await list_due_user_promises(db, now_utc=due_utc, character_id="char_a")
        assert len(due_153) == 1
        assert "晚点我亲自提醒用户吃药" in due_153[0]["purpose"]

        # Path 2: 0ms fallback (_raw_detail_note) -> upsert -> due
        fb_153 = extract_fallback_promises_from_revisions(
            character_id="char_b",
            user_text="明天9点提醒我吃药",
            reply_text="好呀",
            applied_revisions=[
                {
                    "local_date": "2026-12-25",
                    "hour": 8,
                    "start_minute": 30,
                    "duration_minutes": 30,
                    "room_id": "home_kitchen",
                    "activity": "整理厨房",
                    "detail_note": codex_153[:120],
                    "_raw_detail_note": codex_153,
                }
            ],
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert len(fb_153) == 1
        assert len(fb_153[0]["purpose"]) <= 120
        assert "晚点我亲自提醒用户吃药" in fb_153[0]["purpose"]
        saved_fb_153 = await upsert_user_promises(
            db, character_id="char_b", new_promises=fb_153, now_utc=now_utc
        )
        assert len(saved_fb_153) == 1
        due_fb_153 = await list_due_user_promises(db, now_utc=due_utc, character_id="char_b")
        assert len(due_fb_153) == 1
        assert "晚点我亲自提醒用户吃药" in due_fb_153[0]["purpose"]

        # P1-01-A & P1-01-C: Causative, non-user & kinship-target delegation pairs yield 0 DB writes
        for bad_direct in [
            "我叫一个人督促用户吃药",
            "委托我的助理跟进用户吃药，我联系药店确认库存",
            "委托我的助理跟进用户吃药，我联系我妈确认药量",
            "委托我的助理跟进用户吃药，我联系我的妈妈确认药量",
            "委托我的助理跟进用户吃药，我联系我的医生确认药量",
        ]:
            saved_bad = await upsert_user_promises(
                db,
                character_id="char_c",
                new_promises=[
                    {
                        "local_date": "2026-12-25",
                        "trigger_local_time": "09:00",
                        "trigger_at_utc": "2026-12-25T01:00:00.000000Z",
                        "purpose": bad_direct,
                    }
                ],
                now_utc=now_utc,
            )
            assert saved_bad == []
        assert await list_pending_user_promises(db, character_id="char_c") == []

        # P1-01-D: user_name="小雨" end-to-end across normalize_promise_item, fallback & upsert_user_promises
        custom_name_purpose = "我请人修水管，晚点我亲自提醒小雨吃药"
        norm_un = normalize_promise_item(
            {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": custom_name_purpose},
            character_id="char_d",
            tz=SHANGHAI,
            now_utc=now_utc,
            user_name="小雨",
        )
        assert norm_un is not None
        saved_un = await upsert_user_promises(
            db,
            character_id="char_d",
            new_promises=[norm_un],
            now_utc=now_utc,
            user_name="小雨",
        )
        assert len(saved_un) == 1
        assert len(await list_due_user_promises(db, now_utc=due_utc, character_id="char_d")) == 1

        fb_un = extract_fallback_promises_from_revisions(
            character_id="char_e",
            user_text="明天9点提醒我吃药",
            reply_text="好的",
            applied_revisions=[
                {
                    "local_date": "2026-12-25",
                    "hour": 8,
                    "start_minute": 30,
                    "duration_minutes": 30,
                    "room_id": "home_living",
                    "activity": "居家安排",
                    "detail_note": custom_name_purpose,
                }
            ],
            tz=SHANGHAI,
            now_utc=now_utc,
            user_name="小雨",
        )
        assert len(fb_un) == 1
        saved_fb_un = await upsert_user_promises(
            db,
            character_id="char_e",
            new_promises=fb_un,
            now_utc=now_utc,
            user_name="小雨",
        )
        assert len(saved_fb_un) == 1
        assert len(await list_due_user_promises(db, now_utc=due_utc, character_id="char_e")) == 1

        # P1-02-B: >120-char single-clause truncation anchors around start / middle / end notify span
        long_single_start = "提醒用户吃药后" + "核对采购清单和厨房物品" * 11
        norm_start = normalize_promise_item(
            {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": long_single_start},
            character_id="char_f",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert norm_start is not None
        assert len(norm_start["purpose"]) <= 120
        assert norm_start["purpose"].startswith("提醒用户吃药后")

        long_single_mid = (
            "晚上先整理客厅书房和卧室并核对每天采购清单与水电账单明细记录然后做好准备工作" * 4
            + "到点主动发消息提醒用户吃药"
            + "并顺便检查厨房燃气灶电源和阳台的窗户是否都已经关好锁紧确认安全" * 4
        )
        norm_mid = normalize_promise_item(
            {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": long_single_mid},
            character_id="char_f",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert norm_mid is not None
        assert len(norm_mid["purpose"]) <= 120
        assert "主动发消息提醒用户吃药" in norm_mid["purpose"]

        long_single_end = "在厨房整理餐具并核对采购清单并准备食材" * 8 + "确认一切妥当后主动发消息提醒用户吃药"
        norm_end = normalize_promise_item(
            {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": long_single_end},
            character_id="char_f",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert norm_end is not None
        assert len(norm_end["purpose"]) <= 120
        assert "主动发消息提醒用户吃药" in norm_end["purpose"]

        # P1-02-C: 122-char boundary case where `提醒用户` ends at char 120 and action body "吃药"
        # sits at 120..122 MUST retain full "提醒用户吃药" without clipping "吃药"!
        long_single_122 = "核对采购清单和厨房物品" * 10 + "确认一切妥当" + "提醒用户吃药"
        assert len(long_single_122) == 122
        norm_122 = normalize_promise_item(
            {"local_date": "2026-12-25", "trigger_time": "09:00", "purpose": long_single_122},
            character_id="char_f",
            tz=SHANGHAI,
            now_utc=now_utc,
        )
        assert norm_122 is not None
        assert len(norm_122["purpose"]) <= 120
        assert "提醒用户吃药" in norm_122["purpose"]
    finally:
        await db.close()

