"""Tests for >=1h idle-gap prompt detection, cross-day timestamps, and TTS text filtering (3A)."""

from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import tts as tts_api
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.prompt.composer import (
    IDLE_GAP_THRESHOLD_SECONDS,
    PromptComposer,
    _format_local_hhmm,
    format_idle_gap_hint,
)
from app.prompt.templates import AETHER_LIVE_BLOCK_RE, split_system_like_aether_8320
from app.runtime import AppContainer
from app.tts.base import (
    DEFAULT_TTS_TEXT_FILTER,
    MAX_CUSTOM_REGEXES,
    MAX_CUSTOM_REGEX_LENGTH,
    has_speakable_content,
    normalize_tts_text_filter,
    preprocess_tts_text,
)
from app.tts.cache import DEFAULT_TTS_CONFIG, TTS_CONFIG_KEY, TTSCacheService

TEST_PASSWORD = "FilterGapTestPassword!2026"


# ---------------------------------------------------------------------------
# Ephemeral real local HTTP mock server for Fish Audio (/v1/tts)
# ---------------------------------------------------------------------------


class _LocalFishServer:
    """Real local TCP HTTP server capturing exact upstream Fish Audio payloads."""

    def __init__(
        self,
        handler_fn: Callable[[dict[str, Any], dict[str, str]], tuple[int, bytes, dict[str, str]]] | None = None,
    ) -> None:
        self._handler_fn = handler_fn or self._default_handler
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw_body.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with outer._lock:
                    outer.requests.append({"path": self.path, "headers": hdrs, "body": payload})
                status, body, resp_headers = outer._handler_fn(payload, hdrs)
                self.send_response(status)
                for hk, hv in resp_headers.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @staticmethod
    def _default_handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, bytes, dict[str, str]]:
        return 200, f"OggS::{payload.get('text', '')}".encode("utf-8"), {"Content-Type": "audio/ogg"}

    def __enter__(self) -> _LocalFishServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


def _build_tts_app(tmp_path: Path) -> FastAPI:
    cfg = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()
        tts_service = TTSCacheService(db=db, settings=cfg, secrets=secrets)

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            tts_service=tts_service,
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
    app.include_router(tts_api.router)
    return app


def _login(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/login",
        json={"password": TEST_PASSWORD, "device_name": "pytest-filter-gap", "issue_token": True},
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


# ===========================================================================
# Part 1: PromptComposer >=1h idle-gap detection, cross-day prefix & byte-0 KV
# ===========================================================================


def test_format_idle_gap_hint_pure_function() -> None:
    assert IDLE_GAP_THRESHOLD_SECONDS == 3600.0

    # Below threshold / invalid -> empty string
    for sub_threshold in (-100.0, 0.0, 59.0, 1800.0, 3599.9, float("nan"), float("inf"), float("-inf")):
        assert format_idle_gap_hint(sub_threshold) == ""
        assert format_idle_gap_hint(sub_threshold, for_live_state=True) == ""

    # Hours range [1h, 24h)
    assert format_idle_gap_hint(3600) == "[距上条对话已过 1 小时，以上为历史消息]"
    assert format_idle_gap_hint(3 * 3600 + 1800) == "[距上条对话已过 3 小时，以上为历史消息]"
    assert format_idle_gap_hint(23 * 3600 + 3599) == "[距上条对话已过 23 小时，以上为历史消息]"
    assert (
        format_idle_gap_hint(5 * 3600, for_live_state=True)
        == "时间间隔提示：距上次对话已过 5 小时，以上对话均为历史消息。"
    )

    # Days range >= 24h
    assert format_idle_gap_hint(86400) == "[距上条对话已过 1 天，以上为历史消息]"
    assert format_idle_gap_hint(2 * 86400 + 7200) == "[距上条对话已过 2 天，以上为历史消息]"
    assert (
        format_idle_gap_hint(3 * 86400, for_live_state=True)
        == "时间间隔提示：距上次对话已过 3 天，以上对话均为历史消息。"
    )

    # Guarantee single-line (no blank lines breaking dynamic block flattening)
    assert "\n" not in format_idle_gap_hint(7200)
    assert "\n" not in format_idle_gap_hint(7200, for_live_state=True)


def test_format_local_hhmm_cross_day_timezone_boundary() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    # Local "today" is 2026-05-12; timestamps always stay midnight-stable MM-DD HH:MM for KV cache
    ref_today = datetime(2026, 5, 12, 9, 0, tzinfo=tz).date()

    # 2026-05-11T16:30:00Z == 2026-05-12 00:30 CST -> 05-12 00:30
    assert _format_local_hhmm("2026-05-11T16:30:00Z", tz, reference_local_date=ref_today) == "05-12 00:30"
    # 2026-05-11T15:30:00Z == 2026-05-11 23:30 CST -> 05-11 23:30 (unchanged across midnight)
    assert _format_local_hhmm("2026-05-11T15:30:00Z", tz, reference_local_date=ref_today) == "05-11 23:30"
    # Without reference_local_date, same midnight-stable MM-DD HH:MM
    assert _format_local_hhmm("2026-05-11T15:30:00Z", tz) == "05-11 23:30"


@pytest.mark.asyncio
async def test_prompt_composer_idle_gaps_cross_day_and_byte0_kv_preservation(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "composer_data", admin_password=TEST_PASSWORD)
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    await run_migrations(db)

    raw_persona = "  【原样人设】你是{{char}}，陪着{{user}}住在海边小镇。\n\n绝不改动第 0 字节！  "
    try:
        now_init = utc_now_iso()
        await db.set_config("system_timezone", "Asia/Shanghai")
        await db.set_config("user_persona", {"name": "林阳", "description": "喜欢看海与喝咖啡。"})
        await db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("char_a", "小满", raw_persona, now_init, now_init),
        )
        await db.execute_write(
            """
            INSERT INTO character_states (character_id, room_id, activity_text, mood_updated_at, updated_at)
            VALUES ('char_a', 'home_living', '在客厅看书', ?, ?)
            """,
            (now_init, now_init),
        )

        composer = PromptComposer(db, cfg)
        tz = ZoneInfo("Asia/Shanghai")
        # Current time: 2026-05-12 15:00 CST (07:00 UTC)
        now_utc = datetime(2026, 5, 12, 15, 0, tzinfo=tz).astimezone(timezone.utc)

        # Case 1: Cross-day messages + 3h gap + user JUST sent a message (now_utc)
        t_yesterday = datetime(2026, 5, 11, 22, 15, tzinfo=tz).astimezone(timezone.utc)
        t_morning_1 = datetime(2026, 5, 12, 11, 30, tzinfo=tz).astimezone(timezone.utc)
        t_morning_2 = datetime(2026, 5, 12, 11, 45, tzinfo=tz).astimezone(timezone.utc)  # 15m after morning_1
        t_now_msg = now_utc  # 3h15m after morning_2

        history_with_new_turn = [
            {
                "id": 1,
                "channel": "in_person",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "place_name": "主角的家",
                "room_name": "客厅",
                "content": "昨晚聊得好开心，先睡啦。",
                "created_at": t_yesterday.isoformat().replace("+00:00", "Z"),
            },
            {
                "id": 2,
                "channel": "in_person",
                "sender_type": "character",
                "sender_id": "char_a",
                "visible_char_ids": ["char_a"],
                "place_name": "主角的家",
                "room_name": "客厅",
                "content": "早安呀，昨晚睡得好吗？",
                "created_at": t_morning_1.isoformat().replace("+00:00", "Z"),
            },
            {
                "id": 3,
                "channel": "in_person",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "place_name": "主角的家",
                "room_name": "客厅",
                "content": "睡得很香！",
                "created_at": t_morning_2.isoformat().replace("+00:00", "Z"),
            },
            {
                "id": 4,
                "channel": "in_person",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "place_name": "主角的家",
                "room_name": "客厅",
                "content": "我忙完下午回客厅啦。",
                "created_at": t_now_msg.isoformat().replace("+00:00", "Z"),
            },
        ]

        composed_active = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            history_messages=history_with_new_turn,
            now_utc=now_utc,
        )

        # Verify byte-0 persona untouched
        expected_persona = raw_persona.replace("{{user}}", "林阳").replace("{{char}}", "小满")
        assert composed_active.system_prompt.startswith(expected_persona)

        # Verify roles strictly in {"user", "assistant"}
        assert all(m["role"] in ("user", "assistant") for m in composed_active.messages)
        # Msg 0 (yesterday): midnight-stable MM-DD HH:MM prefix
        assert "[05-11 22:15 · 主角的家·客厅当面] 昨晚聊得好开心，先睡啦。" in composed_active.messages[0]["content"]
        # Msg 1 (assistant self message, 13h15m after yesterday): gap divider preserved, NO [MM-DD HH:MM · ...] prefix!
        assert "[距上条对话已过 13 小时，以上为历史消息]\n早安呀，昨晚睡得好吗？" == (
            composed_active.messages[1]["content"]
        )
        # Msg 2 & Msg 3 merged as consecutive user messages (midnight-stable MM-DD HH:MM):
        #   - 11:45 is only 15 min after 11:30 -> NO divider before 11:45
        #   - 15:00 is 3h15m after 11:45 -> divider right before 15:00
        merged_user_tail = composed_active.messages[2]["content"]
        assert merged_user_tail.startswith("[05-12 11:45 · 主角的家·客厅当面] 睡得很香！")
        assert "\n[距上条对话已过 3 小时，以上为历史消息]\n[05-12 15:00 · 主角的家·客厅当面] 我忙完下午回客厅啦。" in merged_user_tail
        assert "\n\n" not in merged_user_tail

        # Latest message is at now_utc (0s gap) -> <live_state> must NOT emit tail idle hint
        static_active, live_active = split_system_like_aether_8320(composed_active.system_prompt)
        live_state_active = next(b for b in live_active if b.startswith("<live_state>"))
        assert "时间间隔提示：" not in live_state_active

        # Case 2: Room has been idle for 5 hours (no fresh message yet) -> <live_state> appends idle hint
        t_idle_last = now_utc - timedelta(hours=5, minutes=20)
        history_idle = [
            {
                "id": 10,
                "channel": "in_person",
                "sender_type": "character",
                "sender_id": "char_a",
                "visible_char_ids": ["char_a"],
                "place_name": "主角的家",
                "room_name": "客厅",
                "content": "上午茶泡好啦。",
                "created_at": t_idle_last.isoformat().replace("+00:00", "Z"),
            }
        ]
        composed_idle = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            history_messages=history_idle,
            now_utc=now_utc,
        )
        static_idle, live_idle = split_system_like_aether_8320(composed_idle.system_prompt)
        live_state_idle = next(b for b in live_idle if b.startswith("<live_state>"))
        assert "\n\n" not in live_state_idle
        assert AETHER_LIVE_BLOCK_RE.match(live_state_idle)
        assert live_state_idle.endswith(
            "时间间隔提示：距上次对话已过 5 小时，以上对话均为历史消息。\n</live_state>"
        )

        # Case 3: Idle for 2 days -> "2 天" in <live_state> AND byte-for-byte identical static_prefix!
        t_two_days_ago = now_utc - timedelta(days=2, hours=4)
        history_two_days = [
            {
                "id": 11,
                "channel": "in_person",
                "sender_type": "user",
                "sender_id": "user",
                "visible_char_ids": ["char_a"],
                "place_name": "主角的家",
                "room_name": "客厅",
                "content": "前天我们在这聊过。",
                "created_at": t_two_days_ago.isoformat().replace("+00:00", "Z"),
            }
        ]
        composed_days = await composer.build(
            character_id="char_a",
            channel="in_person",
            room_id="home_living",
            history_messages=history_two_days,
            now_utc=now_utc,
        )
        static_days, live_days = split_system_like_aether_8320(composed_days.system_prompt)
        live_state_days = next(b for b in live_days if b.startswith("<live_state>"))
        assert "时间间隔提示：距上次对话已过 2 天，以上对话均为历史消息。" in live_state_days
        assert "\n\n" not in live_state_days
        assert "[05-10 11:00 · 主角的家·客厅当面] 前天我们在这聊过。" == composed_days.messages[0]["content"]

        # KV Cache guarantee: static_prefix is 100% byte-for-byte identical across all 3 builds!
        assert static_active == static_idle == static_days
        assert static_active.startswith(expected_persona)
    finally:
        await db.close()


# ===========================================================================
# Part 2: TTS Text Filter pure unit tests (base.py)
# ===========================================================================


def test_normalize_tts_text_filter_defaults_and_validation() -> None:
    d1 = normalize_tts_text_filter(None)
    d2 = normalize_tts_text_filter(None)
    assert d1 == DEFAULT_TTS_TEXT_FILTER
    assert d1["custom_regexes"] is not d2["custom_regexes"]

    # Partial dict preserves other defaults & preserves custom regex verbatim (no strip)
    partial = normalize_tts_text_filter(
        {
            "strip_cn_quotes": False,
            "strip_asterisks": True,
            "custom_regexes": ["", "   ", r" \(注\)"],
        }
    )
    assert partial["enabled"] is True
    assert partial["strip_cn_quotes"] is False
    assert partial["strip_asterisks"] is True
    assert partial["custom_regexes"] == [r" \(注\)"]

    # Rejects non-dict / non-bool / non-list / non-str
    with pytest.raises(ValueError, match="对象"):
        normalize_tts_text_filter("bad")
    with pytest.raises(ValueError, match="布尔值"):
        normalize_tts_text_filter({"enabled": "false"})
    with pytest.raises(ValueError, match="数组"):
        normalize_tts_text_filter({"custom_regexes": r"\d+"})
    with pytest.raises(ValueError, match="字符串"):
        normalize_tts_text_filter({"custom_regexes": [123]})

    # Rejects invalid regex syntax with Chinese message
    with pytest.raises(ValueError, match="语法无效"):
        normalize_tts_text_filter({"custom_regexes": ["[unclosed"]})

    # Rejects > MAX_CUSTOM_REGEXES
    with pytest.raises(ValueError, match=f"最多支持 {MAX_CUSTOM_REGEXES}"):
        normalize_tts_text_filter({"custom_regexes": [f"rule_{i}" for i in range(MAX_CUSTOM_REGEXES + 1)]})

    # Rejects regex > MAX_CUSTOM_REGEX_LENGTH
    with pytest.raises(ValueError, match=f"最多 {MAX_CUSTOM_REGEX_LENGTH}"):
        normalize_tts_text_filter({"custom_regexes": ["a" * (MAX_CUSTOM_REGEX_LENGTH + 1)]})


def test_preprocess_tts_text_all_rules_emotion_tags_media_and_code_protection() -> None:
    # 1) Full RP narration with nested CN parens, EN parens, CN quotes, angle brackets, square CN, emotion tags
    rp_text = (
        "(whispering) （轻轻把热茶递过来（手微微发抖））"
        "晚安呀，早点休息哦。"
        "(微笑点头) <心里其实有点舍不得> ＜明天再见吧＞ "
        "【白桃偷偷记在心里】 “这是引号里不读的内容” [sigh]"
    )
    out_s2 = preprocess_tts_text(rp_text, "s2.1-pro")
    assert out_s2 == "[whispering] 晚安呀，早点休息哦。 [sigh]"

    out_drama3 = preprocess_tts_text(rp_text, "drama-3")
    assert out_drama3 == "[whispering] 晚安呀，早点休息哦。 [sigh]"

    # speech-1.6 keeps parenthesized emotion tag
    out_legacy = preprocess_tts_text(rp_text, "speech-1.6")
    assert out_legacy == "(whispering) 晚安呀，早点休息哦。 [sigh]"

    # 2) Disabling preserve_emotion_tags strips (whispering) when strip_en_parens=True
    out_no_emo = preprocess_tts_text(
        "(whispering) （动作）你好呀",
        "s2.1-pro",
        {"preserve_emotion_tags": False, "strip_en_parens": True},
    )
    assert out_no_emo == "你好呀"

    # 3) Single-line non-greedy quote protection (unclosed “ on line 1 does NOT swallow line 2)
    unclosed_quote = "“忘了闭合引号\n第二行正常台词！"
    out_unclosed = preprocess_tts_text(unclosed_quote, "s2.1-pro")
    assert "第二行正常台词！" in out_unclosed

    # 4) Optional strip_en_quotes & strip_asterisks toggles
    opt_text = '他说 "ignore me" 然后 *轻轻挥手* **用力点头** 再见！'
    # Default: en_quotes=False, asterisks=False -> both preserved
    assert '"ignore me"' in preprocess_tts_text(opt_text, "s2.1-pro")
    assert "*轻轻挥手*" in preprocess_tts_text(opt_text, "s2.1-pro")
    # Enabled: both stripped cleanly
    out_opt = preprocess_tts_text(
        opt_text,
        "s2.1-pro",
        {"strip_en_quotes": True, "strip_asterisks": True},
    )
    assert out_opt == "他说 然后 再见！"

    # 5) Custom regexes applied cleanly after built-in strips
    out_custom = preprocess_tts_text(
        "(whispering) 旁白：海风吹过。 正文在这里 #TAG123",
        "s2.1-pro",
        {"custom_regexes": [r"旁白：[^。]*。", r"#\w+"]},
    )
    assert out_custom == "[whispering] 正文在这里"

    # 6) Built-in media / control blocks stripped UNCONDITIONALLY even when text_filter.enabled=False!
    media_text = (
        '<draw prompt="sunset">画一张海边晚霞</draw>'
        '<image id="1">图片描述</image>'
        '<image src="x" />'
        "<thought>内部思考过程\n含换行 `code`</thought>"
        "<think>hidden reasoning</think>"
        "[IMG:img_001][IMAGE:img_002][SILENT]"
        "![海边](https://example.com/sea.png)"
        "（保留这条括号描写）你好呀！(whispering)"
    )
    out_disabled = preprocess_tts_text(media_text, "s2.1-pro", {"enabled": False})
    assert out_disabled == "（保留这条括号描写）你好呀！[whispering]"
    for forbidden in ("draw", "image", "thought", "think", "IMG", "SILENT", "example.com"):
        assert forbidden not in out_disabled

    # 7) Markdown code spans & fenced blocks preserved verbatim
    code_sample = "(whispering) 小声告诉你，代码 `(keep)` 不要改哦"
    assert preprocess_tts_text(code_sample, "s2.1-pro") == "[whispering] 小声告诉你，代码 `(keep)` 不要改哦"

    # 8) Orphan punctuation & whitespace cleanup
    messy = "（微笑着抬头），今天天气真好！（转身望向窗外）。\n（叹气）。\n（点头），走吧！"
    assert preprocess_tts_text(messy, "s2.1-pro") == "今天天气真好！\n走吧！"

    # 9) Empty / all-action / emotion-only / media-only -> "" and has_speakable_content False
    empty_cases = [
        "",
        "   \n\t ",
        "（轻轻叹了口气，转身离开房间。）",
        "(whispering) （悄悄看了你一眼）<好紧张>【别被发现】……",
        "(whispering) [sigh] ……？！",
        "<draw>cat</draw><thought>abc</thought>[SILENT]",
        "“全在中文双引号里的内容”",
    ]
    for case in empty_cases:
        cleaned = preprocess_tts_text(case, "s2.1-pro")
        assert cleaned == "", f"Expected empty string for {case!r}, got {cleaned!r}"
        assert has_speakable_content(cleaned) is False

    assert has_speakable_content("嗯") is True
    assert has_speakable_content("[whispering] 晚安") is True
    assert has_speakable_content("[whispering] (sigh)") is False
    assert has_speakable_content("……！？，。") is False


# ===========================================================================
# Part 3: API (/api/tts/config, /api/tts/preview-text, /api/tts/synthesize)
#         & TTSCacheService end-to-end verification
# ===========================================================================


def test_tts_preview_endpoint_config_persistence_and_real_upstream_cleaning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _build_tts_app(tmp_path)

    with _LocalFishServer() as mock_fish, TestClient(app) as client:
        # 1) Preview endpoint strictly enforces auth
        assert client.post("/api/tts/preview-text", json={"text": "你好"}).status_code == 401

        headers = _login(client)

        # 2) Legacy DB config lacking text_filter automatically inherits DEFAULT_TTS_TEXT_FILTER
        container: AppContainer = app.state.container
        assert DEFAULT_TTS_CONFIG["text_filter"] == DEFAULT_TTS_TEXT_FILTER

        async def _seed_legacy_cfg() -> None:
            await container.db.set_config(
                TTS_CONFIG_KEY,
                {
                    "enabled": True,
                    "provider": "fish_audio",
                    "base_url": mock_fish.base_url,
                    "api_key_enc": container.secrets.encrypt("sk-fish-filter-test"),
                    "model_id": "s2.1-pro",
                    "format": "ogg",
                    "speed": 1.0,
                    "volume": 0.0,
                },
            )

        assert client.portal is not None
        client.portal.call(_seed_legacy_cfg)

        cfg0 = client.get("/api/tts/config", headers=headers)
        assert cfg0.status_code == 200
        assert cfg0.json()["text_filter"] == DEFAULT_TTS_TEXT_FILTER

        # 3) PUT /api/tts/config rejects invalid custom regex with 400 ERR_INVALID_TTS_FILTER
        bad_cfg = client.put(
            "/api/tts/config",
            headers=headers,
            json={"text_filter": {"custom_regexes": ["(broken"]}},
        )
        assert bad_cfg.status_code == 400
        assert bad_cfg.json()["error"]["code"] == "ERR_INVALID_TTS_FILTER"

        # 4) POST /api/tts/preview-text performs zero external calls & reflects draft overrides
        sample = "(whispering) （轻轻抱住你）晚安呀！<好开心>【别走】“引号内容”"
        prev1 = client.post(
            "/api/tts/preview-text",
            headers=headers,
            json={"text": sample},
        )
        assert prev1.status_code == 200, prev1.text
        p1 = prev1.json()
        assert p1 == {
            "original_text": sample,
            "processed_text": "[whispering] 晚安呀！",
            "has_speakable_content": True,
            "model_id": "s2.1-pro",
        }
        assert len(mock_fish.requests) == 0

        # Draft override without saving: keep cn_quotes & target speech-1.6
        prev2 = client.post(
            "/api/tts/preview-text",
            headers=headers,
            json={
                "text": sample,
                "model_id": "speech-1.6",
                "text_filter": {"strip_cn_quotes": False},
            },
        )
        assert prev2.status_code == 200
        p2 = prev2.json()
        assert p2["processed_text"] == "(whispering) 晚安呀！“引号内容”"
        assert p2["has_speakable_content"] is True
        assert p2["model_id"] == "speech-1.6"

        # Preview on all-action text reports has_speakable_content=False
        prev_empty = client.post(
            "/api/tts/preview-text",
            headers=headers,
            json={"text": "(whispering) （只是安静地看着你）<心声>"},
        )
        assert prev_empty.status_code == 200
        assert prev_empty.json()["processed_text"] == ""
        assert prev_empty.json()["has_speakable_content"] is False

        # Preview rejects invalid draft regex with 400 ERR_INVALID_TTS_FILTER
        prev_bad = client.post(
            "/api/tts/preview-text",
            headers=headers,
            json={"text": "你好", "text_filter": {"custom_regexes": ["[bad"]}},
        )
        assert prev_bad.status_code == 400
        assert prev_bad.json()["error"]["code"] == "ERR_INVALID_TTS_FILTER"
        assert len(mock_fish.requests) == 0

        # 5) POST /api/tts/synthesize sends CLEANED speakable_text (NOT raw text!) to upstream Fish Audio!
        synth1 = client.post(
            "/api/tts/synthesize",
            headers=headers,
            json={"text": "(whispering) （把热可可推过来）快趁热喝吧！<小心烫>【今天好冷】"},
        )
        assert synth1.status_code == 200, synth1.text
        s1 = synth1.json()
        assert s1["cached"] is False
        assert s1["adapted_text"] == "[whispering] 快趁热喝吧！"
        assert len(mock_fish.requests) == 1
        assert mock_fish.requests[0]["body"]["text"] == "[whispering] 快趁热喝吧！"

        # Different narration/action around the EXACT same speakable line hits content_hash cache (0 new calls!)
        synth2 = client.post(
            "/api/tts/synthesize",
            headers=headers,
            json={"text": "(whispering) （换了个姿势微笑）快趁热喝吧！【另一段心理】"},
        )
        assert synth2.status_code == 200
        s2 = synth2.json()
        assert s2["cached"] is True
        assert s2["asset_id"] == s1["asset_id"]
        assert len(mock_fish.requests) == 1

        # 6) All-action / empty-after-filter message MUST return 400 ERR_TTS_NO_SPEAKABLE_TEXT,
        #    log INFO (not silent), and make ZERO requests to Fish Audio!
        with caplog.at_level(logging.INFO, logger="app.tts.cache"):
            synth_empty = client.post(
                "/api/tts/synthesize",
                headers=headers,
                json={"text": "(whispering) （轻轻合上门，一言不发）<draw>cozy room</draw>【安静】"},
            )
        assert synth_empty.status_code == 400
        assert synth_empty.json()["error"]["code"] == "ERR_TTS_NO_SPEAKABLE_TEXT"
        assert len(mock_fish.requests) == 1  # Strictly zero extra upstream calls!
        assert any("no speakable content" in rec.message for rec in caplog.records)

        # 7) Updating text_filter persists & changes content_hash so upstream receives newly allowed text
        upd = client.put(
            "/api/tts/config",
            headers=headers,
            json={
                "text_filter": {
                    "strip_cn_parens": False,
                    "custom_regexes": [r"#SKIP\d+"],
                }
            },
        )
        assert upd.status_code == 200
        assert upd.json()["text_filter"]["strip_cn_parens"] is False
        assert upd.json()["text_filter"]["custom_regexes"] == [r"#SKIP\d+"]

        synth3 = client.post(
            "/api/tts/synthesize",
            headers=headers,
            json={"text": "（保留括号）快趁热喝吧！#SKIP99"},
        )
        assert synth3.status_code == 200
        s3 = synth3.json()
        assert s3["cached"] is False
        assert s3["asset_id"] != s1["asset_id"]
        assert len(mock_fish.requests) == 2
        assert mock_fish.requests[1]["body"]["text"] == "（保留括号）快趁热喝吧！"
