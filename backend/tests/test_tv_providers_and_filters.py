"""Unit tests for TV SSRF safety, media tokens, text filters, and pure-HTTP source resolvers."""

from __future__ import annotations

import gzip
import hashlib
import json
import socket
import time
import zlib
from urllib.parse import parse_qs, quote, urlencode, urlsplit

import httpx
import pytest

from app.config import AppError
from app.tv.models import (
    ERR_TV_MEDIA_TOKEN_INVALID,
    ERR_TV_PAYLOAD_TOO_LARGE,
    ERR_TV_SSRF_BLOCKED,
    ERR_TV_UNSUPPORTED_SOURCE,
    TimelineCue,
)
from app.tv.providers import (
    BILIBILI_DESKTOP_UA,
    TvSourceResolver,
    build_bilibili_iframe_url,
    detect_source_kind,
    extract_router_data_json,
    get_wbi_mixin_key,
    normalize_or_extract_source_url,
    sign_wbi_params,
)
from app.tv.safety import (
    BILIBILI_MEDIA_HOST_SUFFIXES,
    DOUYIN_MEDIA_HOST_SUFFIXES,
    SAFE_COVER_HOST_SUFFIXES,
    EndpointRiskGate,
    MediaTokenSigner,
    detect_raster_image_mime,
    detect_vision_refusal_or_blind_guess,
    is_public_ip,
    resolve_and_validate_url,
    safe_fetch_bytes,
)
from app.tv.text_filters import (
    filter_danmaku,
    parse_bilibili_danmaku_xml,
    parse_srt_or_vtt,
    strip_ad_segments,
    validate_bilibili_ai_subtitle,
)


def _mock_dns_map(monkeypatch: pytest.MonkeyPatch, mapping: dict[str, list[str]]) -> None:
    """Monkeypatch ``socket.getaddrinfo`` deterministically for offline SSRF & provider tests."""

    def _fake_getaddrinfo(host: str, port: int, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0):
        norm = str(host).strip().lower().rstrip(".")
        if norm not in mapping:
            raise socket.gaierror(f"mock DNS miss for {host}")
        results = []
        for ip in mapping[norm]:
            if ":" in ip:
                results.append((socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip, int(port), 0, 0)))
            else:
                results.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port))))
        return results

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)


# ==============================================================================
# 1. safety.py: IP validation, SSRF, pinned-IP fetch, raster MIME, tokens, risk
# ==============================================================================


@pytest.mark.parametrize(
    "ip_str,expected",
    [
        # Public IPv4 & IPv6
        ("8.8.8.8", True),
        ("1.1.1.1", True),
        ("93.184.216.34", True),
        ("2606:2800:220:1:248:1893:25c8:1946", True),
        ("2400:3200::1", True),
        ("::ffff:8.8.8.8", True),
        # Blocked IPv4: loopback, RFC1918, link-local, CGNAT, unspecified, multicast, reserved
        ("127.0.0.1", False),
        ("127.255.255.254", False),
        ("10.0.0.1", False),
        ("172.16.0.1", False),
        ("172.31.255.254", False),
        ("192.168.1.1", False),
        ("169.254.169.254", False),
        ("100.64.0.1", False),
        ("100.127.255.254", False),
        ("0.0.0.0", False),
        ("224.0.0.1", False),
        ("240.0.0.1", False),
        ("255.255.255.255", False),
        ("203.0.113.10", False),
        # Blocked IPv6: loopback, unspecified, ULA, link-local, scoped, multicast, tunnels, mapped private
        ("::1", False),
        ("::", False),
        ("fc00::1", False),
        ("fd12:3456::1", False),
        ("fe80::1", False),
        ("fe80::1%eth0", False),
        ("ff02::1", False),
        ("2001::1", False),
        ("2002:0a00:0001::1", False),
        ("64:ff9b::127.0.0.1", False),
        ("::ffff:127.0.0.1", False),
        ("::ffff:10.0.0.1", False),
        ("::ffff:169.254.169.254", False),
        ("::ffff:100.64.0.1", False),
        ("0:0:0:0:0:ffff:7f00:0001", False),
        # Malformed
        ("", False),
        ("not-an-ip", False),
        ("127.1", False),
        ("0x7f000001", False),
    ],
)
def test_is_public_ip_matrix(ip_str: str, expected: bool) -> None:
    assert is_public_ip(ip_str) is expected


async def test_resolve_and_validate_url_blocks_ssrf_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "mixed.example.com": ["93.184.216.34", "10.0.0.5"],
            "mixed-cgnat.example.com": ["93.184.216.34", "100.64.1.2"],
            "mixed-v6ll.example.com": ["93.184.216.34", "fe80::1"],
            "mixed-mapped.example.com": ["93.184.216.34", "::ffff:169.254.169.254"],
            "evilbilivideo.com": ["93.184.216.34"],
            "public.example.com": ["2606:2800:220:1:248:1893:25c8:1946", "93.184.216.34"],
            "v6only.example.com": ["2606:2800:220:1:248:1893:25c8:1946"],
            "upos-sz-mirror.bilivideo.com": ["116.207.118.10"],
        },
    )

    blocked_urls = [
        "file:///etc/passwd",
        "ftp://public.example.com/a.mp4",
        "javascript:alert(1)",
        "https://user:pass@public.example.com/video.mp4",
        "http://127.0.0.1/admin",
        "http://[::1]/admin",
        "http://[::ffff:127.0.0.1]/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.10/internal",
        "http://localhost/secret",
        "http://service.internal/api",
        "https://mixed.example.com/a.mp4",
        "https://mixed-cgnat.example.com/a.mp4",
        "https://mixed-v6ll.example.com/a.mp4",
        "https://mixed-mapped.example.com/a.mp4",
        "https://public.example.com/a\r\nX-Injected: 1",
    ]
    for bad_url in blocked_urls:
        with pytest.raises(AppError) as exc_info:
            await resolve_and_validate_url(bad_url)
        assert exc_info.value.code == ERR_TV_SSRF_BLOCKED
        assert exc_info.value.status_code == 400

    # Suffix spoofing must be rejected
    with pytest.raises(AppError) as exc_info:
        await resolve_and_validate_url(
            "https://evilbilivideo.com/stream.mp4",
            allowed_host_suffixes=BILIBILI_MEDIA_HOST_SUFFIXES,
        )
    assert exc_info.value.code == ERR_TV_SSRF_BLOCKED

    # Valid allowlisted subdomain passes and prefers IPv4
    ip, host, port = await resolve_and_validate_url(
        "https://upos-sz-mirror.bilivideo.com/stream.mp4",
        allowed_host_suffixes=BILIBILI_MEDIA_HOST_SUFFIXES,
    )
    assert (ip, host, port) == ("116.207.118.10", "upos-sz-mirror.bilivideo.com", 443)

    # Dual-stack prefers IPv4; IPv6-only returns IPv6
    assert await resolve_and_validate_url("https://public.example.com:8443/v.mp4") == (
        "93.184.216.34",
        "public.example.com",
        8443,
    )
    assert await resolve_and_validate_url("https://v6only.example.com/v.mp4") == (
        "2606:2800:220:1:248:1893:25c8:1946",
        "v6only.example.com",
        443,
    )


async def test_safe_fetch_bytes_pins_ip_sni_and_blocks_private_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "short.example.com": ["93.184.216.10"],
            "cdn.example.com": ["93.184.216.20"],
            "v6.example.com": ["2606:2800:220:1:248:1893:25c8:1946"],
        },
    )

    seen_requests: list[httpx.Request] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_requests.append(req)
        if req.headers.get("host") == "short.example.com" and req.url.path == "/to-private":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        if req.headers.get("host") == "short.example.com" and req.url.path == "/to-cdn":
            return httpx.Response(302, headers={"Location": "https://cdn.example.com/ok.bin"})
        if req.headers.get("host") == "short.example.com" and req.url.path == "/loop":
            return httpx.Response(302, headers={"Location": "https://short.example.com/loop"})
        if req.headers.get("host") == "cdn.example.com" and req.url.path == "/huge-declared":
            return httpx.Response(200, headers={"Content-Length": "9999999"}, content=b"small")
        if req.headers.get("host") == "cdn.example.com" and req.url.path == "/huge-stream":
            return httpx.Response(200, content=b"x" * 2048)
        if req.headers.get("host") == "cdn.example.com" and req.url.path == "/ok.bin":
            return httpx.Response(200, headers={"Content-Type": "application/octet-stream"}, content=b"hello-tv")
        if req.headers.get("host") == "v6.example.com":
            return httpx.Response(200, headers={"Content-Type": "text/plain"}, content=b"v6-ok")
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)

    # 1. Valid redirect pins IP, sets Host & SNI, and strips Cookie across hosts
    data, ct, final_url = await safe_fetch_bytes(
        "https://short.example.com/to-cdn",
        headers={"Cookie": "secret=1", "Authorization": "Bearer abc", "User-Agent": "TestUA"},
        transport=transport,
    )
    assert data == b"hello-tv"
    assert ct == "application/octet-stream"
    assert final_url == "https://cdn.example.com/ok.bin"
    assert len(seen_requests) == 2
    assert seen_requests[0].url.host == "93.184.216.10"
    assert seen_requests[0].headers["host"] == "short.example.com"
    assert seen_requests[0].extensions["sni_hostname"] == "short.example.com"
    assert seen_requests[0].headers.get("cookie") == "secret=1"
    assert seen_requests[1].url.host == "93.184.216.20"
    assert seen_requests[1].headers["host"] == "cdn.example.com"
    assert seen_requests[1].extensions["sni_hostname"] == "cdn.example.com"
    assert "cookie" not in seen_requests[1].headers
    assert "authorization" not in seen_requests[1].headers
    assert seen_requests[1].headers.get("user-agent") == "TestUA"

    # 2. IPv6 pinned URL wraps IPv6 address in brackets
    seen_requests.clear()
    data_v6, _ct, _url = await safe_fetch_bytes("https://v6.example.com/ping", transport=transport)
    assert data_v6 == b"v6-ok"
    assert seen_requests[0].url.host == "2606:2800:220:1:248:1893:25c8:1946"
    assert seen_requests[0].extensions["sni_hostname"] == "v6.example.com"

    # 3. Redirect to link-local metadata IP is blocked BEFORE connecting to hop 1
    seen_requests.clear()
    with pytest.raises(AppError) as exc_info:
        await safe_fetch_bytes("https://short.example.com/to-private", transport=transport)
    assert exc_info.value.code == ERR_TV_SSRF_BLOCKED
    assert len(seen_requests) == 1

    # 4. Redirect loop capped at max_redirects
    with pytest.raises(AppError) as exc_info:
        await safe_fetch_bytes("https://short.example.com/loop", max_redirects=2, transport=transport)
    assert exc_info.value.code == ERR_TV_SSRF_BLOCKED

    # 5. Size limits enforced on both declared Content-Length and streamed chunks
    with pytest.raises(AppError) as exc_info:
        await safe_fetch_bytes("https://cdn.example.com/huge-declared", max_bytes=1024, transport=transport)
    assert exc_info.value.code == ERR_TV_PAYLOAD_TOO_LARGE
    assert exc_info.value.status_code == 413

    with pytest.raises(AppError) as exc_info:
        await safe_fetch_bytes("https://cdn.example.com/huge-stream", max_bytes=1024, transport=transport)
    assert exc_info.value.code == ERR_TV_PAYLOAD_TOO_LARGE
    assert exc_info.value.status_code == 413


def test_detect_raster_image_mime_and_vision_refusal() -> None:
    assert detect_raster_image_mime(b"\x89PNG\r\n\x1a\n\x00\x00") == "image/png"
    assert detect_raster_image_mime(b"\xff\xd8\xff\xe0\x00\x10JFIF") == "image/jpeg"
    assert detect_raster_image_mime(b"GIF89a\x01\x00\x01\x00") == "image/gif"
    assert detect_raster_image_mime(b"RIFF\x24\x00\x00\x00WEBPVP8 ") == "image/webp"

    # Reject SVG, XML, HTML, short/empty
    assert detect_raster_image_mime(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>") is None
    assert detect_raster_image_mime(b"<?xml version='1.0'?><svg/>") is None
    assert detect_raster_image_mime(b"<!DOCTYPE html><html><body>hi</body></html>") is None
    assert detect_raster_image_mime(b"") is None
    assert detect_raster_image_mime(b"abc") is None

    # Vision refusal / blind-guess detection
    assert detect_vision_refusal_or_blind_guess("") is True
    assert detect_vision_refusal_or_blind_guess("   \n ") is True
    assert detect_vision_refusal_or_blind_guess("抱歉，我无法查看图片内容。") is True
    assert detect_vision_refusal_or_blind_guess("作为纯文本模型，我没有视觉能力。") is True
    assert detect_vision_refusal_or_blind_guess("根据标题推测这个视频应该是在介绍猫咪。") is True
    assert detect_vision_refusal_or_blind_guess("I cannot view images directly.") is True
    assert detect_vision_refusal_or_blind_guess("Based solely on the title, it may be a vlog.") is True
    assert (
        detect_vision_refusal_or_blind_guess("画面中一位厨师正用铁锅翻炒红烧肉，台面上摆着葱姜蒜。")
        is False
    )

    # Exported host allowlists sanity check
    assert "bilivideo.com" in BILIBILI_MEDIA_HOST_SUFFIXES
    assert "douyinvod.com" in DOUYIN_MEDIA_HOST_SUFFIXES
    assert "hdslb.com" in SAFE_COVER_HOST_SUFFIXES


def test_media_token_signer_positive_and_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    signer = MediaTokenSigner(b"unit-test-ephemeral-key-32-bytes!", ttl_seconds=1800)
    cover_tok = signer.issue(kind="cover", resource_id="cover_sha256_abc")
    stream_tok = signer.issue(kind="stream", resource_id="stream_id_99", ttl_seconds=60)

    assert signer.verify(cover_tok, expected_kind="cover") == "cover_sha256_abc"
    assert signer.verify(stream_tok, expected_kind="stream") == "stream_id_99"

    # Cross-kind misuse must fail
    with pytest.raises(AppError) as exc_info:
        signer.verify(cover_tok, expected_kind="stream")
    assert exc_info.value.code == ERR_TV_MEDIA_TOKEN_INVALID
    assert exc_info.value.status_code == 403

    # Tampered signature or payload must fail
    payload_part, sig_part = cover_tok.split(".")
    bad_sig = sig_part[:-1] + ("A" if sig_part[-1] != "A" else "B")
    with pytest.raises(AppError) as exc_info:
        signer.verify(f"{payload_part}.{bad_sig}", expected_kind="cover")
    assert exc_info.value.code == ERR_TV_MEDIA_TOKEN_INVALID

    # Wrong signing key must fail
    other_signer = MediaTokenSigner(b"different-ephemeral-key-32-bytes!", ttl_seconds=1800)
    with pytest.raises(AppError) as exc_info:
        other_signer.verify(cover_tok, expected_kind="cover")
    assert exc_info.value.code == ERR_TV_MEDIA_TOKEN_INVALID

    # Expiry must fail once clock reaches exp
    now[0] += 60.0
    with pytest.raises(AppError) as exc_info:
        signer.verify(stream_tok, expected_kind="stream")
    assert exc_info.value.code == ERR_TV_MEDIA_TOKEN_INVALID

    # Malformed tokens must fail
    for malformed in ("", "no-dot", "a.b.c", ".sig", "payload.", "中文.sig"):
        with pytest.raises(AppError) as exc_info:
            signer.verify(malformed, expected_kind="cover")
        assert exc_info.value.code == ERR_TV_MEDIA_TOKEN_INVALID


def test_endpoint_risk_gate_progressive_backoff() -> None:
    clock = [1000.0]
    gate = EndpointRiskGate(clock=lambda: clock[0])

    assert gate.check_available("bili_playurl") == (True, 0.0)

    # Progressive schedule: 30 -> 60 -> 120 -> 300 -> 300
    expected_steps = [30.0, 60.0, 120.0, 300.0, 300.0]
    for step in expected_steps:
        cooldown = gate.record_failure("bili_playurl", status_code=412)
        assert cooldown == step
        ok, rem = gate.check_available("bili_playurl")
        assert ok is False
        assert rem == pytest.approx(step)
        # Other group stays unaffected
        assert gate.check_available("douyin_resolve") == (True, 0.0)
        clock[0] += step + 1.0
        assert gate.check_available("bili_playurl") == (True, 0.0)

    # Success resets streak back to 30s
    gate.record_success("bili_playurl")
    assert gate.record_failure("bili_playurl", status_code=429) == 30.0


# ==============================================================================
# 2. text_filters.py: Danmaku, ad stripping, AI subtitle guard, SRT/VTT
# ==============================================================================


def test_parse_bilibili_danmaku_xml_deflate_and_xxe_safety() -> None:
    xml_raw = (
        '<?xml version="1.0" encoding="UTF-8"?><i>'
        '<d p="42.5,1,25,16777215,1700000000,0,abc,1">太帅了吧</d>'
        '<d p="12.0,1,25,16777215,1700000000,0,abc,2">哈哈哈哈</d>'
        '<d p="-5.0,1,25,16777215,1700000000,0,abc,3">负时间应丢弃</d>'
        "</i>"
    ).encode("utf-8")

    # Plain XML
    assert parse_bilibili_danmaku_xml(xml_raw) == [(12.0, "哈哈哈哈"), (42.5, "太帅了吧")]

    # Raw deflate (Bilibili /x/v1/dm/list.so format)
    comp = zlib.compressobj(level=6, wbits=-zlib.MAX_WBITS)
    raw_deflate = comp.compress(xml_raw) + comp.flush()
    assert parse_bilibili_danmaku_xml(raw_deflate) == [(12.0, "哈哈哈哈"), (42.5, "太帅了吧")]

    # Standard zlib and gzip
    assert parse_bilibili_danmaku_xml(zlib.compress(xml_raw)) == [(12.0, "哈哈哈哈"), (42.5, "太帅了吧")]
    assert parse_bilibili_danmaku_xml(gzip.compress(xml_raw)) == [(12.0, "哈哈哈哈"), (42.5, "太帅了吧")]

    # XXE / billion laughs DOCTYPE must be rejected
    xxe_xml = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
        b'<i><d p="1.0,1">&lol2;</d></i>'
    )
    assert parse_bilibili_danmaku_xml(xxe_xml) == []

    # Oversized decompression bomb (>8MB) must be rejected safely
    bomb_payload = zlib.compress(b"<d>" + b"A" * (9 * 1024 * 1024) + b"</d>")
    assert parse_bilibili_danmaku_xml(bomb_payload) == []


def test_filter_danmaku_peaks_clustering_and_truncation() -> None:
    entries: list[tuple[float, str]] = []
    # Noise/water entries to filter out
    entries.extend(
        [
            (2.0, "第一"),
            (3.0, "前排"),
            (4.0, "打卡"),
            (5.0, "弹幕护体"),
            (6.0, "空降成功"),
            (7.0, "111"),
            (8.0, "..."),
        ]
    )
    # Window 0 [0-30s]: 10 entries (Peak #1) with laughter variants
    entries.extend([(10.0 + i, "哈哈哈哈") for i in range(4)])
    entries.extend([(15.0 + i, "hhhhh") for i in range(3)])
    entries.extend([(20.0 + i, "233333") for i in range(3)])

    # Window 1 [30-60s]: 9 entries (ADJACENT to window 0 -> must be skipped!)
    entries.extend([(35.0 + i, "相邻窗口高能") for i in range(9)])

    # Window 2 [60-90s]: 8 entries (Peak #2) with Jaccard>=0.6 similar short danmaku
    entries.extend([(62.0 + i, "太帅了吧") for i in range(4)])
    entries.extend([(68.0 + i, "太帅了啊") for i in range(4)])

    # Window 4 [120-150s]: 6 entries (Peak #3)
    entries.extend([(122.0 + i, "前方高能") for i in range(3)])
    entries.extend([(128.0 + i, "前方高能预警") for i in range(3)])

    # Window 6 [180-210s]: 2 entries (4th non-adjacent -> excluded by Top 3)
    entries.extend([(185.0, "结尾彩蛋不错"), (190.0, "背景音乐好听")])

    peaks, summary = filter_danmaku(entries, max_chars=220)

    # Top 3 non-adjacent windows sorted chronologically: [0-30], [60-90], [120-150]
    assert [(p.start_sec, p.end_sec, p.count) for p in peaks] == [
        (0.0, 30.0, 10),
        (60.0, 90.0, 8),
        (120.0, 150.0, 6),
    ]
    # Laughter normalized into single "哈哈哈×10"
    assert peaks[0].highlights[0] == "哈哈哈×10"
    # Jaccard >= 0.6 merged "太帅了吧" + "太帅了啊" -> ×8
    assert peaks[1].highlights[0] == "太帅了吧×8"
    # Jaccard >= 0.6 merged "前方高能" + "前方高能预警" -> ×6
    assert peaks[2].highlights[0] == "前方高能×6"
    # Noise words absent and summary obeys max_chars
    assert "前排" not in summary
    assert "打卡" not in summary
    assert "哈哈哈×10" in summary
    assert len(summary) <= 220


def test_strip_ad_segments_rules_cap_and_exemption() -> None:
    # 1. Normal video with inline sponsorship stripped, content preserved
    normal_text = (
        "大家好，今天我们学习红烧肉的火候控制。"
        "本视频由某某厨具独家赞助，点击评论区置顶链接领券下单立减五十元。"
        "切肉的时候记得把五花肉切成两厘米见方的块。"
    )
    cleaned, is_pure = strip_ad_segments(normal_text, title="红烧肉家常教程")
    assert is_pure is False
    assert "红烧肉的火候控制" in cleaned
    assert "两厘米见方的块" in cleaned
    assert "独家赞助" not in cleaned

    # 2. Single weak anchor must NOT be stripped; >=2 weak anchors stripped
    one_weak = "今天来聊聊历史上的价格优惠政策变迁。"
    cleaned_w1, pure_w1 = strip_ad_segments(one_weak, title="经济史科普")
    assert cleaned_w1 == one_weak
    assert pure_w1 is False

    two_weak = "正文开篇讲解原理。这款商品原价三百今天活动价满减补贴到手价只要九十九。回到实验结论。"
    cleaned_w2, pure_w2 = strip_ad_segments(two_weak, title="物理实验")
    assert pure_w2 is False
    assert "回到实验结论" in cleaned_w2
    assert "活动价" not in cleaned_w2

    # 3. Single-segment cap of 240 chars prevents runaway stripping on long unbroken text
    long_unbroken = "开场。本视频由品牌赞助" + ("这是一段很长没有句号的连续内容" * 30)
    cleaned_cap, _ = strip_ad_segments(long_unbroken, title="纪录片")
    removed_chars = len(long_unbroken) - len(cleaned_cap)
    assert 0 < removed_chars <= 240

    # 4. Title exemption for ad/marketing/review videos
    exempt_cleaned, exempt_pure = strip_ad_segments(normal_text, title="年度创意广告营销案例深度测评")
    assert exempt_cleaned == normal_text
    assert exempt_pure is False

    # 5. Pure ad (>= 65% stripped) flags is_pure_ad=True (short & multi-sentence long)
    pure_ad_text = (
        "本期视频由某某官方旗舰店赞助播出，点击评论区置顶链接领券下单享受专属福利价。"
        "报我名字还能享双十一满减补贴买一送一。"
    )
    _cleaned_pure, is_pure_flag = strip_ad_segments(pure_ad_text, title="日常分享")
    assert is_pure_flag is True

    long_pure_ad = (
        "本视频由某某品牌独家赞助播出，主打轻便续航与全天候舒适体验，适合通勤和旅行多种场景使用。"
        "现在点击评论区置顶链接领券下单立享限时立减和专属优惠券，还能叠加官方旗舰店满减补贴与赠品。"
        "下单时记得报我名字和专属暗号领取额外礼盒，点击下方小黄车下单即可直接享受年度最低专属福利价。"
        "另外点击左下角小黄车还有买一送一活动价和七天无理由退换保障，趁现在活动还在赶紧冲吧。"
    )
    _cleaned_long_pure, is_long_pure = strip_ad_segments(long_pure_ad, title="日常vlog")
    assert is_long_pure is True


def test_validate_bilibili_ai_subtitle_and_srt_vtt() -> None:
    valid_cues = [
        TimelineCue(at_sec=1.0, text="今天我们一起做家常红烧肉教程", kind="subtitle"),
        TimelineCue(at_sec=12.5, text="先把五花肉焯水去腥再炒糖色", kind="subtitle"),
        TimelineCue(at_sec=28.0, text="小火慢炖四十分钟收汁出锅", kind="subtitle"),
    ]
    ok, _reason = validate_bilibili_ai_subtitle(
        valid_cues,
        subtitle_url="https://aisubtitle.hdslb.com/bfs/ai_subtitle/prod/170001998877abcdef.json",
        aid=170001,
        cid=998877,
        title="红烧肉的家常做法教程",
        duration_sec=60.0,
    )
    assert ok is True

    # 1. Wrong aid+cid path (CDN mismatch / 串片)
    ok_id, reason_id = validate_bilibili_ai_subtitle(
        valid_cues,
        subtitle_url="https://aisubtitle.hdslb.com/bfs/ai_subtitle/prod/555555111111abcdef.json",
        aid=170001,
        cid=998877,
        title="红烧肉的家常做法教程",
        duration_sec=60.0,
    )
    assert ok_id is False
    assert "不匹配" in reason_id

    # 2. Non-monotonic timestamps rejected
    bad_order = [
        TimelineCue(at_sec=20.0, text="红烧肉先炒糖色", kind="subtitle"),
        TimelineCue(at_sec=5.0, text="红烧肉再收汁", kind="subtitle"),
    ]
    ok_ord, _ = validate_bilibili_ai_subtitle(
        bad_order,
        subtitle_url="https://aisubtitle.hdslb.com/bfs/subtitle/manual.json",
        aid=1,
        cid=2,
        title="红烧肉教程",
        duration_sec=60.0,
    )
    assert ok_ord is False

    # 3. Timestamp exceeding video duration rejected
    over_dur = [TimelineCue(at_sec=150.0, text="红烧肉收汁出锅完成", kind="subtitle")]
    ok_dur, _ = validate_bilibili_ai_subtitle(
        over_dur,
        subtitle_url="https://aisubtitle.hdslb.com/bfs/subtitle/manual.json",
        aid=1,
        cid=2,
        title="红烧肉教程",
        duration_sec=60.0,
    )
    assert ok_dur is False

    # 4. Garbled mojibake rejected
    garbled = [TimelineCue(at_sec=1.0, text="\ufffd\ufffd\ufffd\ufffd红烧肉\ufffd\ufffd", kind="subtitle")]
    ok_garb, _ = validate_bilibili_ai_subtitle(
        garbled,
        subtitle_url="https://aisubtitle.hdslb.com/bfs/subtitle/manual.json",
        aid=1,
        cid=2,
        title="红烧肉教程",
        duration_sec=60.0,
    )
    assert ok_garb is False

    # 5. Unrelated Chinese topic (0 CJK 2-gram overlap) rejected
    wrong_topic = [
        TimelineCue(at_sec=2.0, text="今天分析股市均线突破和成交量指标变化", kind="subtitle"),
        TimelineCue(at_sec=10.0, text="投资者需要关注宏观流动性与利率周期", kind="subtitle"),
    ]
    ok_topic, _ = validate_bilibili_ai_subtitle(
        wrong_topic,
        subtitle_url="https://aisubtitle.hdslb.com/bfs/ai_subtitle/prod/170001998877abcdef.json",
        aid=170001,
        cid=998877,
        title="红烧肉的家常做法教程",
        duration_sec=60.0,
    )
    assert ok_topic is False

    # 6. Cross-language exemption (English subtitle for Chinese title)
    en_cues = [
        TimelineCue(at_sec=1.0, text="Welcome back everyone today we cook braised pork belly", kind="subtitle"),
        TimelineCue(at_sec=8.0, text="Simmer gently for forty minutes until glossy", kind="subtitle"),
    ]
    ok_xlang, _ = validate_bilibili_ai_subtitle(
        en_cues,
        subtitle_url="https://aisubtitle.hdslb.com/bfs/ai_subtitle/prod/170001998877en.json",
        aid=170001,
        cid=998877,
        title="红烧肉的家常做法教程",
        duration_sec=60.0,
    )
    assert ok_xlang is True

    # 7. SRT & VTT parsing + max_cues downsampling
    srt_text = (
        "\ufeff1\n00:00:01,500 --> 00:00:04,000\n<i>Hello &amp; welcome</i>\nSecond line\n\n"
        "2\n00:01:05,250 --> 00:01:09,000\n{\\an8}测试字幕\n"
    )
    srt_cues = parse_srt_or_vtt(srt_text)
    assert len(srt_cues) == 2
    assert srt_cues[0].at_sec == 1.5
    assert srt_cues[0].text == "Hello & welcome Second line"
    assert srt_cues[1].at_sec == 65.25
    assert srt_cues[1].text == "测试字幕"

    vtt_blocks = ["WEBVTT\n\nNOTE ignore this comment\n"]
    for i in range(10):
        vtt_blocks.append(f"00:{i:02d}.500 --> 00:{i:02d}.900 align:start\nLine {i}\n")
    vtt_cues = parse_srt_or_vtt("\n".join(vtt_blocks), max_cues=4)
    assert len(vtt_cues) == 4
    assert vtt_cues[0].text == "Line 0"
    assert vtt_cues[-1].text == "Line 9"


# ==============================================================================
# 3. providers.py: source detection, WBI signing, Bilibili/Douyin/Direct flows
# ==============================================================================


def test_detect_source_kind_and_wbi_signing() -> None:
    assert detect_source_kind("https://www.bilibili.com/video/BV1xx411c7mD") == "bilibili"
    assert detect_source_kind("https://m.bilibili.com/video/av170001?p=2") == "bilibili"
    assert detect_source_kind("https://b23.tv/abc123") == "bilibili"
    assert detect_source_kind("https://bili2233.cn/xyz") == "bilibili"
    assert detect_source_kind("https://v.douyin.com/iRNBho6u/") == "douyin"
    assert detect_source_kind("https://www.douyin.com/video/7312345678901234567") == "douyin"
    assert detect_source_kind("https://www.douyin.com/slides/7312345678901234567") == "douyin"
    assert detect_source_kind("https://www.douyin.com/note/7312345678901234567") == "douyin"
    assert detect_source_kind("https://cdn.example.com/movie/clip.mp4?sig=1") == "direct_url"
    assert detect_source_kind("https://cdn.example.com/movie/clip.WEBM") == "direct_url"
    assert detect_source_kind("file:///tmp/video.mp4") is None
    assert detect_source_kind("https://example.com/article") is None

    # Verify Bilibili WBI reference vector & special-char stripping
    img_key = "7cd084941338484aae1ad9425b84077c"
    sub_key = "4932caff0ff746eab6f01bf08b70ac45"
    mixin = get_wbi_mixin_key(img_key, sub_key)
    assert mixin == "ea1db124af3c7062474693fa704f4ff8"

    signed = sign_wbi_params(
        {"foo": "114", "bar": "514", "baz": "a!b'c(d)e*f"},
        img_key,
        sub_key,
        wts=1702204169,
    )
    assert signed["baz"] == "abcdef"
    assert signed["wts"] == "1702204169"
    expected_query = urlencode(
        sorted([("bar", "514"), ("baz", "abcdef"), ("foo", "114"), ("wts", "1702204169")]),
        quote_via=quote,
    )
    assert signed["w_rid"] == hashlib.md5((expected_query + mixin).encode("utf-8")).hexdigest()


async def test_bilibili_full_http_resolution_and_cdn_cookie_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "b23.tv": ["116.207.118.1"],
            "www.bilibili.com": ["116.207.118.2"],
            "api.bilibili.com": ["116.207.118.3"],
            "aisubtitle.hdslb.com": ["116.207.118.4"],
            "upos-sz-mirrorali.bilivideo.com": ["116.207.118.5"],
        },
    )

    seen_api_cookies: list[str] = []
    seen_playurl_params: list[dict[str, list[str]]] = []

    dm_xml = (
        '<?xml version="1.0" encoding="UTF-8"?><i>'
        '<d p="5.0,1,25,16777215,1700000000,0,a,1">哈哈哈哈</d>'
        '<d p="6.0,1,25,16777215,1700000000,0,a,2">23333</d>'
        '<d p="65.0,1,25,16777215,1700000000,0,a,3">太强了吧</d>'
        "</i>"
    ).encode("utf-8")
    comp = zlib.compressobj(level=6, wbits=-zlib.MAX_WBITS)
    dm_deflated = comp.compress(dm_xml) + comp.flush()

    def _handler(req: httpx.Request) -> httpx.Response:
        host = req.headers.get("host", "")
        path = req.url.path
        if host == "b23.tv":
            return httpx.Response(
                302,
                headers={"Location": "https://www.bilibili.com/video/BV1xx411c7mD?p=1"},
            )
        if host == "www.bilibili.com":
            return httpx.Response(200, content=b"ok")
        if host == "api.bilibili.com" and path == "/x/frontend/finger/spi":
            return httpx.Response(
                200,
                json={"code": 0, "data": {"b_3": "TEST-BUVID3", "b_4": "TEST-BUVID4"}},
            )
        if host == "api.bilibili.com" and path == "/x/web-interface/view":
            seen_api_cookies.append(req.headers.get("cookie", ""))
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1xx411c7mD",
                        "aid": 170001,
                        "cid": 279786,
                        "title": "红烧肉的家常做法教程",
                        "desc": "简单好吃的红烧肉",
                        "duration": 180,
                        "pic": "http://i0.hdslb.com/bfs/archive/demo.jpg",
                        "owner": {"name": "小厨师"},
                        "pages": [{"page": 1, "cid": 279786, "duration": 180}],
                    },
                },
            )
        if host == "api.bilibili.com" and path == "/x/web-interface/nav":
            return httpx.Response(
                200,
                json={
                    "code": -101,
                    "data": {
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        }
                    },
                },
            )
        if host == "api.bilibili.com" and path == "/x/player/wbi/v2":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "subtitle": {
                            "subtitles": [
                                {
                                    "lan": "ai-zh",
                                    "subtitle_url": "//aisubtitle.hdslb.com/bfs/ai_subtitle/prod/170001279786hash.json",
                                }
                            ]
                        }
                    },
                },
            )
        if host == "aisubtitle.hdslb.com":
            return httpx.Response(
                200,
                json={
                    "body": [
                        {"from": 1.0, "to": 4.0, "content": "大家好今天教做家常红烧肉教程"},
                        {"from": 10.0, "to": 14.0, "content": "把五花肉焯水后再慢炖收汁"},
                    ]
                },
            )
        if host == "api.bilibili.com" and path == "/x/v1/dm/list.so":
            return httpx.Response(200, content=dm_deflated)
        if host == "api.bilibili.com" and path == "/x/player/wbi/playurl":
            qs = parse_qs(urlsplit(str(req.url)).query)
            seen_playurl_params.append(qs)
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "durl": [
                            {
                                "url": "https://upos-sz-mirrorali.bilivideo.com/upgcxcode/demo_480p.mp4?e=123",
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    resolver = TvSourceResolver(transport=httpx.MockTransport(_handler))
    res = await resolver.resolve_url("https://b23.tv/short123")

    assert res.source_kind == "bilibili"
    assert res.external_id == "BV1xx411c7mD"
    assert res.title == "红烧肉的家常做法教程"
    assert res.author == "小厨师"
    assert res.duration_sec == 180.0
    assert res.raw_cover_url == "https://i0.hdslb.com/bfs/archive/demo.jpg"
    assert res.playback_mode == "proxy_video"
    assert res.upstream_stream_url == "https://upos-sz-mirrorali.bilivideo.com/upgcxcode/demo_480p.mp4?e=123"
    assert res.degradation_reason is None

    # SPI anonymous cookie sent to api.bilibili.com, NEVER to CDN stream headers
    assert any("buvid3=TEST-BUVID3" in c and "buvid4=TEST-BUVID4" in c for c in seen_api_cookies)
    assert res.upstream_stream_headers == {
        "Referer": "https://www.bilibili.com/",
        "User-Agent": BILIBILI_DESKTOP_UA,
    }
    assert "Cookie" not in res.upstream_stream_headers
    assert "SESSDATA" not in json.dumps(res.upstream_stream_headers)

    # Playurl requested html5 progressive MP4 starting at qn=32 with WBI signature
    assert seen_playurl_params[0]["qn"] == ["32"]
    assert seen_playurl_params[0]["fnval"] == ["1"]
    assert seen_playurl_params[0]["platform"] == ["html5"]
    assert "w_rid" in seen_playurl_params[0]
    assert "wts" in seen_playurl_params[0]

    # Subtitle and danmaku extracted & summarized
    assert len(res.subtitle_cues) == 2
    assert res.danmaku_peaks
    assert "哈哈哈×2" in res.danmaku_summary

    await resolver.aclose()


async def test_bilibili_wbi_412_invalidates_cache_and_degrades_to_iframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "api.bilibili.com": ["116.207.118.3"],
        },
    )

    def _handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path == "/x/frontend/finger/spi":
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3", "b_4": "B4"}})
        if path == "/x/web-interface/view":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1ab411c7xy",
                        "aid": 200001,
                        "cid": 300001,
                        "title": "风景航拍",
                        "duration": 90,
                        "owner": {"name": "旅拍"},
                    },
                },
            )
        if path == "/x/web-interface/nav":
            return httpx.Response(
                200,
                json={
                    "code": -101,
                    "data": {
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        }
                    },
                },
            )
        if path == "/x/player/wbi/v2":
            return httpx.Response(200, json={"code": 0, "data": {"subtitle": {"subtitles": []}}})
        if path == "/x/v1/dm/list.so":
            return httpx.Response(200, content=b"<i></i>")
        if path == "/x/player/wbi/playurl":
            return httpx.Response(412, json={"code": -412, "message": "风控拦截"})
        return httpx.Response(404)

    gate = EndpointRiskGate()
    resolver = TvSourceResolver(risk_gate=gate, transport=httpx.MockTransport(_handler))
    res = await resolver.resolve_url("https://www.bilibili.com/video/BV1ab411c7xy")

    assert res.playback_mode == "bilibili_iframe"
    assert res.upstream_stream_url is None
    assert res.iframe_url == build_bilibili_iframe_url(bvid="BV1ab411c7xy", page=1)
    assert res.iframe_url == "https://player.bilibili.com/player.html?bvid=BV1ab411c7xy&page=1&danmaku=0&autoplay=0"
    assert res.degradation_reason and "官方内嵌播放" in res.degradation_reason
    # WBI cache must be invalidated immediately on 412, and playurl group cooled down
    assert resolver._wbi_cache is None
    ok, remaining = gate.check_available("bili_playurl")
    assert ok is False
    assert remaining > 0.0


async def test_bilibili_shortlink_redirect_to_private_ip_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(monkeypatch, {"b23.tv": ["116.207.118.1"]})

    def _handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:8410/api/secret"})

    resolver = TvSourceResolver(transport=httpx.MockTransport(_handler))
    with pytest.raises(AppError) as exc_info:
        await resolver.resolve_url("https://b23.tv/evil")
    assert exc_info.value.code == ERR_TV_SSRF_BLOCKED


async def test_douyin_router_data_success_and_risk_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "v.douyin.com": ["110.242.68.1"],
            "www.iesdouyin.com": ["110.242.68.2"],
            "v26-web.douyinvod.com": ["110.242.68.3"],
        },
    )

    router_payload = {
        "loaderData": {
            "video_(id)/page": {
                "videoInfoRes": {
                    "item_list": [
                        {
                            "desc": "海边日落延时摄影",
                            "author": {"nickname": "追光旅人"},
                            "video": {
                                "duration": 25000,
                                "cover": {"url_list": ["https://p3-pc-sign.douyinpic.com/cover.jpeg"]},
                                "play_addr": {
                                    "url_list": [
                                        "https://v26-web.douyinvod.com/aweme/v1/playwm/?video_id=xyz123"
                                    ]
                                },
                            },
                        }
                    ]
                }
            }
        }
    }
    share_html = (
        "<html><script>window._ROUTER_DATA = "
        + json.dumps(router_payload, ensure_ascii=False)
        + ";</script></html>"
    ).encode("utf-8")
    assert extract_router_data_json(share_html.decode("utf-8")) == router_payload

    def _ok_handler(req: httpx.Request) -> httpx.Response:
        host = req.headers.get("host", "")
        if host == "v.douyin.com":
            return httpx.Response(
                302,
                headers={"Location": "https://www.iesdouyin.com/share/video/7312345678901234567/"},
            )
        if "/slidesinfo/" in req.url.path:
            # Force fallback to share HTML _ROUTER_DATA
            return httpx.Response(200, json={"aweme_details": []})
        if "/share/video/7312345678901234567/" in req.url.path:
            return httpx.Response(200, content=share_html)
        return httpx.Response(404)

    resolver = TvSourceResolver(transport=httpx.MockTransport(_ok_handler))
    res = await resolver.resolve_url("https://v.douyin.com/iRNBho6u/")
    assert res.source_kind == "douyin"
    assert res.external_id == "7312345678901234567"
    assert res.title == "海边日落延时摄影"
    assert res.author == "追光旅人"
    assert res.duration_sec == 25.0
    assert res.playback_mode == "proxy_video"
    # Watermark path rewritten /playwm/ -> /play/
    assert res.upstream_stream_url == "https://v26-web.douyinvod.com/aweme/v1/play/?video_id=xyz123"
    assert res.degradation_reason is None

    # Anti-bot / CAPTCHA HTML must NOT be bypassed and must honestly degrade to metadata_only
    def _captcha_handler(req: httpx.Request) -> httpx.Response:
        if "/slidesinfo/" in req.url.path:
            return httpx.Response(200, json={"aweme_details": []})
        return httpx.Response(200, content="<html><title>安全验证</title><div>请完成滑动拼图验证码</div></html>".encode("utf-8"))

    gate = EndpointRiskGate()
    risk_resolver = TvSourceResolver(risk_gate=gate, transport=httpx.MockTransport(_captcha_handler))
    degraded = await risk_resolver.resolve_url("https://www.iesdouyin.com/share/video/7312345678901234567/")
    assert degraded.source_kind == "douyin"
    assert degraded.playback_mode == "metadata_only"
    assert degraded.upstream_stream_url is None
    assert degraded.degradation_reason and ("验证码" in degraded.degradation_reason or "风控" in degraded.degradation_reason)
    assert gate.check_available("douyin_resolve")[0] is False


async def test_direct_video_resolution_and_ssrf_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "media.example.com": ["93.184.216.34"],
            "intranet.example.com": ["192.168.10.20"],
        },
    )

    resolver = TvSourceResolver()
    res = await resolver.resolve_url("https://media.example.com/clips/sunset_demo.mp4?token=1")
    assert res.source_kind == "direct_url"
    assert res.playback_mode == "direct_video"
    assert res.direct_playback_url == "https://media.example.com/clips/sunset_demo.mp4?token=1"
    assert res.title == "sunset_demo"

    with pytest.raises(AppError) as exc_info:
        await resolver.resolve_url("https://intranet.example.com/clips/private.mp4")
    assert exc_info.value.code == ERR_TV_SSRF_BLOCKED

    with pytest.raises(AppError) as exc_info:
        await resolver.resolve_url("https://media.example.com/not-a-video.html")
    assert exc_info.value.code == ERR_TV_UNSUPPORTED_SOURCE


async def test_redirect_without_location_and_bilibili_qn_fallback_and_sub_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "redir.example.com": ["93.184.216.34"],
            "api.bilibili.com": ["116.207.118.3"],
            "aisubtitle.hdslb.com": ["116.207.118.4"],
            "upos-sz-mirrorcos.bilivideo.com": ["116.207.118.6"],
        },
    )

    # 302 without Location must raise ERR_TV_SSRF_BLOCKED instead of crashing
    no_loc_transport = httpx.MockTransport(lambda req: httpx.Response(302))
    with pytest.raises(AppError) as exc_info:
        await safe_fetch_bytes("https://redir.example.com/broken", transport=no_loc_transport)
    assert exc_info.value.code == ERR_TV_SSRF_BLOCKED

    # Bilibili: mismatched AI subtitle discarded + qn=32 empty falls back to qn=16
    seen_qns: list[str] = []

    def _bili_fallback_handler(req: httpx.Request) -> httpx.Response:
        host = req.headers.get("host", "")
        path = req.url.path
        if path == "/x/frontend/finger/spi":
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3", "b_4": "B4"}})
        if path == "/x/web-interface/view":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1cd411c7zz",
                        "aid": 500001,
                        "cid": 600001,
                        "title": "手工木雕制作教程",
                        "duration": 120,
                        "owner": {"name": "木匠"},
                    },
                },
            )
        if path == "/x/web-interface/nav":
            return httpx.Response(
                200,
                json={
                    "code": -101,
                    "data": {
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        }
                    },
                },
            )
        if path == "/x/player/wbi/v2":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "subtitle": {
                            "subtitles": [
                                {
                                    "lan": "ai-zh",
                                    # Wrong aid/cid prefix -> CDN mismatch (串片)
                                    "subtitle_url": "//aisubtitle.hdslb.com/bfs/ai_subtitle/prod/999999888888bad.json",
                                }
                            ]
                        }
                    },
                },
            )
        if host == "aisubtitle.hdslb.com":
            return httpx.Response(
                200,
                json={"body": [{"from": 1.0, "to": 3.0, "content": "手工木雕制作教程开篇"}]},
            )
        if path == "/x/v1/dm/list.so":
            return httpx.Response(200, content=b"<i></i>")
        if path == "/x/player/wbi/playurl":
            qs = parse_qs(urlsplit(str(req.url)).query)
            qn = qs.get("qn", [""])[0]
            seen_qns.append(qn)
            if qn == "32":
                return httpx.Response(200, json={"code": 0, "data": {"durl": []}})
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "durl": [
                            {"url": "https://upos-sz-mirrorcos.bilivideo.com/upgcxcode/demo_360p.mp4"}
                        ]
                    },
                },
            )
        return httpx.Response(404)

    resolver = TvSourceResolver(transport=httpx.MockTransport(_bili_fallback_handler))
    res = await resolver.resolve_url("https://www.bilibili.com/video/BV1cd411c7zz")
    assert res.playback_mode == "proxy_video"
    assert seen_qns == ["32", "16"]
    # Mismatched AI subtitle was rejected without failing video resolution
    assert res.subtitle_cues == []


async def test_bilibili_code_minus_352_invalidates_wbi_and_douyin_slidesinfo_and_ssrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "api.bilibili.com": ["116.207.118.3"],
            "v.douyin.com": ["110.242.68.1"],
            "www.iesdouyin.com": ["110.242.68.2"],
            "v3-web.douyinvod.com": ["110.242.68.4"],
        },
    )

    # Bilibili code -352 risk response invalidates WBI cache & degrades cleanly
    def _bili_352_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path == "/x/frontend/finger/spi":
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3", "b_4": "B4"}})
        if path == "/x/web-interface/view":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1ef411c7aa",
                        "aid": 700001,
                        "cid": 800001,
                        "title": "城市夜景",
                        "duration": 60,
                        "owner": {"name": "摄影师"},
                    },
                },
            )
        if path == "/x/web-interface/nav":
            return httpx.Response(
                200,
                json={
                    "code": -101,
                    "data": {
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        }
                    },
                },
            )
        if path == "/x/player/wbi/v2":
            return httpx.Response(200, json={"code": 0, "data": {"subtitle": {"subtitles": []}}})
        if path == "/x/v1/dm/list.so":
            return httpx.Response(200, content=b"<i></i>")
        if path == "/x/player/wbi/playurl":
            return httpx.Response(200, json={"code": -352, "message": "风控校验失败"})
        return httpx.Response(404)

    gate = EndpointRiskGate()
    bili_resolver = TvSourceResolver(risk_gate=gate, transport=httpx.MockTransport(_bili_352_handler))
    res = await bili_resolver.resolve_url("https://www.bilibili.com/video/BV1ef411c7aa")
    assert res.playback_mode == "bilibili_iframe"
    assert bili_resolver._wbi_cache is None
    assert gate.check_available("bili_playurl")[0] is False

    # Douyin slidesinfo JSON direct happy path
    def _douyin_slides_handler(req: httpx.Request) -> httpx.Response:
        if "/slidesinfo/" in req.url.path:
            return httpx.Response(
                200,
                json={
                    "aweme_details": [
                        {
                            "desc": "猫咪踩奶瞬间",
                            "author": {"nickname": "猫奴日常"},
                            "video": {
                                "duration": 12500,
                                "cover": {"url_list": ["https://p9-sign.douyinpic.com/cat.jpg"]},
                                "play_addr": {
                                    "url_list": ["https://v3-web.douyinvod.com/v1/playwm/?vid=cat1"]
                                },
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404)

    dy_resolver = TvSourceResolver(transport=httpx.MockTransport(_douyin_slides_handler))
    dy_res = await dy_resolver.resolve_url("https://www.douyin.com/video/7399999999999999999")
    assert dy_res.playback_mode == "proxy_video"
    assert dy_res.title == "猫咪踩奶瞬间"
    assert dy_res.duration_sec == 12.5
    assert dy_res.upstream_stream_url == "https://v3-web.douyinvod.com/v1/play/?vid=cat1"

    # Douyin shortlink redirecting to loopback must be blocked with ERR_TV_SSRF_BLOCKED
    dy_evil = TvSourceResolver(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"})
        )
    )
    with pytest.raises(AppError) as exc_info:
        await dy_evil.resolve_url("https://v.douyin.com/evil/")
    assert exc_info.value.code == ERR_TV_SSRF_BLOCKED


def test_normalize_or_extract_source_url_tolerance_and_security() -> None:
    # 1. Schemeless Bilibili / Douyin URLs -> auto-prefixed with https://
    schemeless_cases = [
        (
            "bilibili.com/video/BV1SXWf65EVj/?trackid=web_other",
            "https://bilibili.com/video/BV1SXWf65EVj/?trackid=web_other",
            "bilibili",
        ),
        (
            "www.bilibili.com/video/BV1SXWf65EVj",
            "https://www.bilibili.com/video/BV1SXWf65EVj",
            "bilibili",
        ),
        (
            "m.bilibili.com/video/av170001?p=2",
            "https://m.bilibili.com/video/av170001?p=2",
            "bilibili",
        ),
        ("b23.tv/abc123", "https://b23.tv/abc123", "bilibili"),
        ("bili2233.cn/xyz789", "https://bili2233.cn/xyz789", "bilibili"),
        ("v.douyin.com/iRNBho6u/", "https://v.douyin.com/iRNBho6u/", "douyin"),
        (
            "www.douyin.com/video/7312345678901234567",
            "https://www.douyin.com/video/7312345678901234567",
            "douyin",
        ),
        (
            "iesdouyin.com/share/video/7312345678901234567/",
            "https://iesdouyin.com/share/video/7312345678901234567/",
            "douyin",
        ),
    ]
    for raw, expected_url, expected_kind in schemeless_cases:
        assert normalize_or_extract_source_url(raw) == expected_url
        assert detect_source_kind(raw) == expected_kind

    # 2. Pure BV / av IDs
    assert normalize_or_extract_source_url("BV1SXWf65EVj") == "https://www.bilibili.com/video/BV1SXWf65EVj"
    assert detect_source_kind("BV1SXWf65EVj") == "bilibili"
    assert normalize_or_extract_source_url("av170001") == "https://www.bilibili.com/video/av170001"
    assert normalize_or_extract_source_url("AV170001") == "https://www.bilibili.com/video/av170001"
    assert detect_source_kind("av170001") == "bilibili"

    # 3. Full App share text (with https://, schemeless URL, or standalone BV ID)
    bili_share = "【超治愈海边日落】 https://b23.tv/abc1234，快来看看！"
    assert normalize_or_extract_source_url(bili_share) == "https://b23.tv/abc1234"
    assert detect_source_kind(bili_share) == "bilibili"

    douyin_share = "7.48 复制打开抖音，看看【某某的作品】 https://v.douyin.com/iRNBho6u/复制此链接"
    assert normalize_or_extract_source_url(douyin_share) == "https://v.douyin.com/iRNBho6u/"
    assert detect_source_kind(douyin_share) == "douyin"

    # Glued Chinese share text directly after an http(s) URL (no whitespace)
    glued_douyin = "https://v.douyin.com/iRNBho6u/复制此链接"
    assert normalize_or_extract_source_url(glued_douyin) == "https://v.douyin.com/iRNBho6u/"
    assert detect_source_kind(glued_douyin) == "douyin"

    glued_bili = "https://b23.tv/abc123【精彩视频】"
    assert normalize_or_extract_source_url(glued_bili) == "https://b23.tv/abc123"
    assert detect_source_kind(glued_bili) == "bilibili"

    # Non-ASCII direct video filename URL is preserved verbatim
    cn_direct = "https://cdn.example.com/视频/海边日落.mp4"
    assert normalize_or_extract_source_url(cn_direct) == cn_direct
    assert detect_source_kind(cn_direct) == "direct_url"

    schemeless_share = "推荐你看看 bilibili.com/video/BV1SXWf65EVj/?p=2（超好看）"
    assert normalize_or_extract_source_url(schemeless_share) == "https://bilibili.com/video/BV1SXWf65EVj/?p=2"
    assert detect_source_kind(schemeless_share) == "bilibili"

    bv_share = "快看这个视频 BV1SXWf65EVj 太好笑了"
    assert normalize_or_extract_source_url(bv_share) == "https://www.bilibili.com/video/BV1SXWf65EVj"
    assert detect_source_kind(bv_share) == "bilibili"

    # 4. Security negative cases: disallowed schemes & spoofed hosts must NEVER be rewritten into valid sources
    for unsafe_or_invalid in (
        "file:///etc/passwd",
        "file:///tmp/BV1SXWf65EVj.mp4",
        "javascript:alert(1)",
        "javascript:open('https://b23.tv/abc')",
        "ftp://www.bilibili.com/video/BV1SXWf65EVj",
        "evilbilibili.com/video/BV1SXWf65EVj",
        "http://127.0.0.1/bilibili.com/video/BV1SXWf65EVj",
        "127.0.0.1/BV1SXWf65EVj",
        "data:text/html,BV1SXWf65EVj",
    ):
        assert detect_source_kind(unsafe_or_invalid) is None


async def test_bilibili_playurl_prioritizes_upos_preserves_backups_and_resolves_schemeless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "api.bilibili.com": ["116.207.118.3"],
            "xy111x222.mcdn.bilivideo.cn": ["116.207.118.11"],
            "txl6.nexitech.cn": ["93.184.216.34"],
            "upos-sz-mirrorcos.bilivideo.com": ["116.207.118.12"],
            "upos-sz-mirrorali.bilivideo.com": ["116.207.118.13"],
            "cn-sh-fx-01.bilivideo.com": ["116.207.118.14"],
            "extra-pcdn.example.net": ["93.184.216.35"],
        },
    )

    def _handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path == "/x/frontend/finger/spi":
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3", "b_4": "B4"}})
        if path == "/x/web-interface/view":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1SXWf65EVj",
                        "aid": 900001,
                        "cid": 900002,
                        "title": "海岸延时摄影",
                        "duration": 150,
                        "owner": {"name": "风景记录"},
                    },
                },
            )
        if path == "/x/web-interface/nav":
            return httpx.Response(
                200,
                json={
                    "code": -101,
                    "data": {
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        }
                    },
                },
            )
        if path == "/x/player/wbi/v2":
            return httpx.Response(200, json={"code": 0, "data": {"subtitle": {"subtitles": []}}})
        if path == "/x/v1/dm/list.so":
            return httpx.Response(200, content=b"<i></i>")
        if path == "/x/player/wbi/playurl":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "durl": [
                            {
                                "url": "https://xy111x222.mcdn.bilivideo.cn/upgcxcode/mcdn.mp4",
                                "backup_url": [
                                    "https://txl6.nexitech.cn/upgcxcode/pcdn1.mp4",
                                    "http://10.0.0.1/internal-evil.mp4",
                                    "https://cn-sh-fx-01.bilivideo.com/upgcxcode/bili_mirror.mp4",
                                    "https://upos-sz-mirrorcos.bilivideo.com/upgcxcode/upos1.mp4",
                                    "https://upos-sz-mirrorali.bilivideo.com/upgcxcode/upos2.mp4",
                                    "https://upos-sz-mirrorcos.bilivideo.com/upgcxcode/upos1.mp4",
                                    "https://extra-pcdn.example.net/upgcxcode/pcdn2.mp4",
                                ],
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    resolver = TvSourceResolver(transport=httpx.MockTransport(_handler))
    # Pass a schemeless URL directly into resolve_url
    res = await resolver.resolve_url("bilibili.com/video/BV1SXWf65EVj/?trackid=web_other")
    assert res.source_kind == "bilibili"
    assert res.external_id == "BV1SXWf65EVj"
    assert res.playback_mode == "proxy_video"
    # upos-*.bilivideo.com must be promoted ahead of mcdn and PCDN, preserving order and capping backups at 4
    assert res.upstream_stream_url == "https://upos-sz-mirrorcos.bilivideo.com/upgcxcode/upos1.mp4"
    assert res.upstream_backup_urls == [
        "https://upos-sz-mirrorali.bilivideo.com/upgcxcode/upos2.mp4",
        "https://cn-sh-fx-01.bilivideo.com/upgcxcode/bili_mirror.mp4",
        "https://xy111x222.mcdn.bilivideo.cn/upgcxcode/mcdn.mp4",
        "https://txl6.nexitech.cn/upgcxcode/pcdn1.mp4",
    ]
    assert all("10.0.0.1" not in u for u in [res.upstream_stream_url, *res.upstream_backup_urls])

    # Also verify private IP direct URL is still strictly rejected by SSRF check
    with pytest.raises(AppError) as exc_priv:
        await resolver.resolve_url("http://127.0.0.1/video.mp4")
    assert exc_priv.value.code == ERR_TV_SSRF_BLOCKED

    # Rare case: Bilibili playurl returns ONLY a verified public PCDN host (fallback kept) vs ONLY private IP (degrades to iframe)
    def _pcdn_only_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/x/player/wbi/playurl":
            return httpx.Response(
                200,
                json={"code": 0, "data": {"durl": [{"url": "https://txl6.nexitech.cn/upgcxcode/pcdn_only.mp4"}]}},
            )
        return _handler(req)

    pcdn_resolver = TvSourceResolver(transport=httpx.MockTransport(_pcdn_only_handler))
    pcdn_res = await pcdn_resolver.resolve_url("BV1SXWf65EVj")
    assert pcdn_res.playback_mode == "proxy_video"
    assert pcdn_res.upstream_stream_url == "https://txl6.nexitech.cn/upgcxcode/pcdn_only.mp4"
    assert pcdn_res.upstream_backup_urls == []

    def _private_only_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/x/player/wbi/playurl":
            return httpx.Response(
                200,
                json={"code": 0, "data": {"durl": [{"url": "http://10.0.0.1/private.mp4"}]}},
            )
        return _handler(req)

    priv_resolver = TvSourceResolver(transport=httpx.MockTransport(_private_only_handler))
    priv_res = await priv_resolver.resolve_url("BV1SXWf65EVj")
    assert priv_res.playback_mode == "bilibili_iframe"
    assert priv_res.upstream_stream_url is None

    await resolver.aclose()
    await pcdn_resolver.aclose()
    await priv_resolver.aclose()


