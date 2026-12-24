"""Unit tests for QQ bridge media security, WSHub internal event listeners, and PushDispatcher QQ hook."""

from __future__ import annotations

import asyncio
import base64
import gzip
import logging
import os
import socket
import struct
import zlib
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest

from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import run_migrations
from app.proactive.dispatcher import PushDispatcher, save_proactive_config
from app.tts.cache import TTSCacheService
from app.qq_bridge import media as qq_media
from app.qq_bridge.media import (
    ERR_QQ_MEDIA_DOWNLOAD_FAILED,
    ERR_QQ_MEDIA_SSRF_BLOCKED,
    ERR_QQ_MEDIA_TOO_LARGE,
    decode_base64_image_to_upload,
    download_qq_image_to_upload,
    is_public_ip,
    load_generated_image_base64,
    load_tts_audio_base64,
    validate_and_resolve_qq_media_url,
)
from app.realtime.ws_hub import WSHub


def _make_png(rgb: tuple[int, int, int] = (42, 128, 220)) -> bytes:
    """Build a valid 1x1 PNG image."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_jpeg_bytes() -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def _mock_dns_map(monkeypatch: pytest.MonkeyPatch, mapping: dict[str, list[str]]) -> None:
    """Patch socket.getaddrinfo deterministically for SSRF & DNS tests."""

    def _fake_getaddrinfo(
        host: str,
        port: Any,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple[Any, Any, int, str, tuple[Any, ...]]]:
        norm = str(host).strip().lower().rstrip(".")
        if norm not in mapping:
            raise socket.gaierror(f"NXDOMAIN: {norm}")
        out: list[tuple[Any, Any, int, str, tuple[Any, ...]]] = []
        port_int = int(port) if port is not None else 0
        for ip_str in mapping[norm]:
            if ":" in ip_str:
                out.append((socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip_str, port_int, 0, 0)))
            else:
                out.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_str, port_int)))
        return out

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, data: dict[str, Any]) -> None:
        self.sent.append(data)


# ===========================================================================
# 1. qq_bridge.media — SSRF, download, base64, generated images, TTS audio
# ===========================================================================


def test_is_public_ip_rejects_non_public_and_accepts_global() -> None:
    blocked = [
        "",
        "not-an-ip",
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.10",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "240.0.0.1",
        "::1",
        "[::1]",
        "::",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "fe80::1",
        "fe80::1%eth0",
        "fc00::1",
        "fd12:3456::1",
        "ff02::1",
        "2001:db8::1",
    ]
    for ip_str in blocked:
        assert is_public_ip(ip_str) is False, f"Expected non-public IP to be rejected: {ip_str}"

    allowed = [
        "93.184.216.34",
        "1.1.1.1",
        "116.207.118.10",
        "2606:2800:220:1:248:1893:25c8:1946",
    ]
    for ip_str in allowed:
        assert is_public_ip(ip_str) is True, f"Expected public IP to pass: {ip_str}"


@pytest.mark.asyncio
async def test_validate_and_resolve_qq_media_url_blocks_ssrf_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "multimedia.nt.qq.com.cn": ["93.184.216.34"],
            "mixed-private.example.com": ["93.184.216.34", "10.0.0.1"],
            "mixed-meta.example.com": ["93.184.216.34", "169.254.169.254"],
            "mixed-v6loop.example.com": ["93.184.216.34", "::1"],
            "dualstack.example.com": ["2606:2800:220:1:248:1893:25c8:1946", "93.184.216.34"],
        },
    )

    blocked_urls = [
        "",
        "   ",
        "file:///etc/passwd",
        "ftp://multimedia.nt.qq.com.cn/a.png",
        "javascript:alert(1)",
        "data:image/png;base64,iVBORw0KGgo=",
        "https://user:pass@multimedia.nt.qq.com.cn/a.png",
        "https://user@multimedia.nt.qq.com.cn/a.png",
        "https://@multimedia.nt.qq.com.cn/a.png",
        "https://multimedia.nt.qq.com.cn/a.png\r\nX-Injected: 1",
        "http://127.0.0.1/img.png",
        "http://10.0.0.1/img.png",
        "http://172.16.0.1/img.png",
        "http://192.168.1.1/img.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/internal.png",
        "http://0.0.0.0/img.png",
        "http://224.0.0.1/img.png",
        "http://240.0.0.1/img.png",
        "http://[::1]/img.png",
        "http://[::ffff:127.0.0.1]/img.png",
        "http://[fe80::1]/img.png",
        "http://[fc00::1]/img.png",
        "http://[ff02::1]/img.png",
        "http://[::]/img.png",
        "http://localhost/img.png",
        "http://service.local/img.png",
        "http://metadata.google.internal/computeMetadata/v1/",
        "https://mixed-private.example.com/img.png",
        "https://mixed-meta.example.com/img.png",
        "https://mixed-v6loop.example.com/img.png",
        "https://nxdomain.example.invalid/img.png",
    ]
    for bad_url in blocked_urls:
        with pytest.raises(AppError) as exc_info:
            await validate_and_resolve_qq_media_url(bad_url)
        assert exc_info.value.code == ERR_QQ_MEDIA_SSRF_BLOCKED, f"URL not blocked: {bad_url}"
        assert exc_info.value.status_code == 400

    assert await validate_and_resolve_qq_media_url(
        "https://multimedia.nt.qq.com.cn/download?appid=1406"
    ) == ("93.184.216.34", "multimedia.nt.qq.com.cn", 443)
    assert await validate_and_resolve_qq_media_url("https://dualstack.example.com:8443/pic.png") == (
        "93.184.216.34",
        "dualstack.example.com",
        8443,
    )


@pytest.mark.asyncio
async def test_download_qq_image_success_redirect_chain_and_ssrf_redirect_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(
        monkeypatch,
        {
            "multimedia.nt.qq.com.cn": ["93.184.216.34"],
            "cdn1.qq.example.com": ["93.184.216.35"],
            "cdn2.qq.example.com": ["93.184.216.36"],
            "cdn3.qq.example.com": ["93.184.216.37"],
            "evil-internal.example.com": ["10.0.0.9"],
        },
    )

    settings = Settings(data_dir=tmp_path / "data", upload_max_bytes=4096)
    settings.ensure_data_dirs()
    png_bytes = _make_png((10, 200, 90))
    seen_urls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        url_str = str(req.url)
        seen_urls.append(url_str)
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/direct.png":
            return httpx.Response(200, headers={"Content-Type": "application/octet-stream"}, content=png_bytes)
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/hop0":
            return httpx.Response(302, headers={"Location": "https://cdn1.qq.example.com/hop1"})
        if req.url.host == "cdn1.qq.example.com" and req.url.path == "/hop1":
            return httpx.Response(302, headers={"Location": "https://cdn2.qq.example.com/hop2"})
        if req.url.host == "cdn2.qq.example.com" and req.url.path == "/hop2":
            return httpx.Response(302, headers={"Location": "https://cdn3.qq.example.com/final.png"})
        if req.url.host == "cdn3.qq.example.com" and req.url.path == "/final.png":
            return httpx.Response(200, content=png_bytes)
        if req.url.host == "cdn3.qq.example.com" and req.url.path == "/hop3-too-many":
            return httpx.Response(302, headers={"Location": "https://multimedia.nt.qq.com.cn/direct.png"})
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/too-many-hops":
            return httpx.Response(302, headers={"Location": "https://cdn1.qq.example.com/m1"})
        if req.url.host == "cdn1.qq.example.com" and req.url.path == "/m1":
            return httpx.Response(302, headers={"Location": "https://cdn2.qq.example.com/m2"})
        if req.url.host == "cdn2.qq.example.com" and req.url.path == "/m2":
            return httpx.Response(302, headers={"Location": "https://cdn3.qq.example.com/hop3-too-many"})
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/redir-private-127":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/secret.png"})
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/redir-private-meta":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/redir-private-v6":
            return httpx.Response(302, headers={"Location": "http://[::1]/secret.png"})
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/redir-dns-private":
            return httpx.Response(302, headers={"Location": "https://evil-internal.example.com/secret.png"})
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/not-an-image":
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=b"<html>not png</html>")
        if req.url.host == "multimedia.nt.qq.com.cn" and req.url.path == "/missing":
            return httpx.Response(404, content=b"not found")
        return httpx.Response(404)

    # Deliberately pass follow_redirects=True on the client to verify download_qq_image_to_upload
    # enforces follow_redirects=False per request and re-checks SSRF on every hop!
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler),
        follow_redirects=True,
    ) as client:
        # 1. Normal direct PNG download
        upload = await download_qq_image_to_upload(
            settings,
            "https://multimedia.nt.qq.com.cn/direct.png?rkey=fake_token",
            http_client=client,
            filename_hint="cat.png",
        )
        assert upload["id"].startswith("img_")
        assert upload["mime"] == "image/png"
        assert upload["bytes"] == len(png_bytes)
        assert upload["filename"] == "cat.png"
        saved_path = Path(upload["path"])
        assert saved_path.is_file()
        assert saved_path.read_bytes() == png_bytes

        # 2. Valid 3-hop redirect across public hosts succeeds
        seen_urls.clear()
        upload_redir = await download_qq_image_to_upload(
            settings,
            "https://multimedia.nt.qq.com.cn/hop0",
            http_client=client,
        )
        assert upload_redir["mime"] == "image/png"
        assert len(seen_urls) == 4

        # 3. 4th redirect exceeds max_redirects=3 and is blocked
        seen_urls.clear()
        with pytest.raises(AppError) as exc_many:
            await download_qq_image_to_upload(
                settings,
                "https://multimedia.nt.qq.com.cn/too-many-hops",
                http_client=client,
            )
        assert exc_many.value.code == ERR_QQ_MEDIA_SSRF_BLOCKED
        assert len(seen_urls) == 4

        # 4. Direct private IP URLs blocked with 0 outbound HTTP requests
        for direct_private in (
            "http://127.0.0.1/secret.png",
            "http://10.0.0.1/secret.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/secret.png",
        ):
            seen_urls.clear()
            with pytest.raises(AppError) as exc_direct_ssrf:
                await download_qq_image_to_upload(
                    settings,
                    direct_private,
                    http_client=client,
                )
            assert exc_direct_ssrf.value.code == ERR_QQ_MEDIA_SSRF_BLOCKED
            assert seen_urls == [], f"Private URL unexpectedly sent request: {direct_private}"

        # 5. 302 redirect to loopback / metadata / IPv6 loopback / DNS-private blocked BEFORE hop 1
        for path in (
            "/redir-private-127",
            "/redir-private-meta",
            "/redir-private-v6",
            "/redir-dns-private",
        ):
            seen_urls.clear()
            with pytest.raises(AppError) as exc_ssrf:
                await download_qq_image_to_upload(
                    settings,
                    f"https://multimedia.nt.qq.com.cn{path}",
                    http_client=client,
                )
            assert exc_ssrf.value.code == ERR_QQ_MEDIA_SSRF_BLOCKED
            assert len(seen_urls) == 1, f"Private redirect hop was erroneously fetched for {path}"

        # 6. Non-image magic bytes rejected cleanly without writing new file
        before_files = set(settings.uploads_dir.iterdir())
        with pytest.raises(AppError) as exc_magic:
            await download_qq_image_to_upload(
                settings,
                "https://multimedia.nt.qq.com.cn/not-an-image",
                http_client=client,
            )
        assert exc_magic.value.code == "ERR_INVALID_IMAGE"
        assert set(settings.uploads_dir.iterdir()) == before_files

        # 6. Upstream 404 raises structured download failure
        with pytest.raises(AppError) as exc_404:
            await download_qq_image_to_upload(
                settings,
                "https://multimedia.nt.qq.com.cn/missing",
                http_client=client,
            )
        assert exc_404.value.code == ERR_QQ_MEDIA_DOWNLOAD_FAILED
        assert exc_404.value.status_code == 502


@pytest.mark.asyncio
async def test_download_qq_image_aborts_immediately_on_size_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_dns_map(monkeypatch, {"multimedia.nt.qq.com.cn": ["93.184.216.34"]})
    settings = Settings(data_dir=tmp_path / "data", upload_max_bytes=1024)
    settings.ensure_data_dirs()

    chunks_yielded = 0

    class _LargeByteStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal chunks_yielded
            for _ in range(100):
                chunks_yielded += 1
                yield b"\x89PNG\r\n\x1a\n" + (b"A" * 504)  # 512 bytes per chunk

        async def aclose(self) -> None:
            return None

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/declared-huge":
            return httpx.Response(200, headers={"Content-Length": "9999999"}, content=b"small")
        if req.url.path == "/stream-huge":
            return httpx.Response(200, stream=_LargeByteStream())
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        # Declared Content-Length > max_bytes rejected immediately
        with pytest.raises(AppError) as exc_decl:
            await download_qq_image_to_upload(
                settings,
                "https://multimedia.nt.qq.com.cn/declared-huge",
                http_client=client,
            )
        assert exc_decl.value.code == ERR_QQ_MEDIA_TOO_LARGE
        assert exc_decl.value.status_code == 413

        # Streamed body without Content-Length aborts on the 3rd 512-byte chunk (1536 > 1024)
        chunks_yielded = 0
        with pytest.raises(AppError) as exc_stream:
            await download_qq_image_to_upload(
                settings,
                "https://multimedia.nt.qq.com.cn/stream-huge",
                http_client=client,
            )
        assert exc_stream.value.code == ERR_QQ_MEDIA_TOO_LARGE
        assert exc_stream.value.status_code == 413
        assert chunks_yielded == 3
        assert list(settings.uploads_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_download_qq_image_default_client_pins_ip_host_and_sni(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When http_client is None, default path pins resolved IP, Host header, SNI, and trust_env=False."""
    _mock_dns_map(monkeypatch, {"multimedia.nt.qq.com.cn": ["93.184.216.34"]})
    settings = Settings(data_dir=tmp_path / "data", upload_max_bytes=4096)
    settings.ensure_data_dirs()
    png_bytes = _make_png((200, 100, 50))

    captured_kwargs: list[dict[str, Any]] = []
    captured_requests: list[httpx.Request] = []
    real_async_client = httpx.AsyncClient

    def _mock_transport_handler(req: httpx.Request) -> httpx.Response:
        captured_requests.append(req)
        return httpx.Response(200, content=png_bytes)

    def _client_factory(**kwargs: Any) -> httpx.AsyncClient:
        captured_kwargs.append(dict(kwargs))
        kwargs["transport"] = httpx.MockTransport(_mock_transport_handler)
        return real_async_client(**kwargs)

    monkeypatch.setattr(qq_media.httpx, "AsyncClient", _client_factory)

    upload = await download_qq_image_to_upload(
        settings,
        "https://multimedia.nt.qq.com.cn/pic.png",
    )
    assert upload["mime"] == "image/png"
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["follow_redirects"] is False
    assert captured_kwargs[0]["trust_env"] is False
    assert len(captured_requests) == 1
    assert captured_requests[0].url.host == "93.184.216.34"
    assert captured_requests[0].headers["host"] == "multimedia.nt.qq.com.cn"
    assert captured_requests[0].headers["accept-encoding"] == "identity"
    assert captured_requests[0].extensions["sni_hostname"] == "multimedia.nt.qq.com.cn"


@pytest.mark.asyncio
async def test_download_qq_image_custom_transport_still_pins_ip_and_blocks_gzip_bomb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom non-MockTransport wrappers keep IP pinning; Accept-Encoding=identity & bounded chunks guard gzip bombs."""
    _mock_dns_map(monkeypatch, {"multimedia.nt.qq.com.cn": ["93.184.216.34"]})
    settings = Settings(data_dir=tmp_path / "data", upload_max_bytes=16384)
    settings.ensure_data_dirs()
    png_bytes = _make_png((50, 150, 250))

    # Highly compressible payload: ~600 B compressed -> 512 KiB decompressed (32x upload_max_bytes)
    gzip_bomb = gzip.compress(b"\x89PNG\r\n\x1a\n" + (b"\x00" * (512 * 1024)))
    assert len(gzip_bomb) < settings.upload_max_bytes

    seen_requests: list[httpx.Request] = []
    bomb_chunks_yielded = 0

    class _ChunkedGzipStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal bomb_chunks_yielded
            step = 128
            for offset in range(0, len(gzip_bomb), step):
                bomb_chunks_yielded += 1
                yield gzip_bomb[offset : offset + step]

        async def aclose(self) -> None:
            return None

    class _CustomWrapperTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            seen_requests.append(request)
            if request.url.path == "/bomb.png":
                return httpx.Response(
                    200,
                    headers={"Content-Encoding": "gzip"},
                    stream=_ChunkedGzipStream(),
                )
            return httpx.Response(200, content=png_bytes)

    async with httpx.AsyncClient(transport=_CustomWrapperTransport()) as client:
        # 1. Default allow_test_transport=False: custom wrapper MUST still pin IP, Host, SNI, and Accept-Encoding=identity
        upload = await download_qq_image_to_upload(
            settings,
            "https://multimedia.nt.qq.com.cn/pic.png",
            http_client=client,
        )
        assert upload["mime"] == "image/png"
        assert len(seen_requests) == 1
        assert seen_requests[0].url.host == "93.184.216.34"
        assert seen_requests[0].headers["host"] == "multimedia.nt.qq.com.cn"
        assert seen_requests[0].headers["accept-encoding"] == "identity"
        assert seen_requests[0].extensions["sni_hostname"] == "multimedia.nt.qq.com.cn"

        # 2. Explicit allow_test_transport=True allows unpinned hostname on custom test transport
        seen_requests.clear()
        upload_opt = await download_qq_image_to_upload(
            settings,
            "https://multimedia.nt.qq.com.cn/pic.png",
            http_client=client,
            allow_test_transport=True,
        )
        assert upload_opt["mime"] == "image/png"
        assert len(seen_requests) == 1
        assert seen_requests[0].url.host == "multimedia.nt.qq.com.cn"
        assert seen_requests[0].headers["accept-encoding"] == "identity"

        # 3. Even if an upstream ignores Accept-Encoding: identity and returns gzip bomb,
        #    chunk_size=65536 streaming aborts with 413 ERR_QQ_MEDIA_TOO_LARGE
        seen_requests.clear()
        bomb_chunks_yielded = 0
        with pytest.raises(AppError) as exc_bomb:
            await download_qq_image_to_upload(
                settings,
                "https://multimedia.nt.qq.com.cn/bomb.png",
                http_client=client,
            )
        assert exc_bomb.value.code == ERR_QQ_MEDIA_TOO_LARGE
        assert exc_bomb.value.status_code == 413
        assert bomb_chunks_yielded >= 1
        assert seen_requests[0].headers["accept-encoding"] == "identity"


def test_decode_base64_image_to_upload_variants_and_guards(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", upload_max_bytes=512)
    settings.ensure_data_dirs()
    png_bytes = _make_png((11, 22, 33))
    jpeg_bytes = _make_jpeg_bytes()
    b64_png = base64.b64encode(png_bytes).decode("ascii")
    b64_jpg = base64.b64encode(jpeg_bytes).decode("ascii")

    # 1. Raw base64
    u1 = decode_base64_image_to_upload(settings, b64_png, filename_hint="raw.png")
    assert u1["mime"] == "image/png"
    assert Path(u1["path"]).read_bytes() == png_bytes

    # 2. OneBot base64:// prefix
    u2 = decode_base64_image_to_upload(settings, f"base64://{b64_png}", filename_hint="onebot.png")
    assert u2["mime"] == "image/png"
    assert Path(u2["path"]).read_bytes() == png_bytes

    # 3. Data URI with whitespace/newlines
    spaced_jpg = f"{b64_jpg[:8]}\n  {b64_jpg[8:]}"
    u3 = decode_base64_image_to_upload(
        settings,
        f"data:image/jpeg;base64,{spaced_jpg}",
        filename_hint="photo.jpg",
    )
    assert u3["mime"] == "image/jpeg"
    assert Path(u3["path"]).read_bytes() == jpeg_bytes

    # 4. Reject non-image data URI, invalid base64, non-image magic bytes, and oversized payload
    with pytest.raises(AppError) as exc_non_img_uri:
        decode_base64_image_to_upload(settings, "data:text/html;base64,PGh0bWw+PC9odG1sPg==")
    assert exc_non_img_uri.value.code == "ERR_INVALID_IMAGE"

    with pytest.raises(AppError) as exc_bad_b64:
        decode_base64_image_to_upload(settings, "base64://!!!not_valid_base64!!!")
    assert exc_bad_b64.value.code == "ERR_INVALID_IMAGE"

    svg_b64 = base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>").decode("ascii")
    with pytest.raises(AppError) as exc_svg:
        decode_base64_image_to_upload(settings, f"base64://{svg_b64}")
    assert exc_svg.value.code == "ERR_INVALID_IMAGE"

    oversized_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + (b"Z" * 600)).decode("ascii")
    with pytest.raises(AppError) as exc_big:
        decode_base64_image_to_upload(settings, f"base64://{oversized_b64}")
    assert exc_big.value.code == ERR_QQ_MEDIA_TOO_LARGE
    assert exc_big.value.status_code == 413


def test_load_generated_image_base64_security_and_symlink_blocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    png_bytes = _make_png((7, 8, 9))
    jpg_bytes = _make_jpeg_bytes()

    (settings.generated_images_dir / "gen_ok_1234.png").write_bytes(png_bytes)
    (settings.generated_images_dir / "gen_jpg_5678.jpg").write_bytes(jpg_bytes)
    outside_secret = tmp_path / "outside_secret.png"
    outside_secret.write_bytes(png_bytes)

    # Normal load (with and without file_ext, plus jpeg -> jpg)
    b64_1 = load_generated_image_base64(settings, "gen_ok_1234")
    assert b64_1 is not None
    assert not b64_1.startswith("base64://")
    assert base64.b64decode(b64_1) == png_bytes

    b64_2 = load_generated_image_base64(settings, "gen_jpg_5678", file_ext="jpeg")
    assert b64_2 is not None
    assert base64.b64decode(b64_2) == jpg_bytes

    # Missing asset, unsafe traversal IDs, short ID, invalid ext -> None + warning
    with caplog.at_level(logging.WARNING):
        for bad_id in ("../outside_secret", "..\\outside_secret", "a/b", "abc", "", "bad id!"):
            assert load_generated_image_base64(settings, bad_id) is None
        assert load_generated_image_base64(settings, "gen_missing_9999") is None
        assert load_generated_image_base64(settings, "gen_ok_1234", file_ext="../png") is None
        assert load_generated_image_base64(settings, "gen_ok_1234", file_ext="exe") is None
    assert len(caplog.records) > 0

    # Symlink blocking: attempt real OS symlink; if Windows lacks SeCreateSymbolicLinkPrivilege,
    # explicitly verify via Path.is_symlink guard as fallback.
    symlink_path = settings.generated_images_dir / "gen_sym_1111.png"
    created_real_symlink = False
    try:
        os.symlink(outside_secret, symlink_path)
        created_real_symlink = True
    except (OSError, NotImplementedError):
        symlink_path.write_bytes(png_bytes)
        real_is_symlink = Path.is_symlink

        def _fake_is_symlink(self: Path) -> bool:
            if self.name == "gen_sym_1111.png":
                return True
            return real_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert load_generated_image_base64(settings, "gen_sym_1111", file_ext="png") is None
    assert any("symlink" in r.message.lower() for r in caplog.records)
    assert created_real_symlink or symlink_path.exists()


@pytest.mark.asyncio
async def test_load_tts_audio_base64_success_and_error_isolation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sample_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x10fake_mp3_audio_bytes"

    class _AsyncTTSStub:
        async def load_audio_asset(self, asset_id: str) -> tuple[bytes, str, str]:
            if asset_id == "aud_ok_1234":
                return sample_mp3, "audio/mpeg", '"etag1"'
            if asset_id == "aud_missing":
                raise AppError("ERR_AUDIO_NOT_FOUND", "音频不存在", status_code=404)
            if asset_id == "aud_empty":
                return b"", "audio/mpeg", '"etag_empty"'
            raise RuntimeError("disk I/O error")

    class _SyncTTSStub:
        def load_audio_asset(self, asset_id: str) -> tuple[bytes, str, str]:
            return sample_mp3, "audio/mpeg", '"etag_sync"'

    b64_async = await load_tts_audio_base64(_AsyncTTSStub(), "aud_ok_1234")
    assert b64_async is not None
    assert not b64_async.startswith("base64://")
    assert base64.b64decode(b64_async) == sample_mp3

    b64_sync = await load_tts_audio_base64(_SyncTTSStub(), "aud_sync_1234")
    assert b64_sync == b64_async

    with caplog.at_level(logging.WARNING):
        assert await load_tts_audio_base64(_AsyncTTSStub(), "aud_missing") is None
        assert await load_tts_audio_base64(_AsyncTTSStub(), "aud_empty") is None
        assert await load_tts_audio_base64(_AsyncTTSStub(), "aud_boom") is None
        assert await load_tts_audio_base64(None, "aud_ok_1234") is None
        assert await load_tts_audio_base64(_AsyncTTSStub(), "   ") is None
    assert len(caplog.records) >= 5


@pytest.mark.asyncio
async def test_load_tts_audio_base64_with_real_tts_cache_service(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify load_tts_audio_base64 against a real TTSCacheService + SQLite + disk asset."""
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        tts_service = TTSCacheService(db=db, settings=settings)

        asset_id = "aud_real_1234"
        raw_audio = b"ID3\x03\x00\x00\x00\x00\x00\x08real_tts_mp3_data"
        (settings.audio_dir / f"{asset_id}.mp3").write_bytes(raw_audio)
        await db.execute_write(
            """
            INSERT INTO audio_assets (
              id, content_hash, character_id, provider, model_id,
              voice_id, format, file_path, byte_size, duration_ms, created_at
            )
            VALUES (?, 'hash_real_1', NULL, 'fish_audio', 's1', NULL, 'mp3', ?, ?, 1200, ?)
            """,
            (asset_id, f"{asset_id}.mp3", len(raw_audio), utc_now_iso()),
        )

        encoded = await load_tts_audio_base64(tts_service, asset_id)
        assert encoded is not None
        assert base64.b64decode(encoded) == raw_audio

        with caplog.at_level(logging.WARNING):
            assert await load_tts_audio_base64(tts_service, "aud_nonexistent_99") is None
            assert await load_tts_audio_base64(tts_service, "../escape") is None
        assert len(caplog.records) >= 2
    finally:
        await db.close()


# ===========================================================================
# 2. realtime.ws_hub — internal event listeners (0 clients, isolation, 2/3-arg)
# ===========================================================================


@pytest.mark.asyncio
async def test_ws_hub_event_listeners_fire_with_zero_clients_and_isolate_errors() -> None:
    hub = WSHub()
    assert hub.active_count() == 0

    seen_2arg_sync: list[tuple[str, dict[str, Any]]] = []
    seen_2arg_async: list[tuple[str, dict[str, Any]]] = []
    seen_3arg_async: list[tuple[str, dict[str, Any], frozenset[str] | None]] = []

    def _bad_listener(event_type: str, payload: dict[str, Any]) -> None:
        raise RuntimeError(f"boom on {event_type}")

    def _mutating_2arg_sync(event_type: str, payload: dict[str, Any]) -> None:
        seen_2arg_sync.append((event_type, dict(payload)))
        payload["mutated"] = True

    async def _good_2arg_async(event_type: str, payload: dict[str, Any]) -> None:
        await asyncio.sleep(0)
        seen_2arg_async.append((event_type, payload))

    async def _good_3arg_async(
        event_type: str,
        payload: dict[str, Any],
        client_types: frozenset[str] | None,
    ) -> None:
        await asyncio.sleep(0)
        seen_3arg_async.append((event_type, payload, client_types))

    hub.add_event_listener(_bad_listener)
    hub.add_event_listener(_mutating_2arg_sync)
    hub.add_event_listener(_mutating_2arg_sync)  # idempotent dedupe
    hub.add_event_listener(_good_2arg_async)
    hub.add_event_listener(_good_3arg_async)

    orig_payload = {"message_id": 42, "room_key": "phone:dm:char_a"}
    sent_count = await hub.broadcast("message.new", orig_payload)
    assert sent_count == 0
    assert "mutated" not in orig_payload
    assert len(seen_2arg_sync) == 1
    assert seen_2arg_sync[0] == ("message.new", {"message_id": 42, "room_key": "phone:dm:char_a"})
    assert seen_2arg_async == [("message.new", {"message_id": 42, "room_key": "phone:dm:char_a"})]
    assert seen_3arg_async == [("message.new", {"message_id": 42, "room_key": "phone:dm:char_a"}, None)]

    # With client_types filter and still 0 connected clients, listeners still fire with frozenset
    sent_filtered = await hub.broadcast(
        "proactive.push",
        {"record_id": 7},
        client_types=("web",),
    )
    assert sent_filtered == 0
    assert seen_3arg_async[-1] == ("proactive.push", {"record_id": 7}, frozenset({"web"}))

    # With connected WS client, broadcast return value still reflects WS delivery count only
    web_ws = _FakeWebSocket()
    hub.register(web_ws, client_type="web")
    sent_with_client = await hub.broadcast("message.image_ready", {"asset_id": "gen_1"})
    assert sent_with_client == 1
    assert len(web_ws.sent) == 1
    assert web_ws.sent[0]["type"] == "message.image_ready"
    assert seen_2arg_async[-1] == ("message.image_ready", {"asset_id": "gen_1"})

    # remove_event_listener works cleanly and is idempotent
    hub.remove_event_listener(_good_2arg_async)
    hub.remove_event_listener(_good_2arg_async)
    prev_len = len(seen_2arg_async)
    await hub.broadcast("message.audio_ready", {"audio_asset_id": "aud_1"})
    assert len(seen_2arg_async) == prev_len
    assert seen_3arg_async[-1] == ("message.audio_ready", {"audio_asset_id": "aud_1"}, None)


# ===========================================================================
# 3. proactive.dispatcher — QQ bridge hook & ntfy suppression / fallback
# ===========================================================================


async def _setup_dispatcher_env(
    tmp_path: Path,
    *,
    qq_bridge_service: Any = None,
) -> dict[str, Any]:
    settings = Settings(data_dir=tmp_path / "data", admin_password="HookTestPassword!2026")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    await run_migrations(db)
    secrets = SecretManager(settings.secret_path)

    now = utc_now_iso()
    await db.execute_write(
        """
        INSERT INTO characters (
          id, name, aliases_json, avatar_url, short_bio, persona_text,
          default_routine_json, tts_provider, tts_voice_id, tts_config_json,
          sort_order, enabled, created_at, updated_at
        )
        VALUES ('char_a', '角色A', '[]', NULL, '测试简介', '测试人设', '{}', 'fish_audio', NULL, '{}', 1, 1, ?, ?)
        """,
        (now, now),
    )

    await save_proactive_config(
        db,
        secrets,
        {
            "enabled": True,
            "ntfy_enabled": True,
            "ntfy_url": "http://127.0.0.1:8415",
            "ntfy_topic": "qq_hook_test_topic",
            "public_base_url": "https://town.example.com",
            "ntfy_token": "tk_hook_test_1234",
            "native_apk_push_enabled": False,
        },
    )

    captured_ntfy: list[httpx.Request] = []

    def _ntfy_handler(req: httpx.Request) -> httpx.Response:
        captured_ntfy.append(req)
        return httpx.Response(200, json={"id": "ntfy_1"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ntfy_handler))
    ws_hub = WSHub()
    dispatcher = PushDispatcher(
        db,
        settings,
        secrets,
        ws_hub=ws_hub,
        http_client=http_client,
        qq_bridge_service=qq_bridge_service,
    )

    record_id = await db.execute_write(
        """
        INSERT INTO proactive_records (
          character_id, intent, dedupe_key, status,
          judge_result_json, message_id, delivery_channel,
          fallback_used, error_text, created_at, updated_at
        )
        VALUES ('char_a', 'life', 'qq_hook_dedupe_1', 'pending', NULL, NULL, NULL, 0, NULL, ?, ?)
        """,
        (now, now),
    )

    return {
        "db": db,
        "settings": settings,
        "ws_hub": ws_hub,
        "http_client": http_client,
        "dispatcher": dispatcher,
        "captured_ntfy": captured_ntfy,
        "record_id": record_id,
    }


@pytest.mark.asyncio
async def test_push_dispatcher_qq_delivered_and_suppresses_ntfy(tmp_path: Path) -> None:
    qq_calls: list[dict[str, Any]] = []

    class _QQDeliveredSuppress:
        async def deliver_proactive(self, **kwargs: Any) -> dict[str, Any]:
            qq_calls.append(kwargs)
            return {"delivered": True, "suppress_ntfy": True, "error": None}

    env = await _setup_dispatcher_env(tmp_path, qq_bridge_service=_QQDeliveredSuppress())
    try:
        web_ws = _FakeWebSocket()
        env["ws_hub"].register(web_ws, client_type="web")

        res = await env["dispatcher"].dispatch(
            record_id=env["record_id"],
            character_id="char_a",
            character_name="角色A",
            message_id=101,
            content="刚泡好茶，要不要歇一会？",
            intent="care",
            room_key="phone:dm:char_a",
        )
        assert res.ok is True
        assert res.delivery_channel == "qq_bridge"
        assert res.status == "dispatched"
        assert res.fallback_used is False
        assert res.record_id == env["record_id"]
        assert res.web_clients_notified == 1
        assert res.error is None

        # Stage 1 Web WS was notified, QQ received exact payload, ntfy was completely suppressed!
        assert len(web_ws.sent) == 1
        assert len(qq_calls) == 1
        assert qq_calls[0] == {
            "record_id": env["record_id"],
            "character_id": "char_a",
            "character_name": "角色A",
            "message_id": 101,
            "content": "刚泡好茶，要不要歇一会？",
            "intent": "care",
            "room_key": "phone:dm:char_a",
        }
        assert len(env["captured_ntfy"]) == 0

        rec = await env["db"].fetchone(
            "SELECT status, delivery_channel, fallback_used, error_text FROM proactive_records WHERE id = ?",
            (env["record_id"],),
        )
        assert rec is not None
        assert rec["status"] == "dispatched"
        assert rec["delivery_channel"] == "qq_bridge"
        assert int(rec["fallback_used"]) == 0
        assert rec["error_text"] is None
    finally:
        await env["http_client"].aclose()
        await env["db"].close()


@pytest.mark.asyncio
async def test_push_dispatcher_qq_delivered_without_suppress_continues_to_ntfy(
    tmp_path: Path,
) -> None:
    qq_calls: list[dict[str, Any]] = []

    class _QQDeliveredNoSuppress:
        async def deliver_proactive(self, **kwargs: Any) -> dict[str, Any]:
            qq_calls.append(kwargs)
            return {"delivered": True, "suppress_ntfy": False, "error": None}

    env = await _setup_dispatcher_env(tmp_path, qq_bridge_service=_QQDeliveredNoSuppress())
    try:
        res = await env["dispatcher"].dispatch(
            record_id=env["record_id"],
            character_id="char_a",
            character_name="角色A",
            message_id=102,
            content="双通道提醒测试",
            intent="life",
        )
        assert res.ok is True
        assert res.delivery_channel == "ntfy"
        assert res.status == "dispatched"
        assert len(qq_calls) == 1
        assert len(env["captured_ntfy"]) == 1
    finally:
        await env["http_client"].aclose()
        await env["db"].close()


@pytest.mark.asyncio
async def test_push_dispatcher_qq_failure_and_exception_fallback_to_ntfy(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Case A: QQ returns delivered=False (even if suppress_ntfy=True) -> falls back to ntfy
    class _QQFailed:
        async def deliver_proactive(self, **kwargs: Any) -> dict[str, Any]:
            return {"delivered": False, "suppress_ntfy": True, "error": "bot_offline"}

    env_fail = await _setup_dispatcher_env(tmp_path / "fail", qq_bridge_service=_QQFailed())
    try:
        with caplog.at_level(logging.WARNING):
            res_fail = await env_fail["dispatcher"].dispatch(
                record_id=env_fail["record_id"],
                character_id="char_a",
                character_name="角色A",
                message_id=103,
                content="QQ 离线回退 ntfy 测试",
                intent="life",
            )
        assert res_fail.ok is True
        assert res_fail.delivery_channel == "ntfy"
        assert len(env_fail["captured_ntfy"]) == 1
        assert any("delivered=False" in r.message for r in caplog.records)
    finally:
        await env_fail["http_client"].aclose()
        await env_fail["db"].close()

    # Case B: QQ raises unexpected exception -> isolated, falls back to ntfy cleanly
    class _QQBoom:
        async def deliver_proactive(self, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("onebot websocket reset")

    caplog.clear()
    env_exc = await _setup_dispatcher_env(tmp_path / "exc", qq_bridge_service=_QQBoom())
    try:
        with caplog.at_level(logging.WARNING):
            res_exc = await env_exc["dispatcher"].dispatch(
                record_id=env_exc["record_id"],
                character_id="char_a",
                character_name="角色A",
                message_id=104,
                content="QQ 异常回退 ntfy 测试",
                intent="life",
            )
        assert res_exc.ok is True
        assert res_exc.delivery_channel == "ntfy"
        assert len(env_exc["captured_ntfy"]) == 1
        assert any("raised an exception" in r.message for r in caplog.records)
    finally:
        await env_exc["http_client"].aclose()
        await env_exc["db"].close()


@pytest.mark.asyncio
async def test_push_dispatcher_test_push_does_not_invoke_qq_bridge(tmp_path: Path) -> None:
    qq_calls: list[dict[str, Any]] = []

    class _QQTracker:
        async def deliver_proactive(self, **kwargs: Any) -> dict[str, Any]:
            qq_calls.append(kwargs)
            return {"delivered": True, "suppress_ntfy": True, "error": None}

    env = await _setup_dispatcher_env(tmp_path, qq_bridge_service=_QQTracker())
    try:
        res = await env["dispatcher"].send_test_push("char_a", "仅测试 ntfy 推送")
        assert res.ok is True
        assert res.delivery_channel == "ntfy"
        assert len(qq_calls) == 0
        assert len(env["captured_ntfy"]) == 1
    finally:
        await env["http_client"].aclose()
        await env["db"].close()
