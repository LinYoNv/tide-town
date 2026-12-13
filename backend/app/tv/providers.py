"""Pure-HTTP source resolvers for Bilibili, Douyin (cookie-less), and direct video URLs."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

import httpx

from app.config import AppError
from app.tv.models import (
    ERR_TV_PARSE_FAILED,
    ERR_TV_SSRF_BLOCKED,
    ERR_TV_UNSUPPORTED_SOURCE,
    DanmakuPeak,
    PlaybackMode,
    TimelineCue,
    TvSourceKind,
)
from app.tv.safety import (
    BILIBILI_MEDIA_HOST_SUFFIXES,
    DOUYIN_MEDIA_HOST_SUFFIXES,
    EndpointRiskGate,
    resolve_and_validate_url,
    resolve_safe_redirect_url,
    safe_fetch_bytes,
)
from app.tv.text_filters import (
    filter_danmaku,
    parse_bilibili_danmaku_xml,
    validate_bilibili_ai_subtitle,
)

logger = logging.getLogger(__name__)

BILIBILI_DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
MOBILE_SAFARI_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
)

BILIBILI_API_HOST_SUFFIXES: tuple[str, ...] = (
    "bilibili.com",
    "b23.tv",
    "bili2233.cn",
    "hdslb.com",
    "biliapi.com",
    "biliapi.net",
)

DOUYIN_API_HOST_SUFFIXES: tuple[str, ...] = (
    "douyin.com",
    "iesdouyin.com",
    "snssdk.com",
    "amemv.com",
)

DIRECT_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".webm", ".m4v", ".mov")

# Standard Bilibili WBI mixin permutation table
WBI_MIXIN_KEY_ENC_TAB: tuple[int, ...] = (
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
)
_WBI_FILTER_CHARS_RE = re.compile(r"[!'()*]")
_WBI_CACHE_TTL_SEC = 6 * 3600.0
_SPI_CACHE_TTL_SEC = 6 * 3600.0
_BILI_RISK_CODES: frozenset[int] = frozenset({-352, -403, -412, -509, -799})
_BILI_WBI_INVALIDATE_CODES: frozenset[int] = frozenset({-352, -403, -412})

_BVID_RE = re.compile(r"(BV[0-9A-Za-z]{10})")
_AVID_RE = re.compile(r"(?:^|/|\b)av(\d+)", re.IGNORECASE)
_DISALLOWED_SCHEME_PREFIX_RE = re.compile(
    r"^(?:(?:file|ftp|ftps|javascript|vbscript|data|blob|about|chrome|gopher|dict|ldap|ldaps|ws|wss|ssh|telnet):|"
    r"(?!https?://)[a-z][a-z0-9+.-]*://)",
    re.IGNORECASE,
)
_EMBEDDED_HTTP_URL_RE = re.compile(
    r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&()*+,;=%]+",
    re.IGNORECASE,
)
_SCHEMELESS_KNOWN_URL_RE = re.compile(
    r"(?<![A-Za-z0-9._/@:-])"
    r"(?:(?:[a-z0-9-]+\.)*(?:bilibili\.com|b23\.tv|bili2233\.cn|douyin\.com|iesdouyin\.com))"
    r"/[A-Za-z0-9\-._~:/?#\[\]@!$&()*+,;=%]+",
    re.IGNORECASE,
)
_STANDALONE_BVID_RE = re.compile(r"(?<![A-Za-z0-9_/.:-])(BV[0-9A-Za-z]{10})(?![A-Za-z0-9_])")
_PURE_AVID_RE = re.compile(r"^av(\d{1,12})$", re.IGNORECASE)
_STANDALONE_AVID_RE = re.compile(r"(?<![A-Za-z0-9_/.:-])av(\d{4,12})(?![A-Za-z0-9_])", re.IGNORECASE)
_MAX_BILIBILI_BACKUP_URLS = 4
_DOUYIN_AWEME_ID_RE = re.compile(
    r"/(?:share/)?(?:video|note|slides)/(\d{8,24})(?:[/?#]|$)",
    re.IGNORECASE,
)
_DOUYIN_ANTI_BOT_RE = re.compile(
    r"(verifycenter|captcha|baxia|waf_js|滑动拼图|安全验证|请完成验证|验证码|访问过于频繁)",
    re.IGNORECASE,
)


@dataclass
class ParsedMediaResult:
    source_kind: TvSourceKind
    external_id: str
    source_url: str
    title: str
    author: str = ""
    description: str = ""
    duration_sec: float = 0.0
    raw_cover_url: str | None = None
    playback_mode: PlaybackMode = "metadata_only"
    upstream_stream_url: str | None = None
    upstream_backup_urls: list[str] = field(default_factory=list)
    upstream_stream_headers: dict[str, str] = field(default_factory=dict)
    direct_playback_url: str | None = None
    iframe_url: str | None = None
    subtitle_cues: list[TimelineCue] = field(default_factory=list)
    danmaku_peaks: list[DanmakuPeak] = field(default_factory=list)
    danmaku_summary: str = ""
    degradation_reason: str | None = None


def _strip_trailing_url_punctuation(url: str) -> str:
    """Trim sentence-ending punctuation and unbalanced closing brackets from an extracted URL."""
    cleaned = url
    while cleaned:
        last = cleaned[-1]
        if last in ".,;:!?":
            cleaned = cleaned[:-1]
            continue
        if last == ")" and cleaned.count(")") > cleaned.count("("):
            cleaned = cleaned[:-1]
            continue
        if last == "]" and cleaned.count("]") > cleaned.count("["):
            cleaned = cleaned[:-1]
            continue
        break
    return cleaned


def normalize_or_extract_source_url(raw: str) -> str:
    """Normalize pasted URLs, schemeless Bilibili/Douyin links, bare BV/av IDs, or App share text.

    Strictly preserves disallowed schemes (e.g. ``file://``, ``javascript:``, ``ftp://``) and
    raw private-IP URLs without rewriting so downstream detectors and SSRF checks reject them.
    """
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text:
        return ""

    # Never rewrite or extract out of explicitly disallowed URI schemes
    if _DISALLOWED_SCHEME_PREFIX_RE.match(text):
        return text

    # Direct single http(s) URL without whitespace:
    # - Pure ASCII URL: return as-is (trimmed of trailing unbalanced punctuation only when needed)
    # - Non-ASCII direct video URL (e.g. Chinese .mp4 filename): preserve verbatim
    # - Non-ASCII glued share text (e.g. "https://v.douyin.com/abc/复制此链接"): fall through to extractor
    if text.lower().startswith(("http://", "https://")) and not any(ch.isspace() for ch in text):
        if text.isascii():
            return text
        parsed_direct = urlsplit(text)
        if any((parsed_direct.path or "").lower().endswith(ext) for ext in DIRECT_VIDEO_EXTENSIONS):
            return text

    # Protocol-relative URL for known Bilibili/Douyin hosts (e.g. //www.bilibili.com/video/BV...)
    if text.startswith("//") and not any(ch.isspace() for ch in text):
        proto_candidate = "https:" + text
        if urlsplit(proto_candidate).hostname:
            return proto_candidate

    # Extract first valid http(s):// URL embedded in share text
    for match in _EMBEDDED_HTTP_URL_RE.finditer(text):
        candidate = _strip_trailing_url_punctuation(match.group(0))
        if urlsplit(candidate).hostname:
            return candidate

    # Extract first schemeless known Bilibili / Douyin URL and prepend https://
    schemeless_match = _SCHEMELESS_KNOWN_URL_RE.search(text)
    if schemeless_match:
        candidate = _strip_trailing_url_punctuation(schemeless_match.group(0))
        full_candidate = f"https://{candidate}"
        if urlsplit(full_candidate).hostname:
            return full_candidate

    # Pure or share-text standalone Bilibili BV ID (case-sensitive)
    bvid_match = _STANDALONE_BVID_RE.search(text)
    if bvid_match:
        return f"https://www.bilibili.com/video/{bvid_match.group(1)}"

    # Pure av<digits> or standalone av<digits>
    pure_av_match = _PURE_AVID_RE.fullmatch(text)
    if pure_av_match:
        return f"https://www.bilibili.com/video/av{pure_av_match.group(1)}"
    standalone_av_match = _STANDALONE_AVID_RE.search(text)
    if standalone_av_match:
        return f"https://www.bilibili.com/video/av{standalone_av_match.group(1)}"

    return text


def detect_source_kind(url: str) -> TvSourceKind | None:
    """Identify supported TV source kind from a URL, schemeless link, BV/av ID, or share text."""
    normalized = normalize_or_extract_source_url(url)
    if not normalized:
        return None
    parsed = urlsplit(normalized)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return None
    path = parsed.path or ""
    path_lower = path.lower()
    query = parse_qs(parsed.query)

    # 1. Bilibili shortlinks & video pages
    if host in ("b23.tv", "bili2233.cn") or host.endswith((".b23.tv", ".bili2233.cn")):
        return "bilibili"
    if host == "bilibili.com" or host.endswith(".bilibili.com"):
        if (
            _BVID_RE.search(path)
            or _AVID_RE.search(path)
            or "bvid" in query
            or "aid" in query
            or host == "player.bilibili.com"
        ):
            return "bilibili"

    # 2. Douyin shortlinks & share/video/note/slides pages
    if host == "v.douyin.com":
        return "douyin"
    if (
        host == "douyin.com"
        or host.endswith(".douyin.com")
        or host == "iesdouyin.com"
        or host.endswith(".iesdouyin.com")
    ):
        if (
            any(seg in path_lower for seg in ("/video/", "/note/", "/slides/"))
            or "modal_id" in query
        ):
            return "douyin"

    # 3. Direct video files
    if any(path_lower.endswith(ext) for ext in DIRECT_VIDEO_EXTENSIONS):
        return "direct_url"

    return None


def get_wbi_mixin_key(img_key: str, sub_key: str) -> str:
    """Derive 32-character Bilibili WBI mixin key from ``img_key`` + ``sub_key``."""
    raw = f"{img_key}{sub_key}"
    return "".join(raw[i] for i in WBI_MIXIN_KEY_ENC_TAB if i < len(raw))[:32]


def sign_wbi_params(
    params: dict[str, Any],
    img_key: str,
    sub_key: str,
    *,
    wts: int | None = None,
) -> dict[str, str]:
    """Sign query parameters using Bilibili WBI ``w_rid`` + ``wts`` scheme."""
    mixin_key = get_wbi_mixin_key(img_key, sub_key)
    signed: dict[str, str] = {}
    for key, val in params.items():
        if val is None:
            continue
        cleaned_val = _WBI_FILTER_CHARS_RE.sub("", str(val))
        signed[str(key)] = cleaned_val
    signed["wts"] = str(int(time.time()) if wts is None else int(wts))

    sorted_items = sorted(signed.items(), key=lambda kv: kv[0])
    query = urlencode(sorted_items, quote_via=quote)
    w_rid = hashlib.md5((query + mixin_key).encode("utf-8")).hexdigest()
    result = dict(sorted_items)
    result["w_rid"] = w_rid
    return result


def build_bilibili_iframe_url(
    *,
    bvid: str = "",
    aid: int | str = "",
    page: int = 1,
) -> str:
    """Build official Bilibili embed player URL for graceful iframe fallback."""
    safe_page = max(1, int(page))
    if bvid:
        return (
            f"https://player.bilibili.com/player.html"
            f"?bvid={quote(bvid, safe='')}&page={safe_page}&danmaku=0&autoplay=0"
        )
    return (
        f"https://player.bilibili.com/player.html"
        f"?aid={quote(str(aid), safe='')}&page={safe_page}&danmaku=0&autoplay=0"
    )


def _normalize_https_url(raw_url: str | None) -> str | None:
    if not raw_url or not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    if cleaned.startswith("//"):
        return "https:" + cleaned
    if cleaned.startswith("http://"):
        parsed = urlsplit(cleaned)
        host = (parsed.hostname or "").lower()
        if host.endswith(("hdslb.com", "biliimg.com", "douyinpic.com")):
            return "https://" + cleaned[len("http://") :]
    return cleaned


def _host_matches_suffixes(hostname: str, suffixes: tuple[str, ...]) -> bool:
    norm = (hostname or "").strip().lower().rstrip(".")
    if not norm:
        return False
    for raw_suffix in suffixes:
        suffix = raw_suffix.strip().lower().lstrip(".")
        if suffix and (norm == suffix or norm.endswith("." + suffix)):
            return True
    return False


def _rank_bilibili_playurl_candidate(url: str) -> int:
    """Prioritize stable official Bilibili upos/bilivideo.com mirrors ahead of mcdn and PCDN nodes."""
    host = (urlsplit(url).hostname or "").strip().lower().rstrip(".")
    if not host:
        return 99
    is_mcdn = host == "mcdn.bilivideo.cn" or host.endswith(".mcdn.bilivideo.cn") or ".mcdn." in f".{host}."
    is_bilivideo_com = host == "bilivideo.com" or host.endswith(".bilivideo.com")
    if is_bilivideo_com and not is_mcdn:
        return 0 if host.startswith("upos-") else 1
    if _host_matches_suffixes(host, BILIBILI_MEDIA_HOST_SUFFIXES):
        return 3 if is_mcdn else 2
    return 4


def _normalize_bilibili_stream_candidate(raw_url: Any) -> str | None:
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    parsed = urlsplit(cleaned)
    if (parsed.scheme or "").lower() not in ("http", "https") or not parsed.hostname:
        return None
    return cleaned


def _extract_wbi_key_stem(url_str: str) -> str:
    path = urlsplit(url_str or "").path
    name = path.rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def _extract_bilibili_ids(url: str) -> tuple[str | None, str | None, int]:
    parsed = urlsplit(url)
    query = parse_qs(parsed.query)
    bvid: str | None = None
    aid: str | None = None

    bvid_match = _BVID_RE.search(parsed.path or "")
    if bvid_match:
        bvid = bvid_match.group(1)
    elif "bvid" in query and query["bvid"]:
        m = _BVID_RE.search(query["bvid"][0])
        if m:
            bvid = m.group(1)

    if not bvid:
        aid_match = _AVID_RE.search(parsed.path or "")
        if aid_match:
            aid = aid_match.group(1)
        elif "aid" in query and query["aid"] and query["aid"][0].isdigit():
            aid = query["aid"][0]

    page = 1
    raw_p = (query.get("p") or query.get("page") or ["1"])[0]
    if raw_p.isdigit():
        page = max(1, int(raw_p))

    return bvid, aid, page


def _extract_douyin_aweme_id(url: str) -> str | None:
    parsed = urlsplit(url)
    match = _DOUYIN_AWEME_ID_RE.search(parsed.path or "")
    if match:
        return match.group(1)
    query = parse_qs(parsed.query)
    for key in ("modal_id", "aweme_id", "item_ids"):
        vals = query.get(key)
        if vals and vals[0].isdigit():
            return vals[0]
    return None


def extract_router_data_json(html_text: str) -> dict[str, Any] | None:
    """Safely extract ``window._ROUTER_DATA = {...}`` JSON object from Douyin share HTML."""
    marker = re.search(r"window\._ROUTER_DATA\s*=\s*", html_text)
    if not marker:
        return None
    start = html_text.find("{", marker.end())
    if start == -1:
        return None
    decoder = json.JSONDecoder()
    try:
        obj, _end = decoder.raw_decode(html_text, start)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse Douyin _ROUTER_DATA JSON: %s", exc)
        return None
    return obj if isinstance(obj, dict) else None


def _pick_bilibili_subtitle_track(subtitles: list[dict[str, Any]]) -> dict[str, Any] | None:
    valid_tracks = [
        track
        for track in subtitles
        if isinstance(track, dict) and str(track.get("subtitle_url") or "").strip()
    ]
    if not valid_tracks:
        return None

    def _priority(track: dict[str, Any]) -> tuple[int, int]:
        lan = str(track.get("lan") or "").lower()
        is_ai = 1 if (lan.startswith("ai-") or "/ai_subtitle/" in str(track.get("subtitle_url") or "").lower()) else 0
        if lan in ("zh-cn", "zh-hans"):
            return (0, is_ai)
        if lan in ("ai-zh", "zh-hant", "zh"):
            return (1, is_ai)
        if "zh" in lan:
            return (2, is_ai)
        if lan.startswith("en"):
            return (3, is_ai)
        return (4, is_ai)

    valid_tracks.sort(key=_priority)
    return valid_tracks[0]


@dataclass
class _WbiKeyCache:
    img_key: str
    sub_key: str
    fetched_at: float


@dataclass
class _SpiCookieCache:
    buvid3: str
    buvid4: str
    fetched_at: float


class TvSourceResolver:
    """Pure-HTTP resolver supporting Bilibili, Douyin (cookie-less), and direct video URLs."""

    def __init__(
        self,
        *,
        risk_gate: EndpointRiskGate | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._risk_gate = risk_gate or EndpointRiskGate()
        self._transport = transport
        self._wbi_cache: _WbiKeyCache | None = None
        self._spi_cache: _SpiCookieCache | None = None

    @property
    def risk_gate(self) -> EndpointRiskGate:
        return self._risk_gate

    async def aclose(self) -> None:
        """Release cached transient state (all HTTP fetches use bounded per-hop clients)."""
        self._wbi_cache = None
        self._spi_cache = None

    async def resolve_url(
        self,
        url: str,
        *,
        forced_kind: TvSourceKind | None = None,
    ) -> ParsedMediaResult:
        raw_url = (url or "").strip()
        if not raw_url:
            raise AppError(ERR_TV_UNSUPPORTED_SOURCE, "请提供有效的视频链接", status_code=400)

        normalized_url = normalize_or_extract_source_url(raw_url)
        if not normalized_url:
            raise AppError(ERR_TV_UNSUPPORTED_SOURCE, "请提供有效的视频链接", status_code=400)
        if normalized_url != raw_url:
            logger.info("Normalized TV source input -> %s", normalized_url)

        kind = forced_kind or detect_source_kind(normalized_url)
        if kind == "bilibili":
            return await self._resolve_bilibili(normalized_url)
        if kind == "douyin":
            return await self._resolve_douyin(normalized_url)
        if kind == "direct_url":
            return await self._resolve_direct_video(normalized_url)

        logger.warning(
            "Unsupported TV source URL: %r (normalized=%r, forced_kind=%r)",
            raw_url,
            normalized_url,
            forced_kind,
        )
        raise AppError(
            ERR_TV_UNSUPPORTED_SOURCE,
            "暂不支持该链接格式（当前支持 B 站、抖音或直链 MP4/WebM/M4V/MOV）",
            status_code=400,
        )

    # ------------------------------------------------------------------
    # Direct video URL
    # ------------------------------------------------------------------

    async def _resolve_direct_video(self, url: str) -> ParsedMediaResult:
        # Strict SSRF check: scheme, public IP, anti-mixed-DNS
        await resolve_and_validate_url(url)
        parsed = urlsplit(url)
        filename = unquote(Path(parsed.path or "").name).strip()
        title = Path(filename).stem.strip() if filename else ""
        if not title:
            title = "直链视频"
        ext_id = "direct_" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        return ParsedMediaResult(
            source_kind="direct_url",
            external_id=ext_id,
            source_url=url,
            title=title[:120],
            playback_mode="direct_video",
            direct_playback_url=url,
        )

    # ------------------------------------------------------------------
    # Bilibili 100% pure HTTP stack
    # ------------------------------------------------------------------

    def _bilibili_api_headers(self, *, include_spi_cookie: bool = True) -> dict[str, str]:
        headers = {
            "User-Agent": BILIBILI_DESKTOP_UA,
            "Referer": "https://www.bilibili.com/",
            "Origin": "https://www.bilibili.com",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9",
        }
        if include_spi_cookie and self._spi_cache is not None:
            cookies: list[str] = []
            if self._spi_cache.buvid3:
                cookies.append(f"buvid3={self._spi_cache.buvid3}")
            if self._spi_cache.buvid4:
                cookies.append(f"buvid4={self._spi_cache.buvid4}")
            if cookies:
                headers["Cookie"] = "; ".join(cookies)
        return headers

    async def _fetch_bili_json(
        self,
        url: str,
        *,
        group: str,
        include_spi_cookie: bool = True,
        invalidate_wbi_on_risk: bool = False,
        max_bytes: int = 2_000_000,
        timeout_s: float = 10.0,
    ) -> tuple[dict[str, Any] | None, str | None]:
        ok, wait_s = self._risk_gate.check_available(group)
        if not ok:
            logger.warning(
                "Bilibili group=%s skipped due to active risk cooldown (%.1fs remaining)",
                group,
                wait_s,
            )
            return None, f"接口处于冷却保护中（约 {int(wait_s) + 1} 秒后恢复）"

        try:
            raw_bytes, _ct, _final = await safe_fetch_bytes(
                url,
                headers=self._bilibili_api_headers(include_spi_cookie=include_spi_cookie),
                max_bytes=max_bytes,
                timeout_s=timeout_s,
                allowed_host_suffixes=BILIBILI_API_HOST_SUFFIXES,
                trust_env=False,
                transport=self._transport,
            )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.warning("Bilibili HTTP %d on group=%s url=%s", status, group, url)
            if status in (403, 412, 429):
                self._risk_gate.record_failure(group, status_code=status)
            if invalidate_wbi_on_risk and status == 412:
                logger.warning("Invalidating cached Bilibili WBI keys after HTTP 412")
                self._wbi_cache = None
            return None, f"B 站接口返回 HTTP {status}"
        except AppError as exc:
            if exc.code == ERR_TV_SSRF_BLOCKED:
                raise
            logger.warning("Bilibili AppError on group=%s: %s", group, exc.message)
            return None, exc.message
        except Exception as exc:
            logger.warning("Bilibili network error on group=%s: %s", group, exc)
            return None, "B 站网络请求失败"

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            logger.warning("Bilibili invalid JSON on group=%s: %s", group, exc)
            return None, "B 站响应解析失败"

        if not isinstance(payload, dict):
            return None, "B 站响应格式异常"

        code = payload.get("code")
        if isinstance(code, int) and code != 0:
            msg = str(payload.get("message") or f"code={code}")
            logger.warning("Bilibili API code=%d on group=%s message=%r", code, group, msg)
            if code in _BILI_RISK_CODES:
                self._risk_gate.record_failure(group, status_code=code)
            if invalidate_wbi_on_risk and code in _BILI_WBI_INVALIDATE_CODES:
                logger.warning("Invalidating cached Bilibili WBI keys after code=%d", code)
                self._wbi_cache = None
            return None, f"B 站接口风控或拒绝 (code={code})"

        self._risk_gate.record_success(group)
        return payload, None

    async def _ensure_spi_cookies(self) -> None:
        now = time.monotonic()
        if self._spi_cache is not None and (now - self._spi_cache.fetched_at) < _SPI_CACHE_TTL_SEC:
            return
        payload, _err = await self._fetch_bili_json(
            "https://api.bilibili.com/x/frontend/finger/spi",
            group="bili_nav",
            include_spi_cookie=False,
            max_bytes=256_000,
            timeout_s=8.0,
        )
        if not payload:
            return
        data = payload.get("data")
        if isinstance(data, dict):
            b3 = str(data.get("b_3") or "").strip()
            b4 = str(data.get("b_4") or "").strip()
            if b3 or b4:
                self._spi_cache = _SpiCookieCache(buvid3=b3, buvid4=b4, fetched_at=now)

    async def _ensure_wbi_keys(self) -> tuple[str, str] | None:
        now = time.monotonic()
        if self._wbi_cache is not None and (now - self._wbi_cache.fetched_at) < _WBI_CACHE_TTL_SEC:
            return self._wbi_cache.img_key, self._wbi_cache.sub_key

        ok, wait_s = self._risk_gate.check_available("bili_nav")
        if not ok:
            logger.warning("Bilibili WBI nav skipped due to cooldown (%.1fs)", wait_s)
            return None

        # /x/web-interface/nav returns code=-101 when logged out, yet STILL includes wbi_img!
        try:
            raw_bytes, _ct, _final = await safe_fetch_bytes(
                "https://api.bilibili.com/x/web-interface/nav",
                headers=self._bilibili_api_headers(include_spi_cookie=True),
                max_bytes=512_000,
                timeout_s=8.0,
                allowed_host_suffixes=BILIBILI_API_HOST_SUFFIXES,
                trust_env=False,
                transport=self._transport,
            )
            payload = json.loads(raw_bytes.decode("utf-8"))
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.warning("Bilibili WBI nav HTTP %d", status)
            if status in (403, 412, 429):
                self._risk_gate.record_failure("bili_nav", status_code=status)
            return None
        except AppError as exc:
            if exc.code == ERR_TV_SSRF_BLOCKED:
                raise
            logger.warning("Bilibili WBI nav failed: %s", exc.message)
            return None
        except Exception as exc:
            logger.warning("Bilibili WBI nav error: %s", exc)
            return None

        data = payload.get("data") if isinstance(payload, dict) else None
        wbi_img = data.get("wbi_img") if isinstance(data, dict) else None
        if not isinstance(wbi_img, dict):
            logger.warning("Bilibili WBI nav missing wbi_img field")
            return None

        img_key = _extract_wbi_key_stem(str(wbi_img.get("img_url") or ""))
        sub_key = _extract_wbi_key_stem(str(wbi_img.get("sub_url") or ""))
        if not img_key or not sub_key:
            logger.warning("Bilibili WBI nav returned empty img_key/sub_key")
            return None

        self._risk_gate.record_success("bili_nav")
        self._wbi_cache = _WbiKeyCache(img_key=img_key, sub_key=sub_key, fetched_at=now)
        return img_key, sub_key

    async def _fetch_bilibili_subtitles(
        self,
        *,
        aid: int | str,
        cid: int | str,
        bvid: str,
        title: str,
        duration_sec: float,
    ) -> list[TimelineCue]:
        wbi_keys = await self._ensure_wbi_keys()
        if wbi_keys is None:
            return []
        img_key, sub_key = wbi_keys
        signed = sign_wbi_params({"aid": aid, "bvid": bvid, "cid": cid}, img_key, sub_key)
        player_url = f"https://api.bilibili.com/x/player/wbi/v2?{urlencode(signed)}"
        payload, _err = await self._fetch_bili_json(
            player_url,
            group="bili_subtitle",
            invalidate_wbi_on_risk=True,
        )
        if not payload:
            return []

        data = payload.get("data")
        sub_block = data.get("subtitle") if isinstance(data, dict) else None
        subtitles = sub_block.get("subtitles") if isinstance(sub_block, dict) else None
        if not isinstance(subtitles, list) or not subtitles:
            return []

        track = _pick_bilibili_subtitle_track(subtitles)
        if track is None:
            return []

        sub_url = _normalize_https_url(str(track.get("subtitle_url") or ""))
        if not sub_url:
            return []

        try:
            sub_bytes, _ct, _final = await safe_fetch_bytes(
                sub_url,
                headers={"User-Agent": BILIBILI_DESKTOP_UA, "Referer": "https://www.bilibili.com/"},
                max_bytes=2_000_000,
                timeout_s=10.0,
                allowed_host_suffixes=BILIBILI_API_HOST_SUFFIXES,
                trust_env=False,
                transport=self._transport,
            )
            sub_json = json.loads(sub_bytes.decode("utf-8"))
        except Exception as exc:
            logger.warning("Failed to fetch/parse Bilibili subtitle track (%s): %s", sub_url, exc)
            return []

        body = sub_json.get("body") if isinstance(sub_json, dict) else None
        if not isinstance(body, list) or not body:
            return []

        cues: list[TimelineCue] = []
        for entry in body[:1200]:
            if not isinstance(entry, dict):
                continue
            content = re.sub(r"\s+", " ", str(entry.get("content") or "")).strip()
            if not content:
                continue
            try:
                at_sec = float(entry.get("from", 0.0))
            except (TypeError, ValueError):
                continue
            if at_sec < 0.0:
                cues.append(TimelineCue.model_construct(at_sec=at_sec, text=content, kind="subtitle"))
            else:
                cues.append(TimelineCue(at_sec=round(at_sec, 3), text=content, kind="subtitle"))

        valid, reason = validate_bilibili_ai_subtitle(
            cues,
            subtitle_url=sub_url,
            aid=aid,
            cid=cid,
            title=title,
            duration_sec=duration_sec,
        )
        if not valid:
            logger.warning("Discarded invalid Bilibili subtitle for %s: %s", bvid or aid, reason)
            return []

        return cues[:400]

    async def _fetch_bilibili_danmaku(self, cid: int | str) -> tuple[list[DanmakuPeak], str]:
        ok, wait_s = self._risk_gate.check_available("bili_danmaku")
        if not ok:
            logger.warning("Bilibili danmaku skipped due to cooldown (%.1fs)", wait_s)
            return [], ""

        dm_url = f"https://api.bilibili.com/x/v1/dm/list.so?oid={quote(str(cid), safe='')}"
        try:
            raw_bytes, _ct, _final = await safe_fetch_bytes(
                dm_url,
                headers=self._bilibili_api_headers(include_spi_cookie=True),
                max_bytes=3_000_000,
                timeout_s=10.0,
                allowed_host_suffixes=BILIBILI_API_HOST_SUFFIXES,
                trust_env=False,
                transport=self._transport,
            )
            self._risk_gate.record_success("bili_danmaku")
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.warning("Bilibili danmaku HTTP %d for cid=%s", status, cid)
            if status in (403, 412, 429):
                self._risk_gate.record_failure("bili_danmaku", status_code=status)
            return [], ""
        except AppError as exc:
            if exc.code == ERR_TV_SSRF_BLOCKED:
                raise
            logger.warning("Bilibili danmaku fetch error for cid=%s: %s", cid, exc.message)
            return [], ""
        except Exception as exc:
            logger.warning("Bilibili danmaku network error for cid=%s: %s", cid, exc)
            return [], ""

        entries = parse_bilibili_danmaku_xml(raw_bytes)
        return filter_danmaku(entries)

    async def _fetch_bilibili_playurl(
        self,
        *,
        bvid: str,
        aid: int | str,
        cid: int | str,
    ) -> tuple[str | None, list[str], str | None]:
        wbi_keys = await self._ensure_wbi_keys()
        if wbi_keys is None:
            return None, [], "B 站 WBI 签名暂不可用，已降级为官方内嵌播放"
        img_key, sub_key = wbi_keys

        last_err: str | None = None
        fallback_pcdn: tuple[str, list[str]] | None = None
        for qn in (32, 16, 64):
            params: dict[str, Any] = {
                "cid": cid,
                "qn": qn,
                "fnval": 1,
                "fnver": 0,
                "fourk": 0,
                "platform": "html5",
            }
            if bvid:
                params["bvid"] = bvid
            elif aid:
                params["avid"] = aid
            if qn >= 64:
                params["high_quality"] = 1

            signed = sign_wbi_params(params, img_key, sub_key)
            play_api = f"https://api.bilibili.com/x/player/wbi/playurl?{urlencode(signed)}"
            payload, err = await self._fetch_bili_json(
                play_api,
                group="bili_playurl",
                invalidate_wbi_on_risk=True,
            )
            if not payload:
                last_err = err
                # Stop trying further qualities if risk gate tripped or WBI invalidated
                ok, _wait = self._risk_gate.check_available("bili_playurl")
                if not ok or self._wbi_cache is None:
                    break
                continue

            data = payload.get("data")
            durl = data.get("durl") if isinstance(data, dict) else None
            if not isinstance(durl, list) or not durl:
                last_err = "B 站未返回可代理 MP4 单流"
                continue

            first_seg = durl[0] if isinstance(durl[0], dict) else {}
            raw_candidates: list[Any] = [first_seg.get("url")]
            backups_field = first_seg.get("backup_url")
            if backups_field is None:
                backups_field = first_seg.get("backupUrl")
            if isinstance(backups_field, list):
                raw_candidates.extend(backups_field)

            deduped: list[str] = []
            seen: set[str] = set()
            for raw_cand in raw_candidates:
                norm_cand = _normalize_bilibili_stream_candidate(raw_cand)
                if norm_cand and norm_cand not in seen:
                    seen.add(norm_cand)
                    deduped.append(norm_cand)

            if not deduped:
                last_err = "B 站未返回有效的 MP4 播放地址"
                continue

            original_first = deduped[0]
            ordered = sorted(deduped, key=_rank_bilibili_playurl_candidate)
            if ordered[0] != original_first:
                logger.info(
                    "Reordered Bilibili playurl candidates for qn=%d: promoted %s ahead of %s",
                    qn,
                    urlsplit(ordered[0]).hostname,
                    urlsplit(original_first).hostname,
                )

            verified: list[str] = []
            max_candidates_to_keep = 1 + _MAX_BILIBILI_BACKUP_URLS
            for candidate in ordered[:8]:
                try:
                    await resolve_and_validate_url(candidate, allowed_host_suffixes=None)
                    verified.append(candidate)
                    if len(verified) >= max_candidates_to_keep:
                        break
                except AppError as exc:
                    logger.warning("Rejected Bilibili playurl candidate (%s): %s", candidate[:80], exc.message)
                    continue

            if verified:
                primary = verified[0]
                backups = verified[1:max_candidates_to_keep]
                primary_host = urlsplit(primary).hostname or ""
                if _host_matches_suffixes(primary_host, BILIBILI_MEDIA_HOST_SUFFIXES):
                    return primary, backups, None
                logger.info(
                    "Bilibili playurl qn=%d only returned public PCDN host %s (backups=%d); keeping as fallback",
                    qn,
                    primary_host,
                    len(backups),
                )
                if fallback_pcdn is None:
                    fallback_pcdn = (primary, backups)
                last_err = "B 站当前清晰度仅返回动态 PCDN 节点"
                continue

            last_err = "B 站返回的视频流域名未通过安全校验"

        if fallback_pcdn is not None:
            logger.info(
                "Using verified public PCDN fallback stream host=%s (backups=%d)",
                urlsplit(fallback_pcdn[0]).hostname,
                len(fallback_pcdn[1]),
            )
            return fallback_pcdn[0], fallback_pcdn[1], None

        reason = f"{last_err}，已降级为官方内嵌播放" if last_err else "B 站暂未返回可代理单流，已降级为官方内嵌播放"
        return None, [], reason

    async def _resolve_bilibili(self, url: str) -> ParsedMediaResult:
        final_url = url
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")

        # Expand b23.tv / bili2233.cn shortlinks with per-hop SSRF validation
        if host in ("b23.tv", "bili2233.cn") or host.endswith((".b23.tv", ".bili2233.cn")):
            final_url = await resolve_safe_redirect_url(
                url,
                headers={"User-Agent": BILIBILI_DESKTOP_UA},
                allowed_host_suffixes=BILIBILI_API_HOST_SUFFIXES,
                trust_env=False,
                transport=self._transport,
            )

        bvid, aid, page = _extract_bilibili_ids(final_url)
        if not bvid and not aid:
            logger.warning("Failed to extract BV/AV id from Bilibili URL %r", final_url)
            raise AppError(
                ERR_TV_PARSE_FAILED,
                "未能从 B 站链接中识别视频 BV/AV 编号",
                status_code=400,
            )

        await self._ensure_spi_cookies()

        view_query = urlencode({"bvid": bvid} if bvid else {"aid": aid})
        view_url = f"https://api.bilibili.com/x/web-interface/view?{view_query}"
        view_payload, view_err = await self._fetch_bili_json(view_url, group="bili_view")

        if not view_payload or not isinstance(view_payload.get("data"), dict):
            # If we have a valid bvid/aid, degrade gracefully to official iframe instead of crashing
            canonical_id = bvid or f"av{aid}"
            iframe_url = build_bilibili_iframe_url(bvid=bvid or "", aid=aid or "", page=page)
            reason = f"{view_err}，已降级为官方内嵌播放" if view_err else "B 站元信息获取失败，已降级为官方内嵌播放"
            logger.warning("Bilibili view failed for %s; degrading to iframe (%s)", canonical_id, reason)
            return ParsedMediaResult(
                source_kind="bilibili",
                external_id=canonical_id,
                source_url=final_url,
                title=f"B 站视频 {canonical_id}",
                playback_mode="bilibili_iframe",
                iframe_url=iframe_url,
                degradation_reason=reason,
            )

        data = view_payload["data"]
        resolved_bvid = str(data.get("bvid") or bvid or "").strip()
        resolved_aid = data.get("aid") or aid or ""
        pages = data.get("pages") if isinstance(data.get("pages"), list) else []
        selected_page = pages[page - 1] if 1 <= page <= len(pages) and isinstance(pages[page - 1], dict) else None
        cid = (selected_page.get("cid") if selected_page else None) or data.get("cid") or ""

        title = str(data.get("title") or "").strip() or f"B 站视频 {resolved_bvid or resolved_aid}"
        owner = data.get("owner") if isinstance(data.get("owner"), dict) else {}
        author = str(owner.get("name") or "").strip()
        description = str(data.get("desc") or "").strip()
        raw_dur = (selected_page.get("duration") if selected_page else None) or data.get("duration") or 0
        try:
            duration_sec = max(0.0, float(raw_dur))
        except (TypeError, ValueError):
            duration_sec = 0.0
        raw_cover_url = _normalize_https_url(str(data.get("pic") or ""))
        iframe_url = build_bilibili_iframe_url(bvid=resolved_bvid, aid=resolved_aid, page=page)

        subtitle_cues: list[TimelineCue] = []
        danmaku_peaks: list[DanmakuPeak] = []
        danmaku_summary = ""
        upstream_stream_url: str | None = None
        upstream_backup_urls: list[str] = []
        upstream_stream_headers: dict[str, str] = {}
        playback_mode: PlaybackMode = "bilibili_iframe"
        degradation_reason: str | None = None

        if cid:
            subtitle_cues = await self._fetch_bilibili_subtitles(
                aid=resolved_aid,
                cid=cid,
                bvid=resolved_bvid,
                title=title,
                duration_sec=duration_sec,
            )
            danmaku_peaks, danmaku_summary = await self._fetch_bilibili_danmaku(cid)
            stream_url, backup_urls, play_err = await self._fetch_bilibili_playurl(
                bvid=resolved_bvid,
                aid=resolved_aid,
                cid=cid,
            )
            if stream_url:
                playback_mode = "proxy_video"
                upstream_stream_url = stream_url
                upstream_backup_urls = backup_urls
                # Strictly NO Cookie / SESSDATA forwarded to media CDN
                upstream_stream_headers = {
                    "Referer": "https://www.bilibili.com/",
                    "User-Agent": BILIBILI_DESKTOP_UA,
                }
            else:
                playback_mode = "bilibili_iframe"
                degradation_reason = play_err or "B 站暂未返回可代理单流，已降级为官方内嵌播放"
        else:
            playback_mode = "bilibili_iframe"
            degradation_reason = "未获取到分 P cid，已降级为官方内嵌播放"

        canonical_id = resolved_bvid or f"av{resolved_aid}"
        return ParsedMediaResult(
            source_kind="bilibili",
            external_id=canonical_id,
            source_url=final_url,
            title=title,
            author=author,
            description=description,
            duration_sec=duration_sec,
            raw_cover_url=raw_cover_url,
            playback_mode=playback_mode,
            upstream_stream_url=upstream_stream_url,
            upstream_backup_urls=upstream_backup_urls,
            upstream_stream_headers=upstream_stream_headers,
            iframe_url=iframe_url,
            subtitle_cues=subtitle_cues,
            danmaku_peaks=danmaku_peaks,
            danmaku_summary=danmaku_summary,
            degradation_reason=degradation_reason,
        )

    # ------------------------------------------------------------------
    # Douyin cookie-less light parser (zero CAPTCHA bypass, honest degradation)
    # ------------------------------------------------------------------

    async def _resolve_douyin(self, url: str) -> ParsedMediaResult:
        ok, wait_s = self._risk_gate.check_available("douyin_resolve")
        if not ok:
            logger.warning("Douyin resolver skipped due to active risk cooldown (%.1fs)", wait_s)
            return ParsedMediaResult(
                source_kind="douyin",
                external_id="",
                source_url=url,
                title="抖音视频",
                playback_mode="metadata_only",
                degradation_reason=f"抖音接口触发冷却保护（约 {int(wait_s) + 1} 秒后恢复），已诚实降级为仅元信息",
            )

        mobile_headers = {
            "User-Agent": MOBILE_SAFARI_UA,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9",
            "Referer": "https://www.iesdouyin.com/",
        }

        final_url = url
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        if host == "v.douyin.com":
            try:
                final_url = await resolve_safe_redirect_url(
                    url,
                    headers=mobile_headers,
                    allowed_host_suffixes=DOUYIN_API_HOST_SUFFIXES,
                    trust_env=False,
                    transport=self._transport,
                )
            except AppError as exc:
                if exc.code == ERR_TV_SSRF_BLOCKED:
                    raise
                logger.warning("Douyin shortlink resolve failed: %s", exc.message)
                return ParsedMediaResult(
                    source_kind="douyin",
                    external_id="",
                    source_url=url,
                    title="抖音视频",
                    playback_mode="metadata_only",
                    degradation_reason="抖音短链展开失败，已降级为仅元信息",
                )
            except Exception as exc:
                logger.warning("Douyin shortlink network error: %s", exc)
                return ParsedMediaResult(
                    source_kind="douyin",
                    external_id="",
                    source_url=url,
                    title="抖音视频",
                    playback_mode="metadata_only",
                    degradation_reason="抖音短链请求异常，已降级为仅元信息",
                )

        aweme_id = _extract_douyin_aweme_id(final_url)
        if not aweme_id:
            logger.warning("Could not extract Douyin aweme_id from %r", final_url)
            return ParsedMediaResult(
                source_kind="douyin",
                external_id="",
                source_url=final_url,
                title="抖音视频",
                playback_mode="metadata_only",
                degradation_reason="未能从抖音链接解析作品编号（可能遇到访问限制或链接已失效），已降级为仅元信息",
            )

        item_dict: dict[str, Any] | None = None
        risk_blocked_reason: str | None = None

        # Fast path 1: iesdouyin slidesinfo JSON API (no cookie)
        slides_url = (
            f"https://www.iesdouyin.com/web/api/v2/aweme/slidesinfo/"
            f"?aweme_ids=%5B{aweme_id}%5D&request_source=200"
        )
        try:
            api_bytes, _ct, _furl = await safe_fetch_bytes(
                slides_url,
                headers=mobile_headers,
                max_bytes=1_500_000,
                timeout_s=10.0,
                allowed_host_suffixes=DOUYIN_API_HOST_SUFFIXES,
                trust_env=False,
                transport=self._transport,
            )
            api_json = json.loads(api_bytes.decode("utf-8"))
            if isinstance(api_json, dict):
                details = api_json.get("aweme_details") or api_json.get("item_list")
                if isinstance(details, list) and details and isinstance(details[0], dict):
                    item_dict = details[0]
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.warning("Douyin slidesinfo HTTP %d for aweme_id=%s", status, aweme_id)
            if status in (403, 412, 429):
                self._risk_gate.record_failure("douyin_resolve", status_code=status)
                risk_blocked_reason = f"抖音接口触发风控拦截 (HTTP {status})，已诚实降级为仅元信息"
        except AppError as exc:
            if exc.code == ERR_TV_SSRF_BLOCKED:
                raise
            logger.warning("Douyin slidesinfo AppError: %s", exc.message)
        except Exception as exc:
            logger.debug("Douyin slidesinfo fallback to share page (%s): %s", aweme_id, exc)

        # Fast path 2: Mobile share page _ROUTER_DATA (only if not already risk-blocked)
        if item_dict is None and risk_blocked_reason is None:
            share_url = f"https://www.iesdouyin.com/share/video/{aweme_id}/"
            try:
                html_bytes, _ct, _furl = await safe_fetch_bytes(
                    share_url,
                    headers=mobile_headers,
                    max_bytes=2_000_000,
                    timeout_s=10.0,
                    allowed_host_suffixes=DOUYIN_API_HOST_SUFFIXES,
                    trust_env=False,
                    transport=self._transport,
                )
                html_text = html_bytes.decode("utf-8", errors="replace")
                if _DOUYIN_ANTI_BOT_RE.search(html_text):
                    logger.warning("Douyin anti-bot/CAPTCHA page detected for aweme_id=%s; refusing bypass", aweme_id)
                    self._risk_gate.record_failure("douyin_resolve", status_code=403)
                    risk_blocked_reason = "抖音触发反爬验证码/安全风控，已诚实降级为仅元信息"
                else:
                    router_data = extract_router_data_json(html_text)
                    item_dict = self._extract_douyin_item_from_router(router_data)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                logger.warning("Douyin share page HTTP %d for aweme_id=%s", status, aweme_id)
                if status in (403, 412, 429):
                    self._risk_gate.record_failure("douyin_resolve", status_code=status)
                    risk_blocked_reason = f"抖音页面触发风控拦截 (HTTP {status})，已诚实降级为仅元信息"
            except AppError as exc:
                if exc.code == ERR_TV_SSRF_BLOCKED:
                    raise
                logger.warning("Douyin share page AppError: %s", exc.message)
            except Exception as exc:
                logger.warning("Douyin share page parse error for aweme_id=%s: %s", aweme_id, exc)

        if item_dict is None:
            reason = risk_blocked_reason or "抖音无 Cookie 轻解析未返回有效视频数据（可能受风控或作品私密），已诚实降级为仅元信息"
            logger.info("Douyin degraded to metadata_only for aweme_id=%s: %s", aweme_id, reason)
            return ParsedMediaResult(
                source_kind="douyin",
                external_id=aweme_id,
                source_url=final_url,
                title=f"抖音视频 {aweme_id}",
                playback_mode="metadata_only",
                degradation_reason=reason,
            )

        desc = str(item_dict.get("desc") or "").strip()
        title = desc or f"抖音视频 {aweme_id}"
        author_obj = item_dict.get("author") if isinstance(item_dict.get("author"), dict) else {}
        author = str(author_obj.get("nickname") or "").strip()

        video_obj = item_dict.get("video") if isinstance(item_dict.get("video"), dict) else {}
        raw_dur = video_obj.get("duration") or item_dict.get("duration") or 0
        try:
            dur_val = float(raw_dur)
            duration_sec = round(dur_val / 1000.0, 3) if dur_val >= 1000.0 else max(0.0, dur_val)
        except (TypeError, ValueError):
            duration_sec = 0.0

        raw_cover_url = self._first_url_from_dict(video_obj.get("cover")) or self._first_url_from_dict(
            video_obj.get("origin_cover")
        )
        raw_cover_url = _normalize_https_url(raw_cover_url)

        play_url = self._first_url_from_dict(video_obj.get("play_addr"))
        if play_url:
            # Prefer watermark-free endpoint variant when present
            play_url = play_url.replace("/playwm/", "/play/")

        playback_mode: PlaybackMode = "metadata_only"
        upstream_stream_url: str | None = None
        upstream_stream_headers: dict[str, str] = {}
        degradation_reason: str | None = None

        if play_url:
            try:
                await resolve_and_validate_url(
                    play_url,
                    allowed_host_suffixes=DOUYIN_MEDIA_HOST_SUFFIXES,
                )
                playback_mode = "proxy_video"
                upstream_stream_url = play_url
                upstream_stream_headers = {
                    "User-Agent": MOBILE_SAFARI_UA,
                    "Referer": "https://www.iesdouyin.com/",
                }
                self._risk_gate.record_success("douyin_resolve")
            except AppError as exc:
                logger.warning("Douyin play_url rejected by safety check: %s", exc.message)
                degradation_reason = "抖音视频流地址未通过安全校验，已降级为仅元信息"
        else:
            degradation_reason = "抖音作品未提供可播放视频流（可能为图文或受限作品），已降级为仅元信息"

        return ParsedMediaResult(
            source_kind="douyin",
            external_id=aweme_id,
            source_url=final_url,
            title=title,
            author=author,
            description=desc,
            duration_sec=duration_sec,
            raw_cover_url=raw_cover_url,
            playback_mode=playback_mode,
            upstream_stream_url=upstream_stream_url,
            upstream_stream_headers=upstream_stream_headers,
            degradation_reason=degradation_reason,
        )

    @staticmethod
    def _extract_douyin_item_from_router(router_data: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(router_data, dict):
            return None
        loader_data = router_data.get("loaderData")
        if not isinstance(loader_data, dict):
            return None
        for value in loader_data.values():
            if not isinstance(value, dict):
                continue
            video_info = value.get("videoInfoRes")
            if isinstance(video_info, dict):
                item_list = video_info.get("item_list")
                if isinstance(item_list, list) and item_list and isinstance(item_list[0], dict):
                    return item_list[0]
        return None

    @staticmethod
    def _first_url_from_dict(obj: Any) -> str | None:
        if not isinstance(obj, dict):
            return None
        url_list = obj.get("url_list")
        if isinstance(url_list, list):
            for candidate in url_list:
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()
        return None


__all__ = [
    "BILIBILI_API_HOST_SUFFIXES",
    "BILIBILI_DESKTOP_UA",
    "DOUYIN_API_HOST_SUFFIXES",
    "MOBILE_SAFARI_UA",
    "ParsedMediaResult",
    "TvSourceResolver",
    "WBI_MIXIN_KEY_ENC_TAB",
    "build_bilibili_iframe_url",
    "detect_source_kind",
    "extract_router_data_json",
    "get_wbi_mixin_key",
    "normalize_or_extract_source_url",
    "sign_wbi_params",
]
