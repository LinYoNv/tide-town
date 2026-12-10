"""sta1n-compatible NovelAI relay provider (``/api/web/jobs`` + polling + ``GET /generate`` fallback)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from app.image_gen.base import (
    PRE_REQUEST_CONNECT_ERRORS,
    ImageGenError,
    ImageGenProvider,
    build_image_httpx_client,
    redact_url_secrets,
    safe_error_snippet,
    validate_and_wrap_image,
)
from app.image_gen.types import (
    DEFAULT_STA1N_BASE_URL,
    STA1N_SIZE_TIERS,
    GeneratedImageBytes,
    ImageGenRequest,
    ImageGenResult,
    QuotaResult,
    compose_nai_prompt,
    normalize_prompt,
    resolve_default_sta1n_base_url,
)
from app.tts.fish_audio import normalize_proxy_url

logger = logging.getLogger(__name__)

DEFAULT_STA1N_MODEL = "nai-diffusion-4-5-full"
DEFAULT_STA1N_SIZE_TIER = "竖图"
DEFAULT_SUBMIT_TIMEOUT = 30.0
DEFAULT_POLL_TIMEOUT = 15.0
DEFAULT_DOWNLOAD_TIMEOUT = 60.0
DEFAULT_REQUEST_TIMEOUT = 180.0
DEFAULT_POLL_INTERVAL = 2.0
DEFAULT_MAX_POLL_NETWORK_ERRORS = 3

_SAFE_FAILOVER_SUBMIT_CODES: frozenset[int] = frozenset({401, 403, 429, 502, 503})
_TRANSIENT_POLL_HTTP_CODES: frozenset[int] = frozenset({500, 502, 503, 504})


class Sta1nProvider(ImageGenProvider):
    """sta1n direct provider implementing v3.0.2 ``/api/web/jobs`` + polling + ``GET /generate`` fallback."""

    backend_name = "sta1n"

    def __init__(
        self,
        base_url: str = DEFAULT_STA1N_BASE_URL,
        token: str = "",
        *,
        model: str = DEFAULT_STA1N_MODEL,
        size_tier: str = DEFAULT_STA1N_SIZE_TIER,
        timeout_seconds: float | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        submit_timeout: float = DEFAULT_SUBMIT_TIMEOUT,
        poll_timeout: float = DEFAULT_POLL_TIMEOUT,
        download_timeout: float = DEFAULT_DOWNLOAD_TIMEOUT,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        max_poll_network_errors: int = DEFAULT_MAX_POLL_NETWORK_ERRORS,
        proxy_url: str = "",
        bypass_system_proxy: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        cleaned_url = (base_url or resolve_default_sta1n_base_url()).strip().rstrip("/")
        if not cleaned_url:
            raise ImageGenError(
                "ERR_IMAGE_NOT_CONFIGURED",
                "请先在生图设置中填写中转接口地址 (Base URL)",
                status_code=400,
            )
        if not (cleaned_url.startswith("http://") or cleaned_url.startswith("https://")):
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                "sta1n Base URL 必须以 http:// 或 https:// 开头",
                status_code=400,
            )

        cleaned_token = (token or "").strip()
        if not cleaned_token:
            raise ImageGenError(
                "ERR_IMAGE_NOT_CONFIGURED",
                "未配置 sta1n Token（toUserId），请先在生图设置中保存",
                status_code=400,
            )

        try:
            cleaned_proxy = normalize_proxy_url(proxy_url)
        except ValueError as exc:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                str(exc),
                status_code=400,
            ) from exc

        cleaned_size_tier = (size_tier or DEFAULT_STA1N_SIZE_TIER).strip()
        if cleaned_size_tier not in STA1N_SIZE_TIERS:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 sta1n 尺寸档位：{cleaned_size_tier}",
                status_code=400,
                detail={"supported_size_tiers": list(STA1N_SIZE_TIERS)},
            )

        self.base_url = cleaned_url
        self._token = cleaned_token
        self.model = (model or DEFAULT_STA1N_MODEL).strip() or DEFAULT_STA1N_MODEL
        self.size_tier = cleaned_size_tier
        effective_timeout = timeout_seconds if timeout_seconds is not None else request_timeout
        self.request_timeout = max(5.0, float(effective_timeout))
        self.timeout_seconds = self.request_timeout
        self.submit_timeout = max(5.0, float(submit_timeout))
        self.poll_timeout = max(3.0, float(poll_timeout))
        self.download_timeout = max(5.0, float(download_timeout))
        self.poll_interval = max(0.0, float(poll_interval))
        self.max_poll_network_errors = max(1, int(max_poll_network_errors))
        self.proxy_url = cleaned_proxy
        self.bypass_system_proxy = bool(bypass_system_proxy)
        self._transport = transport
        self._sleep_fn = sleep_fn

    def _build_client(self, timeout_seconds: float, *, connect_timeout: float = 15.0) -> httpx.AsyncClient:
        return build_image_httpx_client(
            timeout_seconds=timeout_seconds,
            connect_timeout=connect_timeout,
            proxy_url=self.proxy_url,
            bypass_system_proxy=self.bypass_system_proxy,
            base_url=self.base_url,
            transport=self._transport,
        )

    def _prepare_params(self, req: ImageGenRequest) -> dict[str, Any]:
        tag = normalize_prompt(req.prompt)
        if not tag:
            raise ImageGenError(
                "ERR_IMAGE_EMPTY_PROMPT",
                "生图提示词不能为空",
                status_code=400,
            )

        artist = normalize_prompt(req.artist_tags)
        model = (req.model or self.model or DEFAULT_STA1N_MODEL).strip()
        size_tier = (req.size_tier or self.size_tier or DEFAULT_STA1N_SIZE_TIER).strip()
        if size_tier not in STA1N_SIZE_TIERS:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 sta1n 尺寸档位：{size_tier}（必须为中文分档名，例如 竖图）",
                status_code=400,
                detail={"supported_size_tiers": list(STA1N_SIZE_TIERS)},
            )

        steps = max(1, min(50, int(req.steps)))
        scale = max(0.0, min(20.0, float(req.scale)))
        cfg = max(0.0, min(1.0, float(req.cfg_rescale)))
        sampler = (req.sampler or "k_dpmpp_2m_sde").strip() or "k_dpmpp_2m_sde"
        negative = normalize_prompt(req.negative_prompt)
        noise_schedule = (req.noise_schedule or "karras").strip() or "karras"

        if "nai-diffusion-5" in model.lower() and noise_schedule != "karras":
            logger.info(
                "Forcing sta1n noise_schedule '%s' -> 'karras' for V5 model=%s",
                noise_schedule,
                model,
            )
            noise_schedule = "karras"

        return {
            "tag": tag,
            "artist": artist,
            "model": model,
            "size": size_tier,
            "steps": steps,
            "scale": scale,
            "cfg": cfg,
            "sampler": sampler,
            "negative": negative,
            "noise_schedule": noise_schedule,
        }

    def _resolve_download_url(self, image_url: str) -> str:
        cleaned = (image_url or "").strip()
        if cleaned.startswith(("http://", "https://")):
            return cleaned
        return f"{self.base_url}/{cleaned.lstrip('/')}"

    async def _download_web_job_image(self, image_url: str, *, job_id: str) -> GeneratedImageBytes:
        target_url = self._resolve_download_url(image_url)
        safe_url = redact_url_secrets(target_url)

        headers: dict[str, str] = {}
        if urlsplit(target_url).netloc == urlsplit(self.base_url).netloc:
            headers["x-user-token"] = self._token

        async with self._build_client(self.download_timeout) as client:
            try:
                response = await client.get(target_url, headers=headers)
            except httpx.HTTPError as exc:
                logger.error(
                    "sta1n image download failed (job_id=%s, url=%s, err=%s)",
                    job_id,
                    safe_url,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_STA1N_DOWNLOAD_FAILED",
                    f"sta1n 下载生成图片失败（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=False,
                    detail={"job_id": job_id, "error_type": type(exc).__name__},
                ) from exc

        if response.headers.get("x-error", "").strip() == "1":
            logger.warning(
                "sta1n returned x-error=1 placeholder image (job_id=%s, url=%s, status=%d)",
                job_id,
                safe_url,
                response.status_code,
            )
            raise ImageGenError(
                "ERR_STA1N_ERROR_PLACEHOLDER",
                "sta1n 返回了错误占位图（x-error=1），生成失败",
                status_code=502,
                safe_to_failover=False,
                detail={"job_id": job_id, "x_error": "1"},
            )

        if response.status_code != 200:
            snippet = safe_error_snippet(response.content)
            logger.warning(
                "sta1n image download returned HTTP %d (job_id=%s, url=%s)",
                response.status_code,
                job_id,
                safe_url,
            )
            raise ImageGenError(
                "ERR_STA1N_DOWNLOAD_FAILED",
                f"sta1n 图片下载失败（HTTP {response.status_code}）",
                status_code=502,
                safe_to_failover=False,
                detail={"job_id": job_id, "upstream_status": response.status_code, "upstream_snippet": snippet},
            )

        return validate_and_wrap_image(response.content, source="sta1n")

    async def _poll_web_job(
        self,
        job_id: str,
        *,
        started_monotonic: float,
    ) -> tuple[GeneratedImageBytes, dict[str, Any]]:
        poll_url = f"{self.base_url}/api/jobs/{quote(job_id, safe='')}"
        deadline = started_monotonic + self.request_timeout
        consecutive_errors = 0
        polls = 0

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.error(
                    "sta1n web job timed out after %.1fs (job_id=%s, polls=%d)",
                    self.request_timeout,
                    job_id,
                    polls,
                )
                raise ImageGenError(
                    "ERR_STA1N_POLL_TIMEOUT",
                    f"sta1n 轮询超时（已等待超过 {int(self.request_timeout)} 秒）",
                    status_code=504,
                    safe_to_failover=False,
                    detail={"job_id": job_id, "polls": polls},
                )

            polls += 1
            step_timeout = min(self.poll_timeout, max(1.0, remaining))
            try:
                async with self._build_client(step_timeout, connect_timeout=min(10.0, step_timeout)) as client:
                    response = await client.get(
                        poll_url,
                        headers={"x-user-token": self._token},
                    )
            except httpx.HTTPError as exc:
                consecutive_errors += 1
                logger.warning(
                    "sta1n poll network error (%d/%d, job_id=%s, err=%s)",
                    consecutive_errors,
                    self.max_poll_network_errors,
                    job_id,
                    type(exc).__name__,
                )
                if consecutive_errors >= self.max_poll_network_errors:
                    raise ImageGenError(
                        "ERR_STA1N_POLL_NETWORK_ERROR",
                        f"sta1n 轮询连续 {consecutive_errors} 次网络异常（{type(exc).__name__}）",
                        status_code=502,
                        safe_to_failover=False,
                        detail={
                            "job_id": job_id,
                            "consecutive_errors": consecutive_errors,
                            "error_type": type(exc).__name__,
                        },
                    ) from exc
                wait_s = min(self.poll_interval, max(0.0, deadline - time.monotonic()))
                if wait_s > 0:
                    await self._sleep_fn(wait_s)
                continue

            if response.status_code in _TRANSIENT_POLL_HTTP_CODES:
                consecutive_errors += 1
                logger.warning(
                    "sta1n poll transient HTTP %d (%d/%d, job_id=%s)",
                    response.status_code,
                    consecutive_errors,
                    self.max_poll_network_errors,
                    job_id,
                )
                if consecutive_errors >= self.max_poll_network_errors:
                    raise ImageGenError(
                        "ERR_STA1N_POLL_HTTP_ERROR",
                        f"sta1n 轮询连续 {consecutive_errors} 次异常（HTTP {response.status_code}）",
                        status_code=502,
                        safe_to_failover=False,
                        detail={
                            "job_id": job_id,
                            "upstream_status": response.status_code,
                            "upstream_snippet": safe_error_snippet(response.content),
                        },
                    )
                wait_s = min(self.poll_interval, max(0.0, deadline - time.monotonic()))
                if wait_s > 0:
                    await self._sleep_fn(wait_s)
                continue

            if response.status_code != 200:
                snippet = safe_error_snippet(response.content)
                logger.warning(
                    "sta1n poll returned non-retryable HTTP %d (job_id=%s)",
                    response.status_code,
                    job_id,
                )
                raise ImageGenError(
                    "ERR_STA1N_POLL_HTTP_ERROR",
                    f"sta1n 任务查询失败（HTTP {response.status_code}）",
                    status_code=502 if response.status_code >= 500 else 400,
                    safe_to_failover=False,
                    detail={
                        "job_id": job_id,
                        "upstream_status": response.status_code,
                        "upstream_snippet": snippet,
                    },
                )

            consecutive_errors = 0
            try:
                job_data = response.json()
            except ValueError as exc:
                raise ImageGenError(
                    "ERR_STA1N_INVALID_RESPONSE",
                    "sta1n 任务状态响应不是有效的 JSON",
                    status_code=502,
                    safe_to_failover=False,
                    detail={"job_id": job_id, "upstream_snippet": safe_error_snippet(response.content)},
                ) from exc

            if not isinstance(job_data, dict):
                raise ImageGenError(
                    "ERR_STA1N_INVALID_RESPONSE",
                    "sta1n 任务状态响应结构异常",
                    status_code=502,
                    safe_to_failover=False,
                    detail={"job_id": job_id},
                )

            status = str(job_data.get("status") or "").strip().lower()
            if status == "done":
                image_url = str(job_data.get("imageUrl") or job_data.get("image_url") or "").strip()
                if not image_url:
                    raise ImageGenError(
                        "ERR_STA1N_MISSING_IMAGE_URL",
                        "sta1n 任务已完成但响应缺少 imageUrl",
                        status_code=502,
                        safe_to_failover=False,
                        detail={"job_id": job_id},
                    )
                image = await self._download_web_job_image(image_url, job_id=job_id)
                return image, {"job_id": job_id, "polls": polls, "image_url": redact_url_secrets(image_url)}

            if status == "failed":
                err_msg = str(
                    job_data.get("error") or job_data.get("message") or "上游生成失败"
                ).strip()
                logger.warning("sta1n web job failed (job_id=%s, error=%s)", job_id, safe_error_snippet(err_msg))
                raise ImageGenError(
                    "ERR_STA1N_JOB_FAILED",
                    f"sta1n 生图失败（点数已退回）：{safe_error_snippet(err_msg)}",
                    status_code=502,
                    safe_to_failover=True,
                    detail={"job_id": job_id, "upstream_error": safe_error_snippet(err_msg)},
                )

            remaining_after = deadline - time.monotonic()
            if remaining_after <= 0:
                continue
            wait_s = min(self.poll_interval, remaining_after)
            if wait_s > 0:
                await self._sleep_fn(wait_s)

    async def _generate_via_legacy_get(
        self,
        params: dict[str, Any],
        *,
        started_monotonic: float,
    ) -> ImageGenResult:
        requested_steps = int(params["steps"])
        legacy_steps = max(1, min(28, requested_steps))
        if legacy_steps != requested_steps:
            logger.info(
                "sta1n legacy GET /generate clamped steps %d -> %d",
                requested_steps,
                legacy_steps,
            )

        query_pairs: list[tuple[str, str]] = [
            ("tag", str(params["tag"])),
            ("token", self._token),
            ("model", str(params["model"])),
            ("artist", str(params["artist"])),
            ("size", str(params["size"])),
            ("steps", str(legacy_steps)),
            ("scale", str(params["scale"])),
            ("cfg", str(params["cfg"])),
            ("sampler", str(params["sampler"])),
            ("negative", str(params["negative"])),
            ("nocache", "1"),
            ("noise_schedule", str(params["noise_schedule"])),
        ]
        encoded_query = "&".join(
            f"{k}={quote(v, safe='')}" for k, v in query_pairs
        )
        url = f"{self.base_url}/generate?{encoded_query}"
        safe_url = redact_url_secrets(url)
        logger.info("sta1n invoking legacy fallback GET %s", safe_url)

        async with self._build_client(self.request_timeout) as client:
            try:
                response = await client.get(url)
            except PRE_REQUEST_CONNECT_ERRORS as exc:
                logger.error(
                    "sta1n legacy GET connection failed (url=%s, err=%s)",
                    safe_url,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_STA1N_CONNECT_FAILED",
                    f"sta1n 连接失败（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=True,
                    detail={"channel": "legacy_get", "error_type": type(exc).__name__},
                ) from exc
            except httpx.ReadTimeout as exc:
                logger.error("sta1n legacy GET read timeout (url=%s)", safe_url)
                raise ImageGenError(
                    "ERR_STA1N_TIMEOUT",
                    "sta1n 旧版直链请求读取超时，为防止重复扣点未重试",
                    status_code=504,
                    safe_to_failover=False,
                    detail={"channel": "legacy_get", "error_type": "ReadTimeout"},
                ) from exc
            except httpx.HTTPError as exc:
                logger.error(
                    "sta1n legacy GET HTTP error (url=%s, err=%s)",
                    safe_url,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_STA1N_NETWORK_ERROR",
                    f"sta1n 旧版直链网络异常（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=False,
                    detail={"channel": "legacy_get", "error_type": type(exc).__name__},
                ) from exc

        if response.headers.get("x-error", "").strip() == "1":
            logger.warning("sta1n legacy GET returned x-error=1 placeholder (url=%s)", safe_url)
            raise ImageGenError(
                "ERR_STA1N_ERROR_PLACEHOLDER",
                "sta1n 旧版直链返回了错误占位图（x-error=1）",
                status_code=502,
                safe_to_failover=False,
                detail={"channel": "legacy_get", "x_error": "1"},
            )

        if response.status_code != 200:
            snippet = safe_error_snippet(response.content)
            safe_failover = response.status_code in _SAFE_FAILOVER_SUBMIT_CODES
            logger.warning(
                "sta1n legacy GET returned HTTP %d (url=%s, safe_to_failover=%s)",
                response.status_code,
                safe_url,
                safe_failover,
            )
            raise ImageGenError(
                "ERR_STA1N_UPSTREAM_ERROR",
                f"sta1n 旧版直链生图失败（HTTP {response.status_code}）",
                status_code=502 if response.status_code >= 500 else 400,
                safe_to_failover=safe_failover,
                detail={
                    "channel": "legacy_get",
                    "upstream_status": response.status_code,
                    "upstream_snippet": snippet,
                },
            )

        image = validate_and_wrap_image(response.content, source="sta1n")
        elapsed_ms = int((time.monotonic() - started_monotonic) * 1000)
        return ImageGenResult(
            backend=self.backend_name,
            model=str(params["model"]),
            final_prompt=compose_nai_prompt(str(params["tag"]), str(params["artist"])),
            negative_prompt=str(params["negative"]),
            seed=None,
            elapsed_ms=elapsed_ms,
            images=[image],
            meta={
                "channel": "legacy_get",
                "size_tier": params["size"],
                "effective_steps": legacy_steps,
                "steps_clamped": legacy_steps != requested_steps,
            },
        )

    async def generate(self, req: ImageGenRequest) -> ImageGenResult:
        """Generate an image via ``POST /api/web/jobs`` + polling, falling back to ``GET /generate`` on 404."""
        started = time.monotonic()
        params = self._prepare_params(req)

        submit_url = f"{self.base_url}/api/web/jobs"
        submit_payload: dict[str, Any] = {
            "token": self._token,
            "tag": params["tag"],
            "artist": params["artist"],
            "model": params["model"],
            "size": params["size"],
            "steps": params["steps"],
            "scale": params["scale"],
            "cfg": params["cfg"],
            "sampler": params["sampler"],
            "negative": params["negative"],
            "noise_schedule": params["noise_schedule"],
            "nocache": 1,
        }

        async with self._build_client(self.submit_timeout) as client:
            try:
                submit_resp = await client.post(
                    submit_url,
                    json=submit_payload,
                    headers={"Content-Type": "application/json"},
                )
            except PRE_REQUEST_CONNECT_ERRORS as exc:
                logger.error(
                    "sta1n job submit connection failed (base_url=%s, err=%s)",
                    redact_url_secrets(self.base_url),
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_STA1N_CONNECT_FAILED",
                    f"sta1n 连接失败（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=True,
                    detail={"stage": "submit", "error_type": type(exc).__name__},
                ) from exc
            except httpx.ReadTimeout as exc:
                logger.error(
                    "sta1n job submit read timeout (base_url=%s); refusing failover to avoid duplicate billing",
                    redact_url_secrets(self.base_url),
                )
                raise ImageGenError(
                    "ERR_STA1N_SUBMIT_TIMEOUT",
                    "sta1n 提交生图任务超时，为防止重复扣点未重试",
                    status_code=504,
                    safe_to_failover=False,
                    detail={"stage": "submit", "error_type": "ReadTimeout"},
                ) from exc
            except httpx.HTTPError as exc:
                logger.error(
                    "sta1n job submit HTTP error (base_url=%s, err=%s)",
                    redact_url_secrets(self.base_url),
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_STA1N_NETWORK_ERROR",
                    f"sta1n 提交任务网络异常（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=False,
                    detail={"stage": "submit", "error_type": type(exc).__name__},
                ) from exc

        if submit_resp.status_code == 404:
            logger.info(
                "sta1n POST /api/web/jobs returned 404 on %s; falling back to legacy GET /generate",
                redact_url_secrets(self.base_url),
            )
            return await self._generate_via_legacy_get(params, started_monotonic=started)

        if submit_resp.status_code not in (200, 202):
            snippet = safe_error_snippet(submit_resp.content)
            safe_failover = submit_resp.status_code in _SAFE_FAILOVER_SUBMIT_CODES
            logger.warning(
                "sta1n POST /api/web/jobs rejected (status=%d, safe_to_failover=%s)",
                submit_resp.status_code,
                safe_failover,
            )
            raise ImageGenError(
                "ERR_STA1N_SUBMIT_FAILED",
                f"sta1n 提交任务失败（HTTP {submit_resp.status_code}）",
                status_code=502 if submit_resp.status_code >= 500 else submit_resp.status_code,
                safe_to_failover=safe_failover,
                detail={
                    "stage": "submit",
                    "upstream_status": submit_resp.status_code,
                    "upstream_snippet": snippet,
                },
            )

        try:
            submit_data = submit_resp.json()
        except ValueError as exc:
            raise ImageGenError(
                "ERR_STA1N_INVALID_RESPONSE",
                "sta1n 提交任务响应不是有效的 JSON",
                status_code=502,
                safe_to_failover=False,
                detail={"upstream_snippet": safe_error_snippet(submit_resp.content)},
            ) from exc

        if not isinstance(submit_data, dict):
            raise ImageGenError(
                "ERR_STA1N_INVALID_RESPONSE",
                "sta1n 提交任务响应结构异常",
                status_code=502,
                safe_to_failover=False,
            )

        job_id = str(submit_data.get("id") or "").strip()
        if not job_id:
            err_msg = safe_error_snippet(
                str(submit_data.get("error") or submit_data.get("message") or "未返回任务 ID")
            )
            raise ImageGenError(
                "ERR_STA1N_SUBMIT_FAILED",
                f"sta1n 提交任务未返回有效任务 ID：{err_msg}",
                status_code=502,
                safe_to_failover=False,
                detail={"upstream_error": err_msg},
            )

        cost = submit_data.get("cost")
        image, poll_meta = await self._poll_web_job(job_id, started_monotonic=started)
        elapsed_ms = int((time.monotonic() - started) * 1000)

        meta: dict[str, Any] = {
            "channel": "web_jobs",
            "size_tier": params["size"],
            "effective_steps": params["steps"],
            **poll_meta,
        }
        if cost is not None:
            meta["cost"] = cost

        return ImageGenResult(
            backend=self.backend_name,
            model=str(params["model"]),
            final_prompt=compose_nai_prompt(str(params["tag"]), str(params["artist"])),
            negative_prompt=str(params["negative"]),
            seed=None,
            elapsed_ms=elapsed_ms,
            images=[image],
            meta=meta,
        )

    async def fetch_quota(self) -> QuotaResult:
        """Query sta1n user balance via ``POST {base_url}/api/api/getUser``."""
        url = f"{self.base_url}/api/api/getUser"
        timeout_s = min(15.0, self.request_timeout)

        async with self._build_client(timeout_s, connect_timeout=min(10.0, timeout_s)) as client:
            try:
                response = await client.post(
                    url,
                    json={"toUserId": self._token},
                    headers={"Content-Type": "application/json"},
                )
            except httpx.HTTPError as exc:
                logger.warning(
                    "sta1n quota query failed (base_url=%s, err=%s)",
                    redact_url_secrets(self.base_url),
                    type(exc).__name__,
                )
                return QuotaResult(
                    ok=False,
                    message=f"查询 sta1n 余额失败（{type(exc).__name__}）",
                )

        if response.status_code != 200:
            snippet = safe_error_snippet(response.content)
            logger.warning(
                "sta1n quota query returned HTTP %d (base_url=%s)",
                response.status_code,
                redact_url_secrets(self.base_url),
            )
            return QuotaResult(
                ok=False,
                message=f"查询 sta1n 余额失败（HTTP {response.status_code}）：{snippet or '上游拒绝请求'}",
            )

        try:
            payload = response.json()
        except ValueError:
            return QuotaResult(
                ok=False,
                message="sta1n 余额响应不是有效的 JSON",
            )

        if not isinstance(payload, dict):
            return QuotaResult(ok=False, message="sta1n 余额响应结构异常")

        status = str(payload.get("status") or "").strip().lower()
        data = payload.get("data")
        if status == "ok" and isinstance(data, dict):
            raw_val = data.get("value")
            raw_bal = data.get("balance")
            raw_enabled = data.get("enabled")
            value = int(raw_val) if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) else None
            balance = int(raw_bal) if isinstance(raw_bal, (int, float)) and not isinstance(raw_bal, bool) else None
            enabled = bool(raw_enabled) if raw_enabled is not None else None
            return QuotaResult(
                ok=True,
                value=value,
                balance=balance,
                enabled=enabled,
                message="余额查询成功",
            )

        err_msg = safe_error_snippet(
            str(payload.get("message") or payload.get("error") or f"status={status or 'unknown'}")
        )
        return QuotaResult(ok=False, message=f"sta1n 余额查询未成功：{err_msg}")
