"""OpenAI GPT Image provider supporting both Images API and Chat Completions relay modes."""

from __future__ import annotations

import logging
import re
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from app.image_gen.base import (
    PRE_REQUEST_CONNECT_ERRORS,
    ImageGenError,
    ImageGenProvider,
    build_image_httpx_client,
    decode_base64_image,
    redact_url_secrets,
    safe_error_snippet,
    validate_and_wrap_image,
)
from app.image_gen.types import (
    DEFAULT_GPT_IMAGE_BASE_URL,
    GPT_IMAGE_API_MODES,
    GPT_IMAGE_BACKGROUNDS,
    GPT_IMAGE_OUTPUT_FORMATS,
    GPT_IMAGE_QUALITIES,
    GeneratedImageBytes,
    ImageGenRequest,
    ImageGenResult,
)
from app.tts.fish_audio import normalize_proxy_url

logger = logging.getLogger(__name__)

DEFAULT_GPT_IMAGE_MODEL = "gpt-image-1"
DEFAULT_GPT_IMAGE_SIZE = "1024x1024"
DEFAULT_GPT_IMAGE_QUALITY = "auto"
DEFAULT_GPT_IMAGE_OUTPUT_FORMAT = "png"
DEFAULT_GPT_IMAGE_BACKGROUND = "auto"
DEFAULT_REQUEST_TIMEOUT = 180.0
DEFAULT_CONNECT_TIMEOUT = 15.0

_SAFE_FAILOVER_STATUS_CODES: frozenset[int] = frozenset({401, 403, 429, 502, 503})

# Extract inline data:image/...;base64,... payloads from Chat Completions text responses.
_CHAT_DATA_URI_RE = re.compile(
    r"data:image/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=\r\n]+",
    re.IGNORECASE,
)
# Extract Markdown HTTP(S) image links `![alt](https://...)` (never matches data: URIs).
_CHAT_MARKDOWN_IMG_URL_RE = re.compile(
    r"!\[[^\]]*\]\(\s*(https?://[^)\s]+)\s*\)",
    re.IGNORECASE,
)


def normalize_gpt_image_endpoint(base_url: str, api_mode: str = "images_api") -> str:
    """Resolve ``base_url`` (with or without ``/v1``) to the OpenAI Images or Chat endpoint."""
    cleaned = (base_url or DEFAULT_GPT_IMAGE_BASE_URL).strip().rstrip("/")
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            "GPT Image Base URL 必须以 http:// 或 https:// 开头",
            status_code=400,
        )

    mode = (api_mode or "images_api").strip()
    if mode not in GPT_IMAGE_API_MODES:
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            f"不支持的 GPT Image 接口模式：{mode}",
            status_code=400,
            detail={"supported_api_modes": list(GPT_IMAGE_API_MODES)},
        )

    lower = cleaned.lower()
    if mode == "images_api":
        if lower.endswith("/v1/images/generations"):
            return cleaned
        if lower.endswith("/v1"):
            return f"{cleaned}/images/generations"
        return f"{cleaned}/v1/images/generations"

    # chat_completions mode
    if lower.endswith("/v1/chat/completions"):
        return cleaned
    if lower.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


class GptImageProvider(ImageGenProvider):
    """GPT Image provider supporting standard ``/v1/images/generations`` and ``/v1/chat/completions`` relays."""

    backend_name = "gpt_image"

    def __init__(
        self,
        base_url: str = DEFAULT_GPT_IMAGE_BASE_URL,
        api_key: str = "",
        *,
        model: str = DEFAULT_GPT_IMAGE_MODEL,
        api_mode: str = "images_api",
        size: str = DEFAULT_GPT_IMAGE_SIZE,
        quality: str = DEFAULT_GPT_IMAGE_QUALITY,
        output_format: str = DEFAULT_GPT_IMAGE_OUTPUT_FORMAT,
        background: str = DEFAULT_GPT_IMAGE_BACKGROUND,
        timeout_seconds: float | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        proxy_url: str = "",
        bypass_system_proxy: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise ImageGenError(
                "ERR_IMAGE_NOT_CONFIGURED",
                "未配置 GPT Image API Key，请先在生图设置中保存密钥",
                status_code=400,
            )

        cleaned_mode = (api_mode or "images_api").strip()
        endpoint = normalize_gpt_image_endpoint(base_url or DEFAULT_GPT_IMAGE_BASE_URL, cleaned_mode)

        try:
            cleaned_proxy = normalize_proxy_url(proxy_url)
        except ValueError as exc:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                str(exc),
                status_code=400,
            ) from exc

        self.base_url = (base_url or DEFAULT_GPT_IMAGE_BASE_URL).strip().rstrip("/")
        self._api_key = cleaned_key
        self.api_mode = cleaned_mode
        self._endpoint = endpoint
        self.model = (model or DEFAULT_GPT_IMAGE_MODEL).strip() or DEFAULT_GPT_IMAGE_MODEL
        self.size = (size or DEFAULT_GPT_IMAGE_SIZE).strip() or DEFAULT_GPT_IMAGE_SIZE
        self.quality = (quality or DEFAULT_GPT_IMAGE_QUALITY).strip() or DEFAULT_GPT_IMAGE_QUALITY
        self.output_format = (
            (output_format or DEFAULT_GPT_IMAGE_OUTPUT_FORMAT).strip().lower()
            or DEFAULT_GPT_IMAGE_OUTPUT_FORMAT
        )
        self.background = (
            (background or DEFAULT_GPT_IMAGE_BACKGROUND).strip().lower()
            or DEFAULT_GPT_IMAGE_BACKGROUND
        )
        effective_timeout = timeout_seconds if timeout_seconds is not None else request_timeout
        self.request_timeout = max(5.0, float(effective_timeout))
        self.timeout_seconds = self.request_timeout
        self.connect_timeout = max(0.5, float(connect_timeout))
        self.proxy_url = cleaned_proxy
        self.bypass_system_proxy = bool(bypass_system_proxy)
        self._transport = transport

    async def _download_image_url(self, image_url: str) -> GeneratedImageBytes:
        cleaned_url = (image_url or "").strip()
        if not cleaned_url.startswith(("http://", "https://")):
            raise ImageGenError(
                "ERR_GPT_IMAGE_INVALID_URL",
                "GPT Image 响应包含无效的图片链接",
                status_code=502,
                safe_to_failover=False,
            )

        # Never forward Bearer token to third-party signed storage URLs (e.g. Azure/S3).
        headers: dict[str, str] = {}
        if urlsplit(cleaned_url).netloc == urlsplit(self.base_url).netloc:
            headers["Authorization"] = f"Bearer {self._api_key}"

        async with build_image_httpx_client(
            timeout_seconds=min(60.0, self.request_timeout),
            connect_timeout=self.connect_timeout,
            proxy_url=self.proxy_url,
            bypass_system_proxy=self.bypass_system_proxy,
            base_url=cleaned_url,
            transport=self._transport,
        ) as client:
            try:
                response = await client.get(cleaned_url, headers=headers)
            except httpx.HTTPError as exc:
                logger.error(
                    "GPT Image URL download failed (url=%s, err=%s)",
                    redact_url_secrets(cleaned_url),
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_GPT_IMAGE_DOWNLOAD_FAILED",
                    f"下载 GPT Image 图片失败（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=False,
                ) from exc

        if response.status_code != 200:
            raise ImageGenError(
                "ERR_GPT_IMAGE_DOWNLOAD_FAILED",
                f"下载 GPT Image 图片失败（HTTP {response.status_code}）",
                status_code=502,
                safe_to_failover=False,
                detail={
                    "upstream_status": response.status_code,
                    "upstream_snippet": safe_error_snippet(response.content),
                },
            )

        return validate_and_wrap_image(response.content, source="gpt_image")

    async def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        safe_endpoint = redact_url_secrets(self._endpoint)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with build_image_httpx_client(
            timeout_seconds=self.request_timeout,
            connect_timeout=self.connect_timeout,
            proxy_url=self.proxy_url,
            bypass_system_proxy=self.bypass_system_proxy,
            base_url=self.base_url,
            transport=self._transport,
        ) as client:
            try:
                response = await client.post(self._endpoint, headers=headers, json=payload)
            except PRE_REQUEST_CONNECT_ERRORS as exc:
                logger.warning(
                    "GPT Image connection failed (endpoint=%s, err=%s)",
                    safe_endpoint,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_GPT_IMAGE_CONNECT_FAILED",
                    f"GPT Image 连接失败（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=True,
                    detail={"api_mode": self.api_mode, "error_type": type(exc).__name__},
                ) from exc
            except httpx.ReadTimeout as exc:
                logger.error(
                    "GPT Image ReadTimeout (endpoint=%s); refusing retry to prevent duplicate billing",
                    safe_endpoint,
                )
                raise ImageGenError(
                    "ERR_GPT_IMAGE_READ_TIMEOUT",
                    "GPT Image 请求读取超时，为防止重复扣费未重试",
                    status_code=504,
                    safe_to_failover=False,
                    detail={"api_mode": self.api_mode, "error_type": "ReadTimeout"},
                ) from exc
            except httpx.HTTPError as exc:
                logger.error(
                    "GPT Image HTTP error (endpoint=%s, err=%s)",
                    safe_endpoint,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_GPT_IMAGE_NETWORK_ERROR",
                    f"GPT Image 网络异常（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=False,
                    detail={"api_mode": self.api_mode, "error_type": type(exc).__name__},
                ) from exc

        status_code = response.status_code
        if 300 <= status_code < 400:
            raise ImageGenError(
                "ERR_GPT_IMAGE_REDIRECT_BLOCKED",
                f"GPT Image 上游返回了被禁止的重定向（HTTP {status_code}）",
                status_code=502,
                safe_to_failover=False,
            )

        if status_code not in (200, 201):
            snippet = safe_error_snippet(response.content)
            safe_failover = status_code in _SAFE_FAILOVER_STATUS_CODES
            logger.warning(
                "GPT Image upstream rejected request (endpoint=%s, status=%d, mode=%s)",
                safe_endpoint,
                status_code,
                self.api_mode,
            )
            mapped_status = 504 if status_code == 504 else (502 if status_code >= 500 else status_code)
            raise ImageGenError(
                "ERR_GPT_IMAGE_UPSTREAM_ERROR",
                f"GPT Image 生图失败（HTTP {status_code}）",
                status_code=mapped_status,
                safe_to_failover=safe_failover,
                detail={
                    "api_mode": self.api_mode,
                    "upstream_status": status_code,
                    "upstream_snippet": snippet,
                },
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise ImageGenError(
                "ERR_GPT_IMAGE_INVALID_RESPONSE",
                "GPT Image 响应不是有效的 JSON",
                status_code=502,
                safe_to_failover=False,
                detail={"upstream_snippet": safe_error_snippet(response.content)},
            ) from exc

        if not isinstance(body, dict):
            raise ImageGenError(
                "ERR_GPT_IMAGE_INVALID_RESPONSE",
                "GPT Image 响应结构异常",
                status_code=502,
                safe_to_failover=False,
            )
        return body

    async def _generate_images_api(
        self,
        *,
        prompt: str,
        model: str,
        req: ImageGenRequest,
        started: float,
    ) -> ImageGenResult:
        n = max(1, min(4, int(req.n)))
        size = (req.gpt_size or req.size or self.size or DEFAULT_GPT_IMAGE_SIZE).strip()
        quality = (
            (req.gpt_quality or req.quality or self.quality or DEFAULT_GPT_IMAGE_QUALITY).strip().lower()
        )
        output_format = (
            (
                req.gpt_output_format
                or req.output_format
                or self.output_format
                or DEFAULT_GPT_IMAGE_OUTPUT_FORMAT
            )
            .strip()
            .lower()
        )
        background = (
            (req.gpt_background or req.background or self.background or DEFAULT_GPT_IMAGE_BACKGROUND)
            .strip()
            .lower()
        )

        if quality not in GPT_IMAGE_QUALITIES:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 GPT Image 质量档位：{quality}",
                status_code=400,
                detail={"supported_qualities": list(GPT_IMAGE_QUALITIES)},
            )
        if output_format not in GPT_IMAGE_OUTPUT_FORMATS:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 GPT Image 输出格式：{output_format}",
                status_code=400,
                detail={"supported_output_formats": list(GPT_IMAGE_OUTPUT_FORMATS)},
            )
        if background not in GPT_IMAGE_BACKGROUNDS:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 GPT Image 背景选项：{background}",
                status_code=400,
                detail={"supported_backgrounds": list(GPT_IMAGE_BACKGROUNDS)},
            )

        # IMPORTANT: Do NOT send `response_format` — official gpt-image-1 rejects it with HTTP 400.
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": n,
            "size": size,
            "quality": quality,
            "output_format": output_format,
        }
        if background != "auto":
            payload["background"] = background

        body = await self._post_json(payload)
        raw_data = body.get("data")
        if not isinstance(raw_data, list) or not raw_data:
            raise ImageGenError(
                "ERR_GPT_IMAGE_NO_IMAGES",
                "GPT Image 响应缺少 data 图片列表",
                status_code=502,
                safe_to_failover=False,
            )

        images: list[GeneratedImageBytes] = []
        revised_prompts: list[str] = []
        for item in raw_data:
            if not isinstance(item, dict):
                continue
            revised = item.get("revised_prompt")
            if isinstance(revised, str) and revised.strip():
                revised_prompts.append(revised.strip())
            b64_val = item.get("b64_json")
            url_val = item.get("url")
            if isinstance(b64_val, str) and b64_val.strip():
                images.append(decode_base64_image(b64_val, source="gpt_image"))
            elif isinstance(url_val, str) and url_val.strip():
                images.append(await self._download_image_url(url_val))

        if not images:
            raise ImageGenError(
                "ERR_GPT_IMAGE_NO_IMAGES",
                "GPT Image 响应中未找到有效图片（无 b64_json 或 url）",
                status_code=502,
                safe_to_failover=False,
            )

        elapsed_ms = int((time.monotonic() - started) * 1000)
        meta: dict[str, Any] = {
            "api_mode": "images_api",
            "size": size,
            "quality": quality,
            "output_format": output_format,
            "background": background,
        }
        if revised_prompts:
            meta["revised_prompt"] = revised_prompts[0]

        return ImageGenResult(
            backend=self.backend_name,
            model=model,
            final_prompt=prompt,
            negative_prompt="",
            seed=None,
            elapsed_ms=elapsed_ms,
            images=images,
            meta=meta,
        )

    async def _extract_chat_images(self, body: dict[str, Any]) -> list[GeneratedImageBytes]:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ImageGenError(
                "ERR_GPT_IMAGE_NO_IMAGES",
                "Chat 模式响应缺少 choices[0]",
                status_code=502,
                safe_to_failover=False,
            )

        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ImageGenError(
                "ERR_GPT_IMAGE_NO_IMAGES",
                "Chat 模式响应缺少 choices[0].message",
                status_code=502,
                safe_to_failover=False,
            )

        text_chunks: list[str] = []
        structured_urls: list[str] = []

        content = message.get("content")
        if isinstance(content, str):
            text_chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if isinstance(part.get("text"), str):
                    text_chunks.append(part["text"])
                img_obj = part.get("image_url")
                if isinstance(img_obj, dict) and isinstance(img_obj.get("url"), str):
                    structured_urls.append(img_obj["url"].strip())
                elif isinstance(img_obj, str):
                    structured_urls.append(img_obj.strip())

        # Some OpenAI-compatible chat relays also attach `message.images`.
        extra_images = message.get("images")
        if isinstance(extra_images, list):
            for entry in extra_images:
                if isinstance(entry, str) and entry.strip():
                    structured_urls.append(entry.strip())
                elif isinstance(entry, dict):
                    img_obj = entry.get("image_url")
                    if isinstance(img_obj, dict) and isinstance(img_obj.get("url"), str):
                        structured_urls.append(img_obj["url"].strip())
                    elif isinstance(entry.get("url"), str):
                        structured_urls.append(entry["url"].strip())
                    elif isinstance(entry.get("b64_json"), str):
                        structured_urls.append(f"data:image/png;base64,{entry['b64_json'].strip()}")

        combined_text = "\n".join(text_chunks)
        data_uris: list[str] = []
        http_urls: list[str] = []
        seen_keys: set[str] = set()

        for candidate in structured_urls:
            if not candidate or candidate in seen_keys:
                continue
            seen_keys.add(candidate)
            if candidate.lower().startswith("data:image/"):
                data_uris.append(candidate)
            elif candidate.startswith(("http://", "https://")):
                http_urls.append(candidate)

        for match in _CHAT_DATA_URI_RE.finditer(combined_text):
            uri = match.group(0).strip()
            if uri not in seen_keys:
                seen_keys.add(uri)
                data_uris.append(uri)

        for match in _CHAT_MARKDOWN_IMG_URL_RE.finditer(combined_text):
            url = match.group(1).strip()
            if url not in seen_keys:
                seen_keys.add(url)
                http_urls.append(url)

        images: list[GeneratedImageBytes] = []
        for uri in data_uris:
            images.append(decode_base64_image(uri, source="gpt_image"))
        for url in http_urls:
            images.append(await self._download_image_url(url))

        if not images:
            logger.warning(
                "GPT Image chat_completions response contained no extractable images (preview=%r)",
                safe_error_snippet(combined_text, limit=120),
            )
            raise ImageGenError(
                "ERR_GPT_IMAGE_NO_IMAGES",
                "Chat 模式响应中未提取到有效图片（未找到 data:image Base64 或 Markdown 图片链接）",
                status_code=502,
                safe_to_failover=False,
            )

        return images

    async def _generate_chat_completions(
        self,
        *,
        prompt: str,
        model: str,
        started: float,
    ) -> ImageGenResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        body = await self._post_json(payload)
        images = await self._extract_chat_images(body)
        elapsed_ms = int((time.monotonic() - started) * 1000)

        return ImageGenResult(
            backend=self.backend_name,
            model=model,
            final_prompt=prompt,
            negative_prompt="",
            seed=None,
            elapsed_ms=elapsed_ms,
            images=images,
            meta={"api_mode": "chat_completions"},
        )

    async def generate(self, req: ImageGenRequest) -> ImageGenResult:
        """Generate image(s) via OpenAI Images API or Chat Completions relay mode.

        Intentionally does NOT prepend NAI artist tag strings to ``req.prompt``.
        """
        started = time.monotonic()
        prompt = (req.prompt or "").strip()
        if not prompt:
            raise ImageGenError(
                "ERR_IMAGE_EMPTY_PROMPT",
                "生图提示词不能为空",
                status_code=400,
            )

        model = (req.model or self.model or DEFAULT_GPT_IMAGE_MODEL).strip()
        if self.api_mode == "chat_completions":
            return await self._generate_chat_completions(prompt=prompt, model=model, started=started)
        return await self._generate_images_api(prompt=prompt, model=model, req=req, started=started)
