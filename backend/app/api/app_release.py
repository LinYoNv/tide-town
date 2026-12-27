"""Android APK and Web Bundle OTA release metadata query and streaming download API."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import APIRouter, Depends, Request, Response
    from fastapi.responses import FileResponse, JSONResponse
else:
    try:
        from fastapi import APIRouter, Depends, Request, Response
        from fastapi.responses import FileResponse, JSONResponse

        _HAS_FASTAPI = True
    except ImportError:  # pragma: no cover - allows standalone unit tests without FastAPI
        _HAS_FASTAPI = False
        APIRouter = Any
        Depends = None
        Request = Any
        Response = Any
        FileResponse = Any
        JSONResponse = Any

from app.auth.deps import get_container, require_auth
from app.config import APP_VERSION, AppError, Settings

logger = logging.getLogger(__name__)

ANDROID_PLATFORM = "android"
ANDROID_METADATA_FILENAME = "android-latest.json"
ANDROID_DOWNLOAD_URL = "/api/app/android/download"
APK_MEDIA_TYPE = "application/vnd.android.package-archive"

WEB_PLATFORM = "web"
WEB_METADATA_FILENAME = "web-latest.json"
WEB_DOWNLOAD_URL = "/api/app/web/download"
WEB_BUNDLE_MEDIA_TYPE = "application/zip"

CACHE_CONTROL_PRIVATE_NO_CACHE = "private, no-cache"

_MAX_METADATA_BYTES = 64 * 1024
_SAFE_APK_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.apk\Z")
_SAFE_ZIP_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.zip\Z")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")
_ANDROID_APP_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)+\Z")
_SAFE_VERSION_NAME_RE = re.compile(r"^[\x20-\x7e]{1,64}\Z")
_WEB_BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,64}\Z")
_WEB_ENTRY_SCRIPT_RE = re.compile(r"^index-[A-Za-z0-9_-]{1,64}\.js\Z")


@dataclass(frozen=True, slots=True)
class AndroidRelease:
    """Validated Android APK release metadata coupled with its verified on-disk file."""

    platform: str
    application_id: str
    version_code: int
    version_name: str
    file_name: str
    size_bytes: int
    sha256: str
    built_at: str
    changelog: str
    file_path: Path
    stat_result: os.stat_result

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "application_id": self.application_id,
            "version_code": self.version_code,
            "version_name": self.version_name,
            "file_name": self.file_name,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "built_at": self.built_at,
            "changelog": self.changelog,
            "download_url": ANDROID_DOWNLOAD_URL,
        }


@dataclass(frozen=True, slots=True)
class WebBundleRelease:
    """Validated Web Bundle OTA metadata coupled with its verified on-disk ZIP archive."""

    platform: str
    bundle_id: str
    entry_script: str
    file_name: str
    size_bytes: int
    sha256: str
    min_native_version_code: int
    built_at: str
    changelog: str
    file_path: Path
    stat_result: os.stat_result
    app_version: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "app_version": self.app_version or APP_VERSION,
            "bundle_id": self.bundle_id,
            "entry_script": self.entry_script,
            "file_name": self.file_name,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "min_native_version_code": self.min_native_version_code,
            "built_at": self.built_at,
            "changelog": self.changelog,
            "download_url": WEB_DOWNLOAD_URL,
        }


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_valid_iso_datetime(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or len(value) > 64 or any(ch in value for ch in ("\r", "\n", "\x00")):
        return False
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return True


def etag_matches(if_none_match: str, etag: str) -> bool:
    """Return True if an ``If-None-Match`` header value matches ``etag`` (weak/strong/list/*)."""
    raw_value = if_none_match.strip()
    if not raw_value:
        return False
    if raw_value == "*":
        return True
    target = etag.removeprefix("W/").strip()
    for part in raw_value.split(","):
        candidate = part.strip().removeprefix("W/").strip()
        if candidate == target:
            return True
    return False


def _load_metadata_object(
    settings: Settings,
    metadata_filename: str,
    label: str,
) -> tuple[dict[str, Any], Path] | None:
    """Read and validate a JSON metadata object directly inside ``settings.releases_dir``.

    Returns ``None`` silently when the metadata file does not exist (and is not a symlink).
    Logs a ``WARNING`` and returns ``None`` if the path escapes ``releases_dir``, is not a
    regular file within ``_MAX_METADATA_BYTES``, or contains invalid JSON.
    """
    releases_dir = settings.releases_dir
    metadata_path = releases_dir / metadata_filename
    if not metadata_path.exists() and not metadata_path.is_symlink():
        return None

    try:
        releases_root = releases_dir.resolve()
        resolved_meta = metadata_path.resolve()
    except OSError as exc:
        logger.warning("Failed to resolve %s metadata path %s: %s", label, metadata_path, exc)
        return None

    if not resolved_meta.is_relative_to(releases_root) or resolved_meta.parent != releases_root:
        logger.warning(
            "Rejected %s metadata outside releases_dir: %s -> %s",
            label,
            metadata_path,
            resolved_meta,
        )
        return None

    try:
        meta_stat = resolved_meta.stat()
    except OSError as exc:
        logger.warning("Failed to stat %s metadata %s: %s", label, resolved_meta, exc)
        return None

    if not stat.S_ISREG(meta_stat.st_mode):
        logger.warning("%s metadata is not a regular file: %s", label, resolved_meta)
        return None
    if meta_stat.st_size > _MAX_METADATA_BYTES:
        logger.warning(
            "%s metadata exceeds size limit (%d > %d bytes): %s",
            label,
            meta_stat.st_size,
            _MAX_METADATA_BYTES,
            resolved_meta,
        )
        return None

    try:
        raw_text = resolved_meta.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Malformed %s metadata %s: %s", label, resolved_meta, exc)
        return None

    if not isinstance(data, dict):
        logger.warning(
            "%s metadata root must be a JSON object, got %s",
            label,
            type(data).__name__,
        )
        return None

    return data, releases_root


def _resolve_verified_artifact(
    releases_dir: Path,
    releases_root: Path,
    file_name: str,
    expected_size: int,
    label: str,
) -> tuple[Path, os.stat_result] | None:
    """Resolve an artifact file inside ``releases_root`` and verify regular-file & exact size."""
    candidate = releases_dir / file_name
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        logger.warning("Failed to resolve %s path %s: %s", label, candidate, exc)
        return None

    if not resolved.is_relative_to(releases_root) or resolved.parent != releases_root:
        logger.warning(
            "Rejected %s path escaping releases_dir: %s -> %s",
            label,
            candidate,
            resolved,
        )
        return None

    try:
        artifact_stat = resolved.stat()
    except OSError as exc:
        logger.warning("Published %s file missing or unreadable (%s): %s", label, resolved, exc)
        return None

    if not stat.S_ISREG(artifact_stat.st_mode):
        logger.warning("Published %s path is not a regular file: %s", label, resolved)
        return None

    actual_size = int(artifact_stat.st_size)
    if actual_size != expected_size:
        logger.warning(
            "%s size mismatch for %s: metadata=%d disk=%d",
            label,
            file_name,
            expected_size,
            actual_size,
        )
        return None

    return resolved, artifact_stat


def load_android_release(settings: Settings) -> AndroidRelease | None:
    """Load and validate ``releases/android-latest.json`` and its APK on disk.

    Returns ``None`` cleanly when no release has been published yet. Logs a
    ``WARNING`` and degrades safely to ``None`` if metadata is malformed,
    points outside ``releases_dir``, or references a missing/mismatched APK.
    """
    loaded = _load_metadata_object(settings, ANDROID_METADATA_FILENAME, "Android release")
    if loaded is None:
        return None
    data, releases_root = loaded

    platform = data.get("platform")
    if platform != ANDROID_PLATFORM:
        logger.warning("Invalid Android release platform=%r", platform)
        return None

    application_id = data.get("application_id")
    if not isinstance(application_id, str) or not _ANDROID_APP_ID_RE.fullmatch(application_id):
        logger.warning("Invalid Android release application_id=%r", application_id)
        return None

    version_code = data.get("version_code")
    if not _is_positive_int(version_code):
        logger.warning("Invalid Android release version_code=%r", version_code)
        return None

    version_name = data.get("version_name")
    if (
        not isinstance(version_name, str)
        or not version_name.strip()
        or not _SAFE_VERSION_NAME_RE.fullmatch(version_name)
    ):
        logger.warning("Invalid Android release version_name=%r", version_name)
        return None

    file_name = data.get("file_name")
    if not isinstance(file_name, str) or not _SAFE_APK_FILENAME_RE.fullmatch(file_name):
        logger.warning("Rejected unsafe Android release file_name=%r", file_name)
        return None

    size_bytes = data.get("size_bytes")
    if not _is_non_negative_int(size_bytes):
        logger.warning("Invalid Android release size_bytes=%r", size_bytes)
        return None

    sha256 = data.get("sha256")
    if not isinstance(sha256, str) or not _SHA256_HEX_RE.fullmatch(sha256):
        logger.warning("Invalid Android release sha256=%r", sha256)
        return None

    built_at = data.get("built_at")
    if not _is_valid_iso_datetime(built_at):
        logger.warning("Invalid Android release built_at=%r", built_at)
        return None

    changelog = data.get("changelog")
    if not isinstance(changelog, str):
        logger.warning("Invalid Android release changelog type=%s", type(changelog).__name__)
        return None

    artifact = _resolve_verified_artifact(
        settings.releases_dir,
        releases_root,
        file_name,
        size_bytes,
        "Android APK",
    )
    if artifact is None:
        return None
    resolved_apk, apk_stat = artifact

    return AndroidRelease(
        platform=platform,
        application_id=application_id,
        version_code=version_code,
        version_name=version_name,
        file_name=file_name,
        size_bytes=int(apk_stat.st_size),
        sha256=sha256,
        built_at=built_at,
        changelog=changelog,
        file_path=resolved_apk,
        stat_result=apk_stat,
    )


def require_android_release(settings: Settings) -> AndroidRelease:
    """Return the active validated Android release or raise ``ERR_APK_NOT_FOUND`` (404)."""
    release = load_android_release(settings)
    if release is None:
        raise AppError(
            "ERR_APK_NOT_FOUND",
            "服务端暂未发布可下载的 Android 安装包",
            status_code=404,
        )
    return release


def load_web_bundle_release(settings: Settings) -> WebBundleRelease | None:
    """Load and validate ``releases/web-latest.json`` and its ZIP bundle on disk.

    Returns ``None`` cleanly when no Web Bundle OTA has been published yet. Logs a
    ``WARNING`` and degrades safely to ``None`` if metadata is malformed, points
    outside ``releases_dir``, or references a missing/mismatched ZIP archive.
    """
    loaded = _load_metadata_object(settings, WEB_METADATA_FILENAME, "Web bundle release")
    if loaded is None:
        return None
    data, releases_root = loaded

    platform = data.get("platform")
    if platform != WEB_PLATFORM:
        logger.warning("Invalid Web bundle release platform=%r", platform)
        return None

    bundle_id = data.get("bundle_id")
    if not isinstance(bundle_id, str) or not _WEB_BUNDLE_ID_RE.fullmatch(bundle_id):
        logger.warning("Invalid Web bundle release bundle_id=%r", bundle_id)
        return None

    entry_script = data.get("entry_script")
    if not isinstance(entry_script, str) or not _WEB_ENTRY_SCRIPT_RE.fullmatch(entry_script):
        logger.warning("Invalid Web bundle release entry_script=%r", entry_script)
        return None

    file_name = data.get("file_name")
    if not isinstance(file_name, str) or not _SAFE_ZIP_FILENAME_RE.fullmatch(file_name):
        logger.warning("Rejected unsafe Web bundle release file_name=%r", file_name)
        return None

    size_bytes = data.get("size_bytes")
    if not _is_non_negative_int(size_bytes):
        logger.warning("Invalid Web bundle release size_bytes=%r", size_bytes)
        return None

    sha256 = data.get("sha256")
    if not isinstance(sha256, str) or not _SHA256_HEX_RE.fullmatch(sha256):
        logger.warning("Invalid Web bundle release sha256=%r", sha256)
        return None

    min_native_version_code = data.get("min_native_version_code")
    if not _is_positive_int(min_native_version_code):
        logger.warning(
            "Invalid Web bundle release min_native_version_code=%r",
            min_native_version_code,
        )
        return None

    built_at = data.get("built_at")
    if not _is_valid_iso_datetime(built_at):
        logger.warning("Invalid Web bundle release built_at=%r", built_at)
        return None

    changelog = data.get("changelog")
    if not isinstance(changelog, str):
        logger.warning("Invalid Web bundle release changelog type=%s", type(changelog).__name__)
        return None

    raw_app_version = data.get("app_version")
    if raw_app_version is None:
        app_version = ""
    elif (
        not isinstance(raw_app_version, str)
        or not raw_app_version.strip()
        or not _SAFE_VERSION_NAME_RE.fullmatch(raw_app_version)
    ):
        logger.warning("Invalid Web bundle release app_version=%r", raw_app_version)
        return None
    else:
        app_version = raw_app_version.strip()

    artifact = _resolve_verified_artifact(
        settings.releases_dir,
        releases_root,
        file_name,
        size_bytes,
        "Web bundle ZIP",
    )
    if artifact is None:
        return None
    resolved_zip, zip_stat = artifact

    return WebBundleRelease(
        platform=platform,
        bundle_id=bundle_id,
        entry_script=entry_script,
        file_name=file_name,
        size_bytes=int(zip_stat.st_size),
        sha256=sha256,
        min_native_version_code=min_native_version_code,
        built_at=built_at,
        changelog=changelog,
        file_path=resolved_zip,
        stat_result=zip_stat,
        app_version=app_version,
    )


def require_web_bundle_release(settings: Settings) -> WebBundleRelease:
    """Return the active validated Web Bundle release or raise ``ERR_WEB_BUNDLE_NOT_FOUND`` (404)."""
    release = load_web_bundle_release(settings)
    if release is None:
        raise AppError(
            "ERR_WEB_BUNDLE_NOT_FOUND",
            "服务端暂未发布可下载的前端热更新包",
            status_code=404,
        )
    return release


def build_latest_release_payload(
    release: AndroidRelease | WebBundleRelease | None,
) -> dict[str, Any]:
    """Serialize ``GET /api/app/{android,web}/latest`` payload."""
    if release is None:
        return {"available": False, "latest": None}
    return {"available": True, "latest": release.to_public_dict()}


def build_download_headers(release: AndroidRelease) -> dict[str, str]:
    """Build deterministic HTTP headers for APK download and 304 responses."""
    return {
        "Content-Disposition": f'attachment; filename="{release.file_name}"',
        "ETag": f'"{release.sha256}"',
        "X-Apk-Sha256": release.sha256,
        "X-Apk-Version-Code": str(release.version_code),
        "X-Apk-Version-Name": release.version_name,
        "Cache-Control": CACHE_CONTROL_PRIVATE_NO_CACHE,
    }


def build_web_download_headers(release: WebBundleRelease) -> dict[str, str]:
    """Build deterministic HTTP headers for Web Bundle ZIP download and 304 responses."""
    return {
        "Content-Disposition": f'attachment; filename="{release.file_name}"',
        "ETag": f'"{release.sha256}"',
        "X-Bundle-Sha256": release.sha256,
        "X-Bundle-Id": release.bundle_id,
        "X-Entry-Script": release.entry_script,
        "Cache-Control": CACHE_CONTROL_PRIVATE_NO_CACHE,
    }


if TYPE_CHECKING or _HAS_FASTAPI:
    router = APIRouter(
        prefix="/api/app",
        dependencies=[Depends(require_auth)],
        tags=["app-release"],
    )

    def _build_artifact_download_response(
        request: Request,
        *,
        file_path: Path,
        stat_result: os.stat_result,
        media_type: str,
        headers: dict[str, str],
    ) -> Response:
        """Serve a validated release artifact with SHA-256 ETag and conditional 304 support."""
        if_none_match = request.headers.get("if-none-match")
        if if_none_match and etag_matches(if_none_match, headers["ETag"]):
            return Response(status_code=304, headers=headers)
        return FileResponse(
            path=file_path,
            media_type=media_type,
            headers=headers,
            stat_result=stat_result,
        )

    @router.get("/android/latest")
    async def get_latest_android_release(request: Request) -> JSONResponse:
        """Return currently published Android APK metadata (safe degrade if absent/corrupt)."""
        container = get_container(request)
        release = load_android_release(container.settings)
        return JSONResponse(
            content=build_latest_release_payload(release),
            headers={"Cache-Control": CACHE_CONTROL_PRIVATE_NO_CACHE},
        )

    @router.get("/android/download")
    @router.head("/android/download", include_in_schema=False)
    async def download_latest_android_apk(request: Request) -> Response:
        """Stream the published Android APK file with SHA-256 ETag and conditional 304 support."""
        container = get_container(request)
        release = require_android_release(container.settings)
        return _build_artifact_download_response(
            request,
            file_path=release.file_path,
            stat_result=release.stat_result,
            media_type=APK_MEDIA_TYPE,
            headers=build_download_headers(release),
        )

    @router.get("/web/latest")
    async def get_latest_web_bundle_release(request: Request) -> JSONResponse:
        """Return currently published Web Bundle OTA metadata (safe degrade if absent/corrupt)."""
        container = get_container(request)
        release = load_web_bundle_release(container.settings)
        return JSONResponse(
            content=build_latest_release_payload(release),
            headers={"Cache-Control": CACHE_CONTROL_PRIVATE_NO_CACHE},
        )

    @router.get("/web/download")
    @router.head("/web/download", include_in_schema=False)
    async def download_latest_web_bundle(request: Request) -> Response:
        """Stream the published Web Bundle ZIP with SHA-256 ETag and conditional 304 support."""
        container = get_container(request)
        release = require_web_bundle_release(container.settings)
        return _build_artifact_download_response(
            request,
            file_path=release.file_path,
            stat_result=release.stat_result,
            media_type=WEB_BUNDLE_MEDIA_TYPE,
            headers=build_web_download_headers(release),
        )
else:  # pragma: no cover - standalone unit-test import without FastAPI
    router = None
