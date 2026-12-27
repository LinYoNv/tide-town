"""Positive and negative security tests for Android APK & Web Bundle OTA release APIs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qsl

import pytest

from app.api.app_release import (
    ANDROID_DOWNLOAD_URL,
    ANDROID_METADATA_FILENAME,
    APK_MEDIA_TYPE,
    CACHE_CONTROL_PRIVATE_NO_CACHE,
    WEB_BUNDLE_MEDIA_TYPE,
    WEB_DOWNLOAD_URL,
    WEB_METADATA_FILENAME,
    build_download_headers,
    build_latest_release_payload,
    build_web_download_headers,
    etag_matches,
    load_android_release,
    load_web_bundle_release,
    require_android_release,
    require_web_bundle_release,
)
from app.auth.deps import (
    extract_session_token,
    is_readonly_media_asset_request,
    require_auth,
)
from app.auth.service import AuthService
from app.config import APP_VERSION, AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database
from app.db.migrations import run_migrations
from app.runtime import AppContainer

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


class _CaseInsensitiveHeaders:
    """Minimal Starlette-compatible case-insensitive headers view."""

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self._data: dict[str, str] = {
            k.lower(): v for k, v in (initial or {}).items()
        }

    def get(self, key: str, default: str | None = None) -> str | None:
        return self._data.get(key.lower(), default)


def _make_request(
    method: str,
    raw_url: str,
    *,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    query_params: dict[str, str] | None = None,
    container: AppContainer | None = None,
) -> Any:
    if "?" in raw_url:
        raw_path, raw_query = raw_url.split("?", 1)
    else:
        raw_path, raw_query = raw_url, ""
    merged_query = dict(parse_qsl(raw_query, keep_blank_values=True))
    if query_params:
        merged_query.update(query_params)
    return SimpleNamespace(
        method=method,
        url=SimpleNamespace(path=raw_path),
        headers=_CaseInsensitiveHeaders(headers),
        cookies=dict(cookies or {}),
        query_params=merged_query,
        app=SimpleNamespace(state=SimpleNamespace(container=container)),
    )


def _publish_fixture_release(
    settings: Settings,
    *,
    apk_bytes: bytes = b"PK\x03\x04tide-town-android-apk-payload" * 64,
    file_name: str = "tide-town-v0.6.11-b11.apk",
    version_code: int = 11,
    version_name: str = "0.6.11",
    built_at: str = "2026-12-08T15:43:20Z",
    changelog: str = "1. 新增应用内一键更新\n2. 优化稳定性和体验",
    overrides: dict[str, Any] | None = None,
    write_apk: bool = True,
) -> tuple[dict[str, Any], bytes, str]:
    settings.ensure_data_dirs()
    sha256_hex = hashlib.sha256(apk_bytes).hexdigest()
    if write_apk:
        (settings.releases_dir / file_name).write_bytes(apk_bytes)
    metadata: dict[str, Any] = {
        "platform": "android",
        "application_id": "com.rptown.app",
        "version_code": version_code,
        "version_name": version_name,
        "file_name": file_name,
        "size_bytes": len(apk_bytes),
        "sha256": sha256_hex,
        "built_at": built_at,
        "changelog": changelog,
    }
    if overrides:
        metadata.update(overrides)
    (settings.releases_dir / ANDROID_METADATA_FILENAME).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata, apk_bytes, sha256_hex


def _publish_fixture_web_bundle(
    settings: Settings,
    *,
    zip_bytes: bytes = b"PK\x03\x04tide-town-web-bundle-payload" * 64,
    bundle_id: str = "web-20261208-9b41d260",
    entry_script: str = "index-D7z_5iRx.js",
    file_name: str = "tide-town-web-20261208-9b41d260.zip",
    min_native_version_code: int = 13,
    built_at: str = "2026-12-08T14:00:00Z",
    changelog: str = "优化聊天输入框并支持界面免重装热更新",
    overrides: dict[str, Any] | None = None,
    write_zip: bool = True,
) -> tuple[dict[str, Any], bytes, str]:
    settings.ensure_data_dirs()
    sha256_hex = hashlib.sha256(zip_bytes).hexdigest()
    if write_zip:
        (settings.releases_dir / file_name).write_bytes(zip_bytes)
    metadata: dict[str, Any] = {
        "platform": "web",
        "bundle_id": bundle_id,
        "entry_script": entry_script,
        "file_name": file_name,
        "size_bytes": len(zip_bytes),
        "sha256": sha256_hex,
        "min_native_version_code": min_native_version_code,
        "built_at": built_at,
        "changelog": changelog,
    }
    if overrides:
        metadata.update(overrides)
    (settings.releases_dir / WEB_METADATA_FILENAME).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata, zip_bytes, sha256_hex


# ---------------------------------------------------------------------------
# 1. Settings & pure release loader / header / ETag unit tests (no FastAPI needed)
# ---------------------------------------------------------------------------


def test_settings_releases_dir_created_with_private_permissions(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    assert settings.releases_dir == settings.data_dir / "releases"
    settings.ensure_data_dirs()
    assert settings.releases_dir.is_dir()
    if os.name == "posix":
        mode = stat.S_IMODE(settings.releases_dir.stat().st_mode)
        assert mode == 0o700


def test_load_android_release_absent_returns_none_without_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_android_release(settings) is None
        settings.ensure_data_dirs()
        assert load_android_release(settings) is None
    assert not caplog.records
    assert build_latest_release_payload(None) == {"available": False, "latest": None}

    with pytest.raises(AppError) as exc_info:
        require_android_release(settings)
    assert exc_info.value.status_code == 404
    assert exc_info.value.code == "ERR_APK_NOT_FOUND"
    assert exc_info.value.message == "服务端暂未发布可下载的 Android 安装包"


def test_load_android_release_valid_payload_and_headers(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    meta, apk_bytes, sha256_hex = _publish_fixture_release(settings)

    release = load_android_release(settings)
    assert release is not None
    assert release.file_path == (settings.releases_dir / meta["file_name"]).resolve()
    assert release.size_bytes == len(apk_bytes)
    assert release.sha256 == sha256_hex

    payload = build_latest_release_payload(release)
    assert payload == {
        "available": True,
        "latest": {
            "platform": "android",
            "application_id": "com.rptown.app",
            "version_code": 11,
            "version_name": "0.6.11",
            "file_name": "tide-town-v0.6.11-b11.apk",
            "size_bytes": len(apk_bytes),
            "sha256": sha256_hex,
            "built_at": "2026-12-08T15:43:20Z",
            "changelog": "1. 新增应用内一键更新\n2. 优化稳定性和体验",
            "download_url": ANDROID_DOWNLOAD_URL,
        },
    }

    headers = build_download_headers(release)
    assert headers == {
        "Content-Disposition": 'attachment; filename="tide-town-v0.6.11-b11.apk"',
        "ETag": f'"{sha256_hex}"',
        "X-Apk-Sha256": sha256_hex,
        "X-Apk-Version-Code": "11",
        "X-Apk-Version-Name": "0.6.11",
        "Cache-Control": CACHE_CONTROL_PRIVATE_NO_CACHE,
    }


def test_etag_matches_variants() -> None:
    etag = f'"{"a" * 64}"'
    assert etag_matches(etag, etag) is True
    assert etag_matches(f"W/{etag}", etag) is True
    assert etag_matches(f'"{"b" * 64}", {etag}', etag) is True
    assert etag_matches("*", etag) is True
    assert etag_matches(f'"{"b" * 64}"', etag) is False
    assert etag_matches("", etag) is False
    assert etag_matches("   ", etag) is False


@pytest.mark.parametrize(
    "bad_file_name",
    [
        "../secret.apk",
        "..\\secret.apk",
        "../../etc/passwd",
        "sub/app.apk",
        ".hidden.apk",
        "-leading-dash.apk",
        "bad name.apk",
        "app.apk\n",
        "not-an-apk.zip",
        "",
        "a" * 122 + ".apk",
    ],
)
def test_load_android_release_rejects_unsafe_filenames_and_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    bad_file_name: str,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    # Place a real secret file outside releases_dir to verify traversal cannot read it
    (settings.data_dir / "secret.apk").write_bytes(b"TOP_SECRET_BYTES")
    _publish_fixture_release(
        settings,
        overrides={"file_name": bad_file_name},
        write_apk=False,
    )

    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_android_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    with pytest.raises(AppError) as exc_info:
        require_android_release(settings)
    assert exc_info.value.status_code == 404
    assert exc_info.value.code == "ERR_APK_NOT_FOUND"


def test_load_android_release_rejects_symlink_escaping_releases_dir(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    secret_bytes = b"SECRET_OUTSIDE_RELEASES_DIR"
    outside_file = settings.data_dir / "outside-secret.apk"
    outside_file.write_bytes(secret_bytes)

    link_path = settings.releases_dir / "escaped.apk"
    try:
        link_path.symlink_to(outside_file)
    except (OSError, NotImplementedError):
        pytest.skip("OS environment does not permit creating file symlinks")

    _publish_fixture_release(
        settings,
        apk_bytes=secret_bytes,
        file_name="escaped.apk",
        write_apk=False,
    )
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_android_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("wrong_platform", {"platform": "ios"}),
        ("invalid_app_id", {"application_id": "invalid"}),
        ("zero_version_code", {"version_code": 0}),
        ("negative_version_code", {"version_code": -3}),
        ("bool_version_code", {"version_code": True}),
        ("blank_version_name", {"version_name": "   "}),
        ("crlf_version_name", {"version_name": "0.6.11\r\nX-Injected: 1"}),
        ("uppercase_sha256", {"sha256": "A" * 64}),
        ("short_sha256", {"sha256": "a" * 63}),
        ("non_hex_sha256", {"sha256": "g" * 64}),
        ("negative_size", {"size_bytes": -1}),
        ("bool_size", {"size_bytes": False}),
        ("mismatched_size", {"size_bytes": 999999}),
        ("invalid_built_at", {"built_at": "not-an-iso-timestamp"}),
        ("non_string_changelog", {"changelog": ["list", "not", "str"]}),
    ],
)
def test_load_android_release_degrades_safely_on_invalid_metadata_fields(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    label: str,
    overrides: dict[str, Any],
) -> None:
    settings = Settings(data_dir=tmp_path / f"data-{label}")
    _publish_fixture_release(settings, overrides=overrides)
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_android_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


def test_load_android_release_degrades_safely_on_corrupt_json_and_missing_apk(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    meta_path = settings.releases_dir / ANDROID_METADATA_FILENAME

    # 1) Broken JSON syntax
    meta_path.write_text("{broken json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_android_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 2) Non-object JSON root
    caplog.clear()
    meta_path.write_text('["not", "an", "object"]', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_android_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 3) Non-UTF8 garbage bytes
    caplog.clear()
    meta_path.write_bytes(b"\xff\xfe\x00\x80")
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_android_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 4) Valid metadata pointing to missing APK file
    caplog.clear()
    _publish_fixture_release(settings, file_name="missing-file.apk", write_apk=False)
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_android_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


def test_load_web_bundle_release_absent_returns_none_without_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
        settings.ensure_data_dirs()
        assert load_web_bundle_release(settings) is None
    assert not caplog.records
    assert build_latest_release_payload(None) == {"available": False, "latest": None}

    with pytest.raises(AppError) as exc_info:
        require_web_bundle_release(settings)
    assert exc_info.value.status_code == 404
    assert exc_info.value.code == "ERR_WEB_BUNDLE_NOT_FOUND"
    assert exc_info.value.message == "服务端暂未发布可下载的前端热更新包"


def test_load_web_bundle_release_valid_payload_headers_and_coexistence(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    _publish_fixture_release(settings)
    meta, zip_bytes, sha256_hex = _publish_fixture_web_bundle(settings)

    android_release = load_android_release(settings)
    assert android_release is not None
    assert android_release.platform == "android"

    web_release = load_web_bundle_release(settings)
    assert web_release is not None
    assert web_release.file_path == (settings.releases_dir / meta["file_name"]).resolve()
    assert web_release.size_bytes == len(zip_bytes)
    assert web_release.sha256 == sha256_hex
    assert WEB_BUNDLE_MEDIA_TYPE == "application/zip"

    payload = build_latest_release_payload(web_release)
    assert payload == {
        "available": True,
        "latest": {
            "platform": "web",
            "app_version": APP_VERSION,
            "bundle_id": "web-20261208-9b41d260",
            "entry_script": "index-D7z_5iRx.js",
            "file_name": "tide-town-web-20261208-9b41d260.zip",
            "size_bytes": len(zip_bytes),
            "sha256": sha256_hex,
            "min_native_version_code": 13,
            "built_at": "2026-12-08T14:00:00Z",
            "changelog": "优化聊天输入框并支持界面免重装热更新",
            "download_url": WEB_DOWNLOAD_URL,
        },
    }

    headers = build_web_download_headers(web_release)
    assert headers == {
        "Content-Disposition": 'attachment; filename="tide-town-web-20261208-9b41d260.zip"',
        "ETag": f'"{sha256_hex}"',
        "X-Bundle-Sha256": sha256_hex,
        "X-Bundle-Id": "web-20261208-9b41d260",
        "X-Entry-Script": "index-D7z_5iRx.js",
        "Cache-Control": CACHE_CONTROL_PRIVATE_NO_CACHE,
    }


@pytest.mark.parametrize(
    "bad_file_name",
    [
        "../evil.zip",
        "..\\evil.zip",
        "../../etc/passwd",
        "sub/bundle.zip",
        ".hidden.zip",
        "-leading-dash.zip",
        "bad name.zip",
        "bundle.zip\n",
        "not-a-zip.apk",
        "",
        "a" * 122 + ".zip",
    ],
)
def test_load_web_bundle_release_rejects_unsafe_filenames_and_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    bad_file_name: str,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    (settings.data_dir / "evil.zip").write_bytes(b"TOP_SECRET_WEB_BYTES")
    _publish_fixture_web_bundle(
        settings,
        overrides={"file_name": bad_file_name},
        write_zip=False,
    )

    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    with pytest.raises(AppError) as exc_info:
        require_web_bundle_release(settings)
    assert exc_info.value.status_code == 404
    assert exc_info.value.code == "ERR_WEB_BUNDLE_NOT_FOUND"


def test_load_web_bundle_release_rejects_symlink_escaping_releases_dir(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    secret_bytes = b"SECRET_WEB_ZIP_OUTSIDE_RELEASES_DIR"
    outside_zip = settings.data_dir / "outside-secret.zip"
    outside_zip.write_bytes(secret_bytes)

    link_path = settings.releases_dir / "escaped.zip"
    try:
        link_path.symlink_to(outside_zip)
    except (OSError, NotImplementedError):
        pytest.skip("OS environment does not permit creating file symlinks")

    _publish_fixture_web_bundle(
        settings,
        zip_bytes=secret_bytes,
        file_name="escaped.zip",
        write_zip=False,
    )
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    with pytest.raises(AppError) as exc_info:
        require_web_bundle_release(settings)
    assert exc_info.value.status_code == 404
    assert exc_info.value.code == "ERR_WEB_BUNDLE_NOT_FOUND"

    # Metadata file itself as an escaping symlink must also be rejected with WARNING
    caplog.clear()
    outside_meta = settings.data_dir / "outside-web-latest.json"
    outside_meta.write_text(
        (settings.releases_dir / WEB_METADATA_FILENAME).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (settings.releases_dir / WEB_METADATA_FILENAME).unlink()
    (settings.releases_dir / WEB_METADATA_FILENAME).symlink_to(outside_meta)
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("wrong_platform", {"platform": "android"}),
        ("short_bundle_id", {"bundle_id": "ab"}),
        ("long_bundle_id", {"bundle_id": "a" * 66}),
        ("leading_dot_bundle_id", {"bundle_id": ".web-20261208"}),
        ("slash_bundle_id", {"bundle_id": "web/20261208"}),
        ("crlf_bundle_id", {"bundle_id": "web-2026\r\nX-Injected: 1"}),
        ("bad_entry_prefix", {"entry_script": "main-abc123.js"}),
        ("empty_entry_hash", {"entry_script": "index-.js"}),
        ("long_entry_hash", {"entry_script": f"index-{'a' * 65}.js"}),
        ("entry_with_path", {"entry_script": "assets/index-abc123.js"}),
        ("entry_with_dot_in_hash", {"entry_script": "index-abc.def.js"}),
        ("entry_wrong_ext", {"entry_script": "index-abc123.mjs"}),
        ("entry_with_newline", {"entry_script": "index-abc123.js\n"}),
        ("zero_min_native", {"min_native_version_code": 0}),
        ("negative_min_native", {"min_native_version_code": -3}),
        ("bool_min_native", {"min_native_version_code": True}),
        ("str_min_native", {"min_native_version_code": "13"}),
        ("uppercase_sha256", {"sha256": "A" * 64}),
        ("short_sha256", {"sha256": "a" * 63}),
        ("non_hex_sha256", {"sha256": "g" * 64}),
        ("negative_size", {"size_bytes": -1}),
        ("bool_size", {"size_bytes": False}),
        ("mismatched_size", {"size_bytes": 999999}),
        ("invalid_built_at", {"built_at": "not-an-iso-timestamp"}),
        ("empty_built_at", {"built_at": "   "}),
        ("non_string_changelog", {"changelog": ["list", "not", "str"]}),
        ("empty_app_version", {"app_version": ""}),
        ("blank_app_version", {"app_version": "   "}),
        ("crlf_app_version", {"app_version": "1.2.0\r\nX-Injected: 1"}),
        ("nul_app_version", {"app_version": "1.2.0\x00"}),
        ("too_long_app_version", {"app_version": "1" * 65}),
        ("int_app_version", {"app_version": 120}),
        ("list_app_version", {"app_version": ["1.2.0"]}),
    ],
)
def test_load_web_bundle_release_degrades_safely_on_invalid_metadata_fields(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    label: str,
    overrides: dict[str, Any],
) -> None:
    settings = Settings(data_dir=tmp_path / f"web-data-{label}")
    _publish_fixture_web_bundle(settings, overrides=overrides)
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


def test_load_web_bundle_release_app_version_explicit_and_legacy_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1) Explicit valid app_version is preserved verbatim in to_public_dict()
    settings_explicit = Settings(data_dir=tmp_path / "web-explicit-ver")
    _publish_fixture_web_bundle(
        settings_explicit,
        overrides={"app_version": "1.2.3-rc1"},
    )
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        rel_explicit = load_web_bundle_release(settings_explicit)
    assert rel_explicit is not None
    assert not caplog.records
    assert rel_explicit.app_version == "1.2.3-rc1"
    assert rel_explicit.to_public_dict()["app_version"] == "1.2.3-rc1"

    # 2) Legacy web-latest.json omitting app_version loads without warning and falls back to APP_VERSION
    settings_legacy = Settings(data_dir=tmp_path / "web-legacy-no-ver")
    _publish_fixture_web_bundle(settings_legacy)
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        rel_legacy = load_web_bundle_release(settings_legacy)
    assert rel_legacy is not None
    assert not caplog.records
    assert rel_legacy.app_version == ""
    assert rel_legacy.to_public_dict()["app_version"] == APP_VERSION


def test_load_web_bundle_release_degrades_safely_on_corrupt_json_and_missing_zip(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    meta_path = settings.releases_dir / WEB_METADATA_FILENAME

    # 1) Broken JSON syntax
    meta_path.write_text("{broken json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 2) Non-object JSON root
    caplog.clear()
    meta_path.write_text('["not", "an", "object"]', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 3) Non-UTF8 garbage bytes
    caplog.clear()
    meta_path.write_bytes(b"\xff\xfe\x00\x80")
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 4) Valid metadata pointing to missing ZIP file
    caplog.clear()
    _publish_fixture_web_bundle(settings, file_name="missing-bundle.zip", write_zip=False)
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 5) Directory disguised as bundle ZIP
    caplog.clear()
    dir_zip = settings.releases_dir / "fake-dir.zip"
    dir_zip.mkdir()
    _publish_fixture_web_bundle(
        settings,
        file_name="fake-dir.zip",
        overrides={"size_bytes": int(dir_zip.stat().st_size)},
        write_zip=False,
    )
    with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
        assert load_web_bundle_release(settings) is None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


# ---------------------------------------------------------------------------
# 2. Auth whitelist & real AuthService + SQLite DB security tests (no FastAPI needed)
# ---------------------------------------------------------------------------


def test_deps_whitelist_only_allows_get_and_head_on_exact_android_download_path() -> None:
    for method in ("GET", "HEAD"):
        ok_req = _make_request(method, "/api/app/android/download?token=valid_tok")
        assert is_readonly_media_asset_request(ok_req) is True
        assert extract_session_token(ok_req) == "valid_tok"

    # /api/app/android/latest MUST NEVER accept ?token=
    for method in ("GET", "HEAD"):
        latest_req = _make_request(method, "/api/app/android/latest?token=valid_tok")
        assert is_readonly_media_asset_request(latest_req) is False
        assert extract_session_token(latest_req) is None

    # Non-exact download path variants MUST be rejected
    for bad_path in (
        "/api/app/android/download/",
        "/api/app/android/download/extra",
        "/api/app/android/download\n",
        "/api/app/android",
        "/api/app/android/latest/",
    ):
        bad_req = _make_request("GET", bad_path, query_params={"token": "valid_tok"})
        assert is_readonly_media_asset_request(bad_req) is False
        assert extract_session_token(bad_req) is None

    # Write / mutating HTTP methods MUST be rejected even on exact /download path
    for method in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
        write_req = _make_request(method, "/api/app/android/download?token=valid_tok")
        assert is_readonly_media_asset_request(write_req) is False
        assert extract_session_token(write_req) is None


@pytest.mark.asyncio
async def test_require_auth_enforces_app_release_token_policy_with_real_auth_service(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="ReleaseAuth!2026",
        cookie_secure=False,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        auth_service = AuthService(db=db, settings=settings)
        await auth_service.ensure_password_initialized()
        container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
        )

        valid_token, session_info = await auth_service.login(
            client_ip="127.0.0.1",
            password="ReleaseAuth!2026",
            device_name="ota-test-device",
            device_type="android_apk",
        )

        # Positive: /latest accepts Bearer and Cookie
        bearer_latest = await require_auth(
            _make_request(
                "GET",
                "/api/app/android/latest",
                headers={"Authorization": f"Bearer {valid_token}"},
                container=container,
            )
        )
        assert bearer_latest.device_name == "ota-test-device"

        cookie_latest = await require_auth(
            _make_request(
                "GET",
                "/api/app/android/latest",
                cookies={settings.session_cookie_name: valid_token},
                container=container,
            )
        )
        assert cookie_latest.device_name == "ota-test-device"

        # Positive: /download accepts ?token= on GET & HEAD
        for method in ("GET", "HEAD"):
            dl_session = await require_auth(
                _make_request(
                    method,
                    f"/api/app/android/download?token={valid_token}",
                    container=container,
                )
            )
            assert dl_session.device_name == "ota-test-device"

        # Negative: unauthenticated /latest & /download -> 401
        for path in ("/api/app/android/latest", "/api/app/android/download"):
            with pytest.raises(AppError) as exc_info:
                await require_auth(_make_request("GET", path, container=container))
            assert exc_info.value.status_code == 401
            assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: /latest?token=<valid> MUST fail with 401
        with pytest.raises(AppError) as exc_info:
            await require_auth(
                _make_request(
                    "GET",
                    f"/api/app/android/latest?token={valid_token}",
                    container=container,
                )
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: forged token on /download MUST fail with 401
        with pytest.raises(AppError) as exc_info:
            await require_auth(
                _make_request(
                    "GET",
                    "/api/app/android/download?token=forged-token",
                    container=container,
                )
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: POST /api/app/android/download?token=<valid> MUST fail with 401
        with pytest.raises(AppError) as exc_info:
            await require_auth(
                _make_request(
                    "POST",
                    f"/api/app/android/download?token={valid_token}",
                    container=container,
                )
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: revoked token after logout MUST fail with 401
        await auth_service.logout(session_info.token_hash)
        with pytest.raises(AppError) as exc_info:
            await require_auth(
                _make_request(
                    "GET",
                    f"/api/app/android/download?token={valid_token}",
                    container=container,
                )
            )
        assert exc_info.value.status_code == 401
    finally:
        await db.close()


def test_deps_whitelist_rejects_query_token_on_all_web_bundle_endpoints() -> None:
    for path in (
        "/api/app/web/latest",
        "/api/app/web/download",
        "/api/app/web/download/",
        "/api/app/web",
    ):
        for method in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
            req = _make_request(method, f"{path}?token=valid_tok")
            assert is_readonly_media_asset_request(req) is False
            assert extract_session_token(req) is None


@pytest.mark.asyncio
async def test_require_auth_enforces_web_bundle_header_and_cookie_only_policy(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="WebOtaAuth!2026",
        cookie_secure=False,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        secrets = SecretManager(settings.secret_path)
        auth_service = AuthService(db=db, settings=settings)
        await auth_service.ensure_password_initialized()
        container = AppContainer(
            settings=settings,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
        )

        valid_token, session_info = await auth_service.login(
            client_ip="127.0.0.1",
            password="WebOtaAuth!2026",
            device_name="web-ota-test-device",
            device_type="android_apk",
        )

        # Positive: both /web/latest and /web/download accept Authorization: Bearer & Cookie
        for path in ("/api/app/web/latest", "/api/app/web/download"):
            bearer_session = await require_auth(
                _make_request(
                    "GET",
                    path,
                    headers={"Authorization": f"Bearer {valid_token}"},
                    container=container,
                )
            )
            assert bearer_session.device_name == "web-ota-test-device"

            cookie_session = await require_auth(
                _make_request(
                    "GET",
                    path,
                    cookies={settings.session_cookie_name: valid_token},
                    container=container,
                )
            )
            assert cookie_session.device_name == "web-ota-test-device"

        # Negative: unauthenticated requests MUST fail with 401
        for path in ("/api/app/web/latest", "/api/app/web/download"):
            with pytest.raises(AppError) as exc_info:
                await require_auth(_make_request("GET", path, container=container))
            assert exc_info.value.status_code == 401
            assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: ?token=<valid> MUST NEVER authenticate /web/latest or /web/download
        for path in ("/api/app/web/latest", "/api/app/web/download"):
            for method in ("GET", "HEAD"):
                with pytest.raises(AppError) as exc_info:
                    await require_auth(
                        _make_request(
                            method,
                            f"{path}?token={valid_token}",
                            container=container,
                        )
                    )
                assert exc_info.value.status_code == 401
                assert exc_info.value.code == "ERR_UNAUTHORIZED"

        # Negative: revoked token MUST fail with 401 even via Authorization: Bearer
        await auth_service.logout(session_info.token_hash)
        with pytest.raises(AppError) as exc_info:
            await require_auth(
                _make_request(
                    "GET",
                    "/api/app/web/download",
                    headers={"Authorization": f"Bearer {valid_token}"},
                    container=container,
                )
            )
        assert exc_info.value.status_code == 401
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Real FastAPI TestClient end-to-end integration tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in this environment")
def test_fastapi_app_release_positive_and_negative_flows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="ReleaseIntegration!2026",
        cookie_secure=False,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # 1) Unauthenticated requests to both /latest and /download -> 401
        for path in ("/api/app/android/latest", "/api/app/android/download"):
            unauth = client.get(path)
            assert unauth.status_code == 401
            assert unauth.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        # Login to acquire both session cookie and raw Bearer token
        login_resp = client.post(
            "/api/auth/login",
            json={
                "password": "ReleaseIntegration!2026",
                "device_name": "ota-e2e-client",
                "device_type": "android_apk",
                "issue_token": True,
            },
        )
        assert login_resp.status_code == 200
        raw_token = login_resp.json()["token"]
        bearer_headers = {"Authorization": f"Bearer {raw_token}"}

        # 2) Before any APK is published: /latest -> 200 available=False, /download -> 404
        empty_latest = client.get("/api/app/android/latest", headers=bearer_headers)
        assert empty_latest.status_code == 200
        assert empty_latest.headers.get("cache-control") == CACHE_CONTROL_PRIVATE_NO_CACHE
        assert empty_latest.json() == {"available": False, "latest": None}

        empty_dl = client.get("/api/app/android/download", headers=bearer_headers)
        assert empty_dl.status_code == 404
        assert empty_dl.json()["error"]["code"] == "ERR_APK_NOT_FOUND"
        assert empty_dl.json()["error"]["message"] == "服务端暂未发布可下载的 Android 安装包"

        # 3) Publish a valid APK release
        apk_bytes = b"PK\x03\x04tide-town-real-stream-bytes" * 512
        _, _, sha256_hex = _publish_fixture_release(
            settings,
            apk_bytes=apk_bytes,
            file_name="tide-town-v0.6.11-b11.apk",
            version_code=11,
            version_name="0.6.11",
            built_at="2026-12-08T15:43:20Z",
            changelog="支持应用内自动更新",
        )

        # Positive: /latest with Cookie works
        cookie_latest = client.get("/api/app/android/latest")
        assert cookie_latest.status_code == 200
        assert cookie_latest.headers.get("cache-control") == CACHE_CONTROL_PRIVATE_NO_CACHE
        assert cookie_latest.json() == {
            "available": True,
            "latest": {
                "platform": "android",
                "application_id": "com.rptown.app",
                "version_code": 11,
                "version_name": "0.6.11",
                "file_name": "tide-town-v0.6.11-b11.apk",
                "size_bytes": len(apk_bytes),
                "sha256": sha256_hex,
                "built_at": "2026-12-08T15:43:20Z",
                "changelog": "支持应用内自动更新",
                "download_url": "/api/app/android/download",
            },
        }

        # Positive: /download with Cookie works
        cookie_dl = client.get("/api/app/android/download")
        assert cookie_dl.status_code == 200
        assert cookie_dl.content == apk_bytes

        # Clear cookies to test pure Bearer and ?token= auth strictly
        client.cookies.clear()
        assert not client.cookies

        # Positive: /latest with Bearer works
        bearer_latest = client.get("/api/app/android/latest", headers=bearer_headers)
        assert bearer_latest.status_code == 200
        assert bearer_latest.json()["available"] is True

        # Negative: /latest?token=<valid> MUST return 401
        query_latest = client.get("/api/app/android/latest", params={"token": raw_token})
        assert query_latest.status_code == 401
        assert query_latest.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        # Positive: /download with Bearer returns exact bytes & all required headers
        dl_bearer = client.get("/api/app/android/download", headers=bearer_headers)
        assert dl_bearer.status_code == 200
        assert dl_bearer.content == apk_bytes
        assert dl_bearer.headers.get("content-type") == APK_MEDIA_TYPE
        assert (
            dl_bearer.headers.get("content-disposition")
            == 'attachment; filename="tide-town-v0.6.11-b11.apk"'
        )
        assert dl_bearer.headers.get("etag") == f'"{sha256_hex}"'
        assert dl_bearer.headers.get("x-apk-sha256") == sha256_hex
        assert dl_bearer.headers.get("x-apk-version-code") == "11"
        assert dl_bearer.headers.get("x-apk-version-name") == "0.6.11"
        assert dl_bearer.headers.get("cache-control") == CACHE_CONTROL_PRIVATE_NO_CACHE
        assert dl_bearer.headers.get("content-length") == str(len(apk_bytes))

        # Positive: /download?token=<valid> returns 200 with exact bytes & headers
        dl_query = client.get("/api/app/android/download", params={"token": raw_token})
        assert dl_query.status_code == 200
        assert dl_query.content == apk_bytes
        assert dl_query.headers.get("x-apk-sha256") == sha256_hex

        # Positive: HEAD /download?token=<valid> returns 200 with headers & empty body
        head_dl = client.head("/api/app/android/download", params={"token": raw_token})
        assert head_dl.status_code == 200
        assert head_dl.content == b""
        assert head_dl.headers.get("etag") == f'"{sha256_hex}"'
        assert head_dl.headers.get("x-apk-sha256") == sha256_hex
        assert head_dl.headers.get("content-length") == str(len(apk_bytes))

        # Positive: If-None-Match matching ETag returns 304
        not_mod = client.get(
            "/api/app/android/download",
            headers={**bearer_headers, "If-None-Match": f'"{sha256_hex}"'},
        )
        assert not_mod.status_code == 304
        assert not_mod.content == b""
        assert not_mod.headers.get("etag") == f'"{sha256_hex}"'
        assert not_mod.headers.get("cache-control") == CACHE_CONTROL_PRIVATE_NO_CACHE

        weak_not_mod = client.get(
            "/api/app/android/download",
            headers={**bearer_headers, "If-None-Match": f'W/"{sha256_hex}"'},
        )
        assert weak_not_mod.status_code == 304

        stale_etag = client.get(
            "/api/app/android/download",
            headers={**bearer_headers, "If-None-Match": f'"{"0" * 64}"'},
        )
        assert stale_etag.status_code == 200
        assert stale_etag.content == apk_bytes

        # Negative: forged token on /download -> 401
        forged_dl = client.get("/api/app/android/download", params={"token": "forged-token"})
        assert forged_dl.status_code == 401
        assert forged_dl.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        # Negative: POST /api/app/android/download?token=<valid> MUST be rejected
        post_dl = client.post("/api/app/android/download", params={"token": raw_token})
        assert post_dl.status_code in (401, 405)

        # 4) Negative security scenarios: path traversal, corrupt JSON, bad sha256, missing APK
        (settings.data_dir / "secret.apk").write_bytes(b"SENSITIVE_PARENT_FILE")

        # 4a) Path traversal ../secret.apk -> safe degrade (200 available=False / 404) + WARNING
        caplog.clear()
        _publish_fixture_release(
            settings,
            overrides={"file_name": "../secret.apk"},
            write_apk=False,
        )
        with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
            trav_latest = client.get("/api/app/android/latest", headers=bearer_headers)
            assert trav_latest.status_code == 200
            assert trav_latest.json() == {"available": False, "latest": None}

            trav_dl = client.get("/api/app/android/download", headers=bearer_headers)
            assert trav_dl.status_code == 404
            assert trav_dl.json()["error"]["code"] == "ERR_APK_NOT_FOUND"
            assert b"SENSITIVE_PARENT_FILE" not in trav_dl.content
        assert any(rec.levelno == logging.WARNING for rec in caplog.records)

        # 4b) Corrupt JSON -> safe degrade, never 500
        (settings.releases_dir / ANDROID_METADATA_FILENAME).write_text("{corrupt", encoding="utf-8")
        assert client.get("/api/app/android/latest", headers=bearer_headers).json() == {
            "available": False,
            "latest": None,
        }
        assert client.get("/api/app/android/download", headers=bearer_headers).status_code == 404

        # 4c) Invalid sha256 -> safe degrade, never 500
        _publish_fixture_release(settings, overrides={"sha256": "INVALID_HEX"})
        assert client.get("/api/app/android/latest", headers=bearer_headers).json() == {
            "available": False,
            "latest": None,
        }
        assert client.get("/api/app/android/download", headers=bearer_headers).status_code == 404

        # 4d) Missing APK file -> safe degrade, never 500
        _publish_fixture_release(settings, file_name="vanished.apk", write_apk=False)
        assert client.get("/api/app/android/latest", headers=bearer_headers).json() == {
            "available": False,
            "latest": None,
        }
        assert client.get("/api/app/android/download", headers=bearer_headers).status_code == 404


@pytest.mark.skipif(not _HAS_FASTAPI, reason="fastapi not installed in this environment")
def test_fastapi_web_bundle_ota_positive_and_negative_flows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    settings = Settings(
        data_dir=tmp_path / "data",
        admin_password="WebOtaIntegration!2026",
        cookie_secure=False,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # 1) Unauthenticated requests to both /web/latest and /web/download -> 401
        for path in ("/api/app/web/latest", "/api/app/web/download"):
            unauth = client.get(path)
            assert unauth.status_code == 401
            assert unauth.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        # Login to acquire both session cookie and raw Bearer token
        login_resp = client.post(
            "/api/auth/login",
            json={
                "password": "WebOtaIntegration!2026",
                "device_name": "web-ota-e2e-client",
                "device_type": "android_apk",
                "issue_token": True,
            },
        )
        assert login_resp.status_code == 200
        raw_token = login_resp.json()["token"]
        bearer_headers = {"Authorization": f"Bearer {raw_token}"}

        # 2) Before any Web Bundle is published: /latest -> 200 available=False (no WARNING), /download -> 404
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
            empty_latest = client.get("/api/app/web/latest", headers=bearer_headers)
            assert empty_latest.status_code == 200
            assert empty_latest.headers.get("cache-control") == CACHE_CONTROL_PRIVATE_NO_CACHE
            assert empty_latest.json() == {"available": False, "latest": None}
        assert not caplog.records

        empty_dl = client.get("/api/app/web/download", headers=bearer_headers)
        assert empty_dl.status_code == 404
        assert empty_dl.json()["error"]["code"] == "ERR_WEB_BUNDLE_NOT_FOUND"
        assert empty_dl.json()["error"]["message"] == "服务端暂未发布可下载的前端热更新包"

        # 3) Publish a valid Web Bundle alongside an Android APK release
        apk_bytes = b"PK\x03\x04android-apk-coexist" * 128
        _publish_fixture_release(settings, apk_bytes=apk_bytes)

        zip_bytes = b"PK\x03\x04tide-town-web-bundle-stream" * 512
        _, _, sha256_hex = _publish_fixture_web_bundle(
            settings,
            zip_bytes=zip_bytes,
            bundle_id="web-20261208-9b41d260",
            entry_script="index-D7z_5iRx.js",
            file_name="tide-town-web-20261208-9b41d260.zip",
            min_native_version_code=13,
            built_at="2026-12-08T14:00:00Z",
            changelog="优化聊天输入框并支持界面免重装热更新",
        )

        # Positive: Cookie auth works on /web/latest and /web/download
        cookie_latest = client.get("/api/app/web/latest")
        assert cookie_latest.status_code == 200
        assert cookie_latest.headers.get("cache-control") == CACHE_CONTROL_PRIVATE_NO_CACHE
        assert cookie_latest.json() == {
            "available": True,
            "latest": {
                "platform": "web",
                "app_version": APP_VERSION,
                "bundle_id": "web-20261208-9b41d260",
                "entry_script": "index-D7z_5iRx.js",
                "file_name": "tide-town-web-20261208-9b41d260.zip",
                "size_bytes": len(zip_bytes),
                "sha256": sha256_hex,
                "min_native_version_code": 13,
                "built_at": "2026-12-08T14:00:00Z",
                "changelog": "优化聊天输入框并支持界面免重装热更新",
                "download_url": "/api/app/web/download",
            },
        }

        cookie_dl = client.get("/api/app/web/download")
        assert cookie_dl.status_code == 200
        assert cookie_dl.content == zip_bytes

        # Clear cookies to strictly verify Bearer-only auth & ?token= rejection
        client.cookies.clear()
        assert not client.cookies

        # Negative: ?token=<valid> MUST return 401 on BOTH /web/latest and /web/download
        query_latest = client.get("/api/app/web/latest", params={"token": raw_token})
        assert query_latest.status_code == 401
        assert query_latest.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        query_dl = client.get("/api/app/web/download", params={"token": raw_token})
        assert query_dl.status_code == 401
        assert query_dl.json()["error"]["code"] == "ERR_UNAUTHORIZED"

        query_head = client.head("/api/app/web/download", params={"token": raw_token})
        assert query_head.status_code == 401

        # Positive: /web/latest with Bearer works
        bearer_latest = client.get("/api/app/web/latest", headers=bearer_headers)
        assert bearer_latest.status_code == 200
        assert bearer_latest.json()["available"] is True
        assert bearer_latest.json()["latest"]["download_url"] == "/api/app/web/download"

        # Positive: /web/download with Bearer returns exact bytes & ALL required headers
        dl_bearer = client.get("/api/app/web/download", headers=bearer_headers)
        assert dl_bearer.status_code == 200
        assert dl_bearer.content == zip_bytes
        assert dl_bearer.headers.get("content-type") == WEB_BUNDLE_MEDIA_TYPE
        assert (
            dl_bearer.headers.get("content-disposition")
            == 'attachment; filename="tide-town-web-20261208-9b41d260.zip"'
        )
        assert dl_bearer.headers.get("etag") == f'"{sha256_hex}"'
        assert dl_bearer.headers.get("x-bundle-sha256") == sha256_hex
        assert dl_bearer.headers.get("x-bundle-id") == "web-20261208-9b41d260"
        assert dl_bearer.headers.get("x-entry-script") == "index-D7z_5iRx.js"
        assert dl_bearer.headers.get("cache-control") == CACHE_CONTROL_PRIVATE_NO_CACHE
        assert dl_bearer.headers.get("content-length") == str(len(zip_bytes))

        # Positive: HEAD /web/download with Bearer returns 200 with headers & empty body
        head_dl = client.head("/api/app/web/download", headers=bearer_headers)
        assert head_dl.status_code == 200
        assert head_dl.content == b""
        assert head_dl.headers.get("etag") == f'"{sha256_hex}"'
        assert head_dl.headers.get("x-bundle-sha256") == sha256_hex
        assert head_dl.headers.get("x-bundle-id") == "web-20261208-9b41d260"
        assert head_dl.headers.get("x-entry-script") == "index-D7z_5iRx.js"
        assert head_dl.headers.get("content-length") == str(len(zip_bytes))

        # Positive: If-None-Match matching ETag (strong & weak) returns 304; stale returns 200
        not_mod = client.get(
            "/api/app/web/download",
            headers={**bearer_headers, "If-None-Match": f'"{sha256_hex}"'},
        )
        assert not_mod.status_code == 304
        assert not_mod.content == b""
        assert not_mod.headers.get("etag") == f'"{sha256_hex}"'
        assert not_mod.headers.get("x-bundle-sha256") == sha256_hex
        assert not_mod.headers.get("x-bundle-id") == "web-20261208-9b41d260"
        assert not_mod.headers.get("x-entry-script") == "index-D7z_5iRx.js"
        assert not_mod.headers.get("cache-control") == CACHE_CONTROL_PRIVATE_NO_CACHE

        weak_not_mod = client.get(
            "/api/app/web/download",
            headers={**bearer_headers, "If-None-Match": f'W/"{sha256_hex}"'},
        )
        assert weak_not_mod.status_code == 304

        stale_etag = client.get(
            "/api/app/web/download",
            headers={**bearer_headers, "If-None-Match": f'"{"0" * 64}"'},
        )
        assert stale_etag.status_code == 200
        assert stale_etag.content == zip_bytes

        # Positive: existing Android APK endpoints remain unaffected on shared router
        android_latest = client.get("/api/app/android/latest", headers=bearer_headers)
        assert android_latest.status_code == 200
        assert android_latest.json()["available"] is True
        android_dl = client.get("/api/app/android/download", headers=bearer_headers)
        assert android_dl.status_code == 200
        assert android_dl.content == apk_bytes

        # 4) Negative security scenarios: path traversal, symlink escape, bad JSON/entry_script/sha256, missing ZIP
        (settings.data_dir / "evil.zip").write_bytes(b"SENSITIVE_PARENT_ZIP_FILE")

        # 4a) Path traversal ../evil.zip -> safe degrade + WARNING, never leak parent file
        caplog.clear()
        _publish_fixture_web_bundle(
            settings,
            overrides={"file_name": "../evil.zip"},
            write_zip=False,
        )
        with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
            trav_latest = client.get("/api/app/web/latest", headers=bearer_headers)
            assert trav_latest.status_code == 200
            assert trav_latest.json() == {"available": False, "latest": None}

            trav_dl = client.get("/api/app/web/download", headers=bearer_headers)
            assert trav_dl.status_code == 404
            assert trav_dl.json()["error"]["code"] == "ERR_WEB_BUNDLE_NOT_FOUND"
            assert b"SENSITIVE_PARENT_ZIP_FILE" not in trav_dl.content
        assert any(rec.levelno == logging.WARNING for rec in caplog.records)

        # 4b) Symlink escape -> safe degrade + WARNING, never leak outside file
        outside_secret = b"SENSITIVE_SYMLINK_ZIP_FILE"
        outside_zip = settings.data_dir / "outside-http-secret.zip"
        outside_zip.write_bytes(outside_secret)
        link_zip = settings.releases_dir / "escaped-http.zip"
        try:
            link_zip.symlink_to(outside_zip)
        except (OSError, NotImplementedError):
            link_zip = None
        if link_zip is not None:
            caplog.clear()
            _publish_fixture_web_bundle(
                settings,
                zip_bytes=outside_secret,
                file_name="escaped-http.zip",
                write_zip=False,
            )
            with caplog.at_level(logging.WARNING, logger="app.api.app_release"):
                sym_latest = client.get("/api/app/web/latest", headers=bearer_headers)
                assert sym_latest.status_code == 200
                assert sym_latest.json() == {"available": False, "latest": None}
                sym_dl = client.get("/api/app/web/download", headers=bearer_headers)
                assert sym_dl.status_code == 404
                assert sym_dl.json()["error"]["code"] == "ERR_WEB_BUNDLE_NOT_FOUND"
                assert outside_secret not in sym_dl.content
            assert any(rec.levelno == logging.WARNING for rec in caplog.records)

        # 4c) Corrupt JSON -> safe degrade, never 500
        (settings.releases_dir / WEB_METADATA_FILENAME).write_text("{corrupt", encoding="utf-8")
        assert client.get("/api/app/web/latest", headers=bearer_headers).json() == {
            "available": False,
            "latest": None,
        }
        assert client.get("/api/app/web/download", headers=bearer_headers).status_code == 404

        # 4d) Invalid entry_script -> safe degrade, never 500
        _publish_fixture_web_bundle(settings, overrides={"entry_script": "../evil.js"})
        assert client.get("/api/app/web/latest", headers=bearer_headers).json() == {
            "available": False,
            "latest": None,
        }
        assert client.get("/api/app/web/download", headers=bearer_headers).status_code == 404

        # 4e) Invalid sha256 -> safe degrade, never 500
        _publish_fixture_web_bundle(settings, overrides={"sha256": "INVALID_HEX"})
        assert client.get("/api/app/web/latest", headers=bearer_headers).json() == {
            "available": False,
            "latest": None,
        }
        assert client.get("/api/app/web/download", headers=bearer_headers).status_code == 404

        # 4f) Missing ZIP file -> safe degrade, never 500
        _publish_fixture_web_bundle(settings, file_name="vanished.zip", write_zip=False)
        assert client.get("/api/app/web/latest", headers=bearer_headers).json() == {
            "available": False,
            "latest": None,
        }
        assert client.get("/api/app/web/download", headers=bearer_headers).status_code == 404
