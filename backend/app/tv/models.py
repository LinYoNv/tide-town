"""Frozen shared contracts for the Tide Town optional TV extension (Phase 1 & Phase 2)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

TV_CONFIG_KEY = "tv_config"
TV_STATE_UPDATED_EVENT = "tv.state_updated"

# Canonical TV domain error codes
ERR_TV_DISABLED = "ERR_TV_DISABLED"
ERR_TV_WRONG_ROOM = "ERR_TV_WRONG_ROOM"
ERR_TV_ROOM_NOT_FOUND = "ERR_TV_ROOM_NOT_FOUND"
ERR_TV_SSRF_BLOCKED = "ERR_TV_SSRF_BLOCKED"
ERR_TV_UNSUPPORTED_SOURCE = "ERR_TV_UNSUPPORTED_SOURCE"
ERR_TV_PARSE_FAILED = "ERR_TV_PARSE_FAILED"
ERR_TV_MEDIA_TOKEN_INVALID = "ERR_TV_MEDIA_TOKEN_INVALID"
ERR_TV_STREAM_LIMIT = "ERR_TV_STREAM_LIMIT"
ERR_TV_PAYLOAD_TOO_LARGE = "ERR_TV_PAYLOAD_TOO_LARGE"
ERR_TV_NO_AWAKE_RESIDENTS = "ERR_TV_NO_AWAKE_RESIDENTS"

TvSourceKind = Literal["bilibili", "douyin", "local", "direct_url", "screen_share"]
PlaybackMode = Literal[
    "proxy_video",
    "direct_video",
    "local_blob",
    "bilibili_iframe",
    "screen_share",
    "metadata_only",
]
UnderstandingLevel = Literal[
    "vision_and_text",
    "vision_live",
    "text_only",
    "metadata_only",
    "unavailable",
]
DigestStatus = Literal["idle", "analyzing", "ready", "degraded", "failed"]
TimelineCueKind = Literal["scene", "subtitle", "danmaku", "audio", "live"]


def make_tv_room_key(world_id: str, room_id: str) -> tuple[str, str]:
    """Canonical composite key isolating TV sessions/caches/timers per (world_id, room_id)."""
    return (str(world_id or "").strip() or "tide_town", str(room_id or "").strip())


class TvMobileCompanionConfig(BaseModel):
    """Reserved & persisted Phase 2 Android APK mobile screen-watch preferences."""

    allowed_packages: list[str] = Field(
        default_factory=lambda: [
            "com.ss.android.ugc.aweme",
            "tv.danmaku.bili",
            "com.xingin.xhs",
        ]
    )
    floating_bubble_enabled: bool = True
    capture_interval_sec: int = Field(default=4, ge=2, le=30)
    dwell_debounce_sec: int = Field(default=4, ge=1, le=15)
    internal_audio_enabled: bool = False

    @field_validator("allowed_packages", mode="before")
    @classmethod
    def _clean_packages(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            return ["com.ss.android.ugc.aweme", "tv.danmaku.bili", "com.xingin.xhs"]
        out: list[str] = []
        seen: set[str] = set()
        for raw in value:
            pkg = str(raw or "").strip()
            if pkg and len(pkg) <= 128 and pkg not in seen:
                seen.add(pkg)
                out.append(pkg)
        return out[:30]


class TvConfig(BaseModel):
    """Persisted TV extension configuration stored in system_config['tv_config']."""

    enabled: bool = False
    room_id_by_world: dict[str, str] = Field(default_factory=lambda: {"tide_town": "home_living"})
    vision_provider_id: str | None = None
    vision_provider_key_id: str | None = None
    vision_model_id: str | None = None
    auto_comment_enabled: bool = False
    auto_comment_cooldown_sec: int = Field(default=60, ge=20, le=300)
    auto_comment_max_speakers: int = Field(default=1, ge=1, le=3)
    auto_browse_share_enabled: bool = True
    auto_browse_daily_limit_per_char: int = Field(default=2, ge=1, le=5)
    auto_browse_probability: float = Field(default=0.35, ge=0.05, le=1.0)
    attach_live_frame_to_chat: bool = False
    local_capture_interval_sec: int = Field(default=8, ge=3, le=60)
    stt_enabled: bool = False
    stt_provider_id: str | None = None
    stt_provider_key_id: str | None = None
    stt_model_id: str | None = None
    mobile_companion: TvMobileCompanionConfig = Field(default_factory=TvMobileCompanionConfig)

    @field_validator("room_id_by_world", mode="before")
    @classmethod
    def _clean_room_map(cls, value: Any) -> dict[str, str]:
        if not isinstance(value, dict):
            return {"tide_town": "home_living"}
        out: dict[str, str] = {}
        for k, v in value.items():
            wk = str(k or "").strip()
            rv = str(v or "").strip()
            if wk and rv:
                out[wk] = rv
        return out

    @field_validator(
        "vision_provider_id",
        "vision_provider_key_id",
        "vision_model_id",
        "stt_provider_id",
        "stt_provider_key_id",
        "stt_model_id",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None


DEFAULT_TV_CONFIG: dict[str, Any] = TvConfig().model_dump()


class TvConfigResponse(BaseModel):
    config: TvConfig
    active_world_id: str
    active_room_id: str | None = None
    active_room_valid: bool = False
    active_room_label: str | None = None
    missing_room_warning: str | None = None


class TvConfigUpdateRequest(BaseModel):
    enabled: bool | None = None
    room_id_by_world: dict[str, str] | None = None
    active_world_room_id: str | None = None
    vision_provider_id: str | None = None
    vision_provider_key_id: str | None = None
    vision_model_id: str | None = None
    auto_comment_enabled: bool | None = None
    auto_comment_cooldown_sec: int | None = Field(default=None, ge=20, le=300)
    auto_comment_max_speakers: int | None = Field(default=None, ge=1, le=3)
    auto_browse_share_enabled: bool | None = None
    auto_browse_daily_limit_per_char: int | None = Field(default=None, ge=1, le=5)
    auto_browse_probability: float | None = Field(default=None, ge=0.05, le=1.0)
    attach_live_frame_to_chat: bool | None = None
    local_capture_interval_sec: int | None = Field(default=None, ge=3, le=60)
    stt_enabled: bool | None = None
    stt_provider_id: str | None = None
    stt_provider_key_id: str | None = None
    stt_model_id: str | None = None
    mobile_companion: TvMobileCompanionConfig | None = None


class TimelineCue(BaseModel):
    at_sec: float = Field(default=0.0, ge=0.0)
    text: str
    kind: TimelineCueKind = "scene"


class DanmakuPeak(BaseModel):
    start_sec: float = Field(default=0.0, ge=0.0)
    end_sec: float = Field(default=0.0, ge=0.0)
    count: int = Field(default=0, ge=0)
    highlights: list[str] = Field(default_factory=list)


class VideoDigest(BaseModel):
    summary: str = ""
    visual_highlights: list[str] = Field(default_factory=list)
    spoken_points: list[str] = Field(default_factory=list)
    timeline: list[TimelineCue] = Field(default_factory=list)
    danmaku_peaks: list[DanmakuPeak] = Field(default_factory=list)
    danmaku_summary: str = ""
    subtitle_cues: list[TimelineCue] = Field(default_factory=list)
    recent_live_notes: list[TimelineCue] = Field(default_factory=list)
    recent_audio_notes: list[TimelineCue] = Field(default_factory=list)
    understanding_level: UnderstandingLevel = "metadata_only"
    degradation_reason: str | None = None
    cacheable: bool = True
    updated_at: str = ""


class TvMediaItem(BaseModel):
    item_id: str
    source_kind: TvSourceKind
    source_url: str = ""
    external_id: str = ""
    title: str
    author: str = ""
    description: str = ""
    duration_sec: float = Field(default=0.0, ge=0.0)
    cover_url: str | None = None
    playback_mode: PlaybackMode = "metadata_only"
    playback_url: str | None = None
    iframe_url: str | None = None
    understanding_level: UnderstandingLevel = "metadata_only"
    digest_status: DigestStatus = "idle"
    degradation_reason: str | None = None
    added_at: str = ""


class TvRoomSessionPublic(BaseModel):
    """Canonical session snapshot returned by REST and broadcast over WS `tv.state_updated`."""

    world_id: str
    room_id: str
    is_open: bool = False
    is_playing: bool = False
    current_time_sec: float = 0.0
    duration_sec: float = 0.0
    auto_comment_enabled: bool = False
    current_item: TvMediaItem | None = None
    queue: list[TvMediaItem] = Field(default_factory=list)
    digest_summary: str = ""
    understanding_level: UnderstandingLevel = "unavailable"
    digest_status: DigestStatus = "idle"
    degradation_reason: str | None = None
    live_source_app: str | None = None
    has_live_frame: bool = False
    last_react_at: str | None = None
    updated_at: str = ""


class TvRoomTargetRequest(BaseModel):
    room_id: str
    world_id: str | None = None


class TvLoadRequest(BaseModel):
    room_id: str
    world_id: str | None = None
    source_kind: TvSourceKind | None = None
    url: str = ""
    title: str = ""
    duration_sec: float = Field(default=0.0, ge=0.0)
    subtitle_text: str | None = None
    enqueue_only: bool = False
    app_label: str | None = None


class TvSyncRequest(BaseModel):
    room_id: str
    world_id: str | None = None
    current_time_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: float | None = Field(default=None, ge=0.0)
    is_playing: bool = True
    subtitle_excerpt: str | None = None
    auto_comment_override: bool | None = None
    user_typing: bool = False


class TvLiveFrameRequest(BaseModel):
    room_id: str
    world_id: str | None = None
    image_data_uri: str
    current_time_sec: float = Field(default=0.0, ge=0.0)
    source_mode: Literal["local", "screen_share", "direct_url", "android_screen"] = "local"
    app_label: str | None = None
    subtitle_excerpt: str | None = None
    request_react: bool = False


class TvLiveAudioRequest(BaseModel):
    room_id: str
    world_id: str | None = None
    audio_base64: str
    mime_type: str = "audio/webm"
    current_time_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    source_mode: Literal["screen_share", "android_audio", "local"] = "screen_share"
    app_label: str | None = None


class TvReactRequest(BaseModel):
    room_id: str
    world_id: str | None = None
    current_time_sec: float | None = Field(default=None, ge=0.0)
    note: str = ""
    image_data_uri: str | None = None
    subtitle_excerpt: str | None = None


class TvSttResult(BaseModel):
    status: Literal["ok", "unavailable", "empty", "error"]
    text: str = ""
    reason: str | None = None
    provider_id: str | None = None
    model_id: str | None = None


class TvDiscoveredVideo(BaseModel):
    """Sanitized candidate video fetched from Bilibili's login-free discovery feeds."""

    platform: Literal["bilibili"] = "bilibili"
    bvid: str
    source_url: str
    title: str
    author: str
    duration_sec: int = Field(default=0, ge=0)
    cover_url: str | None = None
    tname: str = ""
    desc: str = ""
    rcmd_reason: str = ""
    view_count: int = Field(default=0, ge=0)


class TvShareMetadata(BaseModel):
    """Frozen v1.2.0 contract 1.2 schema for `timeline_messages.metadata.tv_share`."""

    platform: Literal["bilibili"] = "bilibili"
    bvid: str
    source_url: str
    title: str
    author: str
    duration_sec: int = Field(default=0, ge=0)
    cover_url: str | None = None
    cover_proxy_url: str | None = None
    tname: str = ""
    tv_room_id: str
    tv_room_name: str = ""
    world_id: str
    shared_by_char_id: str
    shared_at: str

    def to_persisted_dict(self) -> dict[str, Any]:
        """Serialize for DB `metadata_json` persistence, strictly omitting ephemeral `cover_proxy_url`."""
        data = self.model_dump()
        data.pop("cover_proxy_url", None)
        return data


class TvSharePickResult(BaseModel):
    """Outcome of `TvDiscoverService.pick_and_draft_share(...)`."""

    picked: bool = False
    video: TvDiscoveredVideo | None = None
    share_message: str = ""
    reason: str = ""
    metadata: dict[str, Any] | None = None
    trace_id: str | None = None
    skipped_reason: str | None = None
