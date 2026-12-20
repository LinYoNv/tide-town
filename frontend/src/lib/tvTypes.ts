/**
 * Frozen frontend TypeScript contracts matching `backend/app/tv/models.py`.
 */

export type TvSourceKind = 'bilibili' | 'douyin' | 'local' | 'direct_url' | 'screen_share';

export type TvPlaybackMode =
  | 'proxy_video'
  | 'direct_video'
  | 'local_blob'
  | 'bilibili_iframe'
  | 'screen_share'
  | 'metadata_only';

export type TvUnderstandingLevel =
  | 'vision_and_text'
  | 'vision_live'
  | 'text_only'
  | 'metadata_only'
  | 'unavailable';

export type TvDigestStatus = 'idle' | 'analyzing' | 'ready' | 'degraded' | 'failed';

export interface TvMobileCompanionConfig {
  allowed_packages: string[];
  floating_bubble_enabled: boolean;
  capture_interval_sec: number;
  dwell_debounce_sec: number;
  internal_audio_enabled: boolean;
}

export interface TvConfig {
  enabled: boolean;
  room_id_by_world: Record<string, string>;
  vision_provider_id: string | null;
  vision_provider_key_id: string | null;
  vision_model_id: string | null;
  auto_comment_enabled: boolean;
  auto_comment_cooldown_sec: number;
  auto_comment_max_speakers: number;
  attach_live_frame_to_chat: boolean;
  local_capture_interval_sec: number;
  stt_enabled: boolean;
  stt_provider_id: string | null;
  stt_provider_key_id: string | null;
  stt_model_id: string | null;
  auto_browse_share_enabled: boolean;
  auto_browse_daily_limit_per_char: number;
  auto_browse_probability: number;
  mobile_companion: TvMobileCompanionConfig;
}

export interface TvConfigResponse {
  config: TvConfig;
  active_world_id: string;
  active_room_id: string | null;
  active_room_valid: boolean;
  active_room_label: string | null;
  missing_room_warning: string | null;
}

export interface TvConfigUpdatePayload {
  enabled?: boolean;
  room_id_by_world?: Record<string, string>;
  active_world_room_id?: string | null;
  vision_provider_id?: string | null;
  vision_provider_key_id?: string | null;
  vision_model_id?: string | null;
  auto_comment_enabled?: boolean;
  auto_comment_cooldown_sec?: number;
  auto_comment_max_speakers?: number;
  attach_live_frame_to_chat?: boolean;
  local_capture_interval_sec?: number;
  stt_enabled?: boolean;
  stt_provider_id?: string | null;
  stt_provider_key_id?: string | null;
  stt_model_id?: string | null;
  auto_browse_share_enabled?: boolean;
  auto_browse_daily_limit_per_char?: number;
  auto_browse_probability?: number;
  mobile_companion?: TvMobileCompanionConfig;
}

export interface TvMediaItem {
  item_id: string;
  source_kind: TvSourceKind;
  source_url: string;
  external_id: string;
  title: string;
  author: string;
  description: string;
  duration_sec: number;
  cover_url: string | null;
  playback_mode: TvPlaybackMode;
  playback_url: string | null;
  iframe_url: string | null;
  understanding_level: TvUnderstandingLevel;
  digest_status: TvDigestStatus;
  degradation_reason: string | null;
  added_at: string;
}

export interface TvRoomSession {
  world_id: string;
  room_id: string;
  is_open: boolean;
  is_playing: boolean;
  current_time_sec: number;
  duration_sec: number;
  auto_comment_enabled: boolean;
  current_item: TvMediaItem | null;
  queue: TvMediaItem[];
  digest_summary: string;
  understanding_level: TvUnderstandingLevel;
  digest_status: TvDigestStatus;
  degradation_reason: string | null;
  live_source_app: string | null;
  has_live_frame: boolean;
  last_react_at: string | null;
  updated_at: string;
}

export interface TvLoadPayload {
  room_id: string;
  world_id?: string | null;
  source_kind?: TvSourceKind | null;
  url?: string;
  title?: string;
  duration_sec?: number;
  subtitle_text?: string | null;
  enqueue_only?: boolean;
  app_label?: string | null;
}

export interface TvSyncPayload {
  room_id: string;
  world_id?: string | null;
  current_time_sec: number;
  duration_sec?: number | null;
  is_playing: boolean;
  subtitle_excerpt?: string | null;
  auto_comment_override?: boolean | null;
  user_typing?: boolean;
}

export interface TvLiveFramePayload {
  room_id: string;
  world_id?: string | null;
  image_data_uri: string;
  current_time_sec?: number;
  source_mode?: 'local' | 'screen_share' | 'direct_url' | 'android_screen';
  app_label?: string | null;
  subtitle_excerpt?: string | null;
  request_react?: boolean;
}

export interface TvLiveAudioPayload {
  room_id: string;
  world_id?: string | null;
  audio_base64: string;
  mime_type?: string;
  current_time_sec?: number;
  duration_sec?: number;
  source_mode?: 'screen_share' | 'android_audio' | 'local';
  app_label?: string | null;
}

export interface TvReactPayload {
  room_id: string;
  world_id?: string | null;
  current_time_sec?: number | null;
  note?: string;
  image_data_uri?: string | null;
  subtitle_excerpt?: string | null;
}

export interface TvSttResult {
  status: 'ok' | 'unavailable' | 'empty' | 'error';
  text: string;
  reason?: string | null;
  provider_id?: string | null;
  model_id?: string | null;
}

export interface TvReactResponse {
  status: 'triggered' | 'skipped';
  reason?: string | null;
  session: TvRoomSession;
  speakers?: string[];
}
