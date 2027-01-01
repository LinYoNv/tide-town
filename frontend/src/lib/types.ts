export type ProviderProtocol =
  | 'openai_chat'
  | 'openai_responses'
  | 'gemini_native'
  | 'openai_embeddings'
  | 'openai_rerank'
  | 'decision_systemone'
  | 'decision_gemini';

export type ModelPurpose =
  | 'chat_main'
  | 'utility_default'
  | 'decision_default'
  | 'air_judge_a'
  | 'air_judge_b'
  | 'schedule_planner'
  | 'schedule_revisor'
  | 'memory_summarizer'
  | 'embedding'
  | 'rerank'
  | 'persona_judge'
  | 'backstage'
  | 'chat_image_prompt'
  | 'chat_assist';

export type ChatAssistPromptPreset =
  | 'auto'
  | 'immersive_rp'
  | 'casual_daily'
  | 'concise_short'
  | 'custom';

export interface ChatAssistRequest {
  room_key: string;
  draft?: string;
  reply_to_message_id?: number | null;
  preset_override?: ChatAssistPromptPreset | null;
}

export interface ChatAssistResponse {
  text: string;
  mode: 'compose' | 'expand';
  preset: ChatAssistPromptPreset | string;
  purpose?: string;
  model?: string | null;
}

export type ChatChannel = 'in_person' | 'phone' | 'backstage';

export type PromptSection = 'static_prefix' | 'history' | 'dynamic_tail';

export interface ApiErrorBody {
  code: string;
  message: string;
  detail?: unknown;
}

export interface AuthMeResponse {
  authenticated: boolean;
  session_id?: string;
  device_name?: string;
  device_type?: string;
  expires_at?: string;
  is_default_password?: boolean;
}

export interface AuthSessionItem {
  id: string;
  device_name: string;
  device_type: string;
  created_at: string;
  last_seen_at: string;
  expires_at: string;
  is_current: boolean;
}

export interface AuthSessionsResponse {
  sessions: AuthSessionItem[];
  total: number;
}

export interface ChangePasswordPayload {
  old_password: string;
  new_password: string;
  revoke_other_sessions?: boolean;
}

export interface ChangePasswordResponse {
  ok: boolean;
  revoked_sessions_count: number;
  is_default_password: boolean;
}

export type WorldScope = 'active' | 'all';

export interface LoginRequest {
  password: string;
  device_name?: string;
  device_type?: 'web' | 'android_apk' | string;
  issue_token?: boolean;
}

export interface LoginResponse {
  authenticated?: boolean;
  ok?: boolean;
  token?: string;
  expires_at?: string;
}

export interface UserPersona {
  name: string;
  description: string;
  appearance_tags?: string;
  ref_image_asset_id?: string | null;
  ref_image_etag?: string | null;
  ref_image_url?: string | null;
}

export interface UserRefImageUploadOptions {
  extractTags?: boolean;
  overwriteTags?: boolean;
}

export interface UserRefImageMutationResponse {
  user_persona: UserPersona;
  extracted_tags: string | null;
  extract_error: string | null;
}

export interface UserRefImageDeleteResponse {
  user_persona: UserPersona;
}

export type MultiCharReplyMode = 'parallel' | 'serial';

export type AirFollowupMode = 'judge' | 'rule';

export interface ImportantDateItem {
  id?: string;
  title: string;
  name?: string;
  month: number;
  day: number;
  is_lunar: boolean;
  calendar?: 'solar' | 'lunar';
  note?: string;
}

export type HolidayOverrideValue =
  | 'workday'
  | 'weekend'
  | 'holiday'
  | { day_type: 'workday' | 'weekend' | 'holiday' | string; name?: string }
  | string[];

export interface SystemConfig {
  system_timezone: string;
  user_persona: UserPersona;
  town_world_prompt: string;
  user_room_id: string | null;
  history_max_turns: number;
  history_max_chars: number;
  vision_recent_turns: number;
  context_bridge_summary_enabled?: boolean;
  context_max_input_tokens?: number;
  phone_debounce_enabled: boolean;
  phone_debounce_ms: number;
  phone_casual_mode?: boolean;
  aether_filter_english_cot: boolean;
  sleep_gate_enabled?: boolean;
  multi_char_reply_mode?: MultiCharReplyMode;
  air_max_bot_chain?: number;
  air_allow_banter?: boolean;
  air_followup_mode?: AirFollowupMode;
  important_dates?: ImportantDateItem[];
  holiday_overrides?: Record<string, HolidayOverrideValue>;
  chat_assist_prompt_preset?: ChatAssistPromptPreset;
  chat_assist_custom_prompt?: string;
  trace_max_rows: number;
  trace_max_bytes: number;
}

export type SystemConfigPatch = Partial<SystemConfig>;

export interface Room {
  id: string;
  place_id: string;
  floor_id?: string;
  name: string;
  description: string;
  room_role?: RoomRole;
  auto_schedule_excluded?: boolean;
  room_x?: number;
  room_y?: number;
  bg_image_url?: string | null;
  bg_prompt?: string;
  icon?: string | null;
  sort_order?: number;
  enabled?: boolean;
}

export type TownRoom = Room;

export interface TownPlace {
  id: string;
  world_id?: string;
  name: string;
  description: string;
  category: string;
  map_x?: number;
  map_y?: number;
  cover_image_url?: string | null;
  cover_prompt?: string;
  icon?: string | null;
  sort_order?: number;
  enabled?: boolean;
  floors?: PlaceFloor[];
  rooms: Room[];
}

export type Place = TownPlace;

export interface PlacesResponse {
  world_id?: string;
  user_room_id: string | null;
  places: TownPlace[];
}

export interface ProviderKeyGroup {
  id: string;
  provider_id: string;
  name: string;
  has_api_key: boolean;
  api_key_masked: string | null;
  models: string[];
  enabled: boolean;
  sort_order: number;
  created_at?: string;
  updated_at?: string;
}

export interface ProviderKeyGroupCreatePayload {
  id?: string;
  name: string;
  api_key?: string;
  models?: string[];
  sort_order?: number;
  enabled?: boolean;
}

export interface ProviderKeyGroupUpdatePayload {
  name?: string;
  api_key?: string;
  clear_api_key?: boolean;
  models?: string[];
  sort_order?: number;
  enabled?: boolean;
}

export interface Provider {
  id: string;
  name: string;
  protocol: ProviderProtocol;
  base_url: string;
  is_aether_tunnel: boolean;
  extra_headers: Record<string, string>;
  models: string[];
  key_groups?: ProviderKeyGroup[];
  enabled: boolean;
  has_key: boolean;
  key_hint: string | null;
  effective_decision_protocol?: string | null;
  created_at?: string;
  updated_at?: string;
}

export interface ProviderKeyGroupMutationResponse {
  key_group: ProviderKeyGroup;
  provider: Provider;
}

export interface ProviderKeyGroupDeleteResponse {
  ok: boolean;
  deleted_id: string;
  provider_id: string;
  provider: Provider;
}

export interface ProviderUpsertPayload {
  id?: string;
  name: string;
  protocol: ProviderProtocol;
  base_url: string;
  is_aether_tunnel: boolean;
  extra_headers?: Record<string, string>;
  models?: string[];
  key_groups?: ProviderKeyGroupCreatePayload[];
  enabled: boolean;
  api_key?: string;
  clear_api_key?: boolean;
}

export interface ProviderProbeResponse {
  ok: boolean;
  models: string[];
  health?: Record<string, unknown> | null;
  error?: string | ApiErrorBody | null;
}

export interface ModelRoute {
  purpose: ModelPurpose;
  provider_id: string | null;
  provider_key_id?: string | null;
  provider_key_name?: string | null;
  model_id: string | null;
  fallback_provider_id?: string | null;
  fallback_provider_key_id?: string | null;
  fallback_model_id?: string | null;
  fallback_provider_name?: string | null;
  fallback_provider_key_label?: string | null;
  effective_decision_protocol?: string | null;
  resolved_from_purpose?: string | null;
  inherited?: boolean;
  params?: Record<string, unknown>;
  updated_at?: string;
}

export type ModelRouteTestPurpose =
  | 'embedding'
  | 'rerank'
  | 'decision_default'
  | 'air_judge_a'
  | 'air_judge_b';

export interface ModelRouteTestPayload {
  provider_id?: string | null;
  provider_key_id?: string | null;
  model_id?: string | null;
}

export interface ModelRouteTestResult {
  ok: boolean;
  purpose: ModelRouteTestPurpose;
  provider_id?: string | null;
  model_id?: string | null;
  protocol?: ProviderProtocol | string | null;
  endpoint_url?: string | null;
  dimensions?: number | null;
  top_score?: number | null;
  scored_count?: number | null;
  reply_preview?: string | null;
  latency_ms?: number | null;
  status_code?: number | null;
  message?: string | null;
  error?: string | null;
  provider_enabled?: boolean | null;
  warning?: string | null;
  resolved_from_purpose?: string | null;
  inherited?: boolean;
}

export type ProviderModelTestMode = 'auto' | 'chat' | 'embedding' | 'rerank' | 'decision';

/** Body of `POST /api/providers/{id}/test-model`. */
export interface ProviderModelTestPayload {
  model_id: string;
  key_id?: string | null;
  test_mode?: ProviderModelTestMode;
}

/** Structured, never-throwing result of `POST /api/providers/{id}/test-model`. */
export interface ProviderModelTestResult {
  ok: boolean;
  mode: 'chat' | 'embedding' | 'rerank' | 'decision';
  provider_id: string | null;
  key_id: string | null;
  model_id: string | null;
  protocol?: ProviderProtocol | string | null;
  endpoint_url: string | null;
  latency_ms: number | null;
  status_code: number | null;
  dimensions: number | null;
  top_score: number | null;
  scored_count: number | null;
  reply_preview: string | null;
  message: string | null;
  error: string | null;
  provider_enabled?: boolean | null;
  warning?: string | null;
}

export interface CharacterDefaultRoutine {
  bedroom_room_id?: string | null;
  wake_hour?: number | null;
  sleep_hour?: number | null;
  favorite_rooms?: string[];
  default_outfit?: string | null;
  [key: string]: unknown;
}

export interface CharacterTtsConfig {
  speed?: number;
  volume?: number;
  model_id?: string;
  format?: string;
  [key: string]: unknown;
}

export interface TransitWaypoint {
  scope: 'floor' | 'town';
  place_id: string;
  floor_id?: string | null;
  from_x: number;
  from_y: number;
  to_x: number;
  to_y: number;
  t_start: number; // 0..1
  t_end: number;   // 0..1
}

export type TransitPhase = 'dressing' | 'walking';

export interface CharacterTransit {
  walk_id: string;
  character_id: string;
  character_name: string;
  from_room_id: string;
  from_room_name: string;
  from_place_id: string;
  from_place_name: string;
  from_floor_id: string;
  to_room_id: string;
  to_room_name: string;
  to_place_id: string;
  to_place_name: string;
  to_floor_id: string;
  started_at: string;
  arrive_at: string;
  duration_ms: number;
  server_now?: string;
  elapsed_ms?: number;
  remaining_ms?: number;
  phase?: TransitPhase;
  dress_duration_ms?: number;
  dress_ends_at?: string | null;
  dress_remaining_ms?: number;
  dress_reason?: string;
  dress_label?: string;
  walk_duration_ms?: number;
  timeline_revision?: number;
  transit_seq?: number;
  owner_token?: string;
  transit_instance_id?: string;
  hops: number;
  source?: string;
  waypoints: TransitWaypoint[];
}

export interface Character {
  id: string;
  name: string;
  aliases: string[];
  avatar_url: string | null;
  ref_image_asset_id?: string | null;
  ref_image_etag?: string | null;
  ref_image_url?: string | null;
  appearance_tags?: string;
  short_bio: string;
  persona_text: string;
  default_routine?: CharacterDefaultRoutine;
  tts_provider?: string | null;
  tts_voice_id?: string | null;
  tts_config?: CharacterTtsConfig | null;
  room_id: string | null;
  room_name: string | null;
  place_id: string | null;
  place_name: string | null;
  activity_text: string;
  sleep_state?: SleepState | string;
  mood_whisper?: string | null;
  current_outfit?: CurrentOutfit | null;
  transit?: CharacterTransit | null;
  same_room_as_user: boolean;
  enabled: boolean;
  sort_order?: number;
}

export interface CharacterUpsertPayload {
  id?: string;
  name: string;
  aliases: string[];
  avatar_url?: string | null;
  appearance_tags?: string;
  short_bio: string;
  persona_text: string;
  default_routine?: CharacterDefaultRoutine;
  tts_provider?: string;
  tts_voice_id?: string | null;
  tts_config?: CharacterTtsConfig | null;
  room_id?: string | null;
  activity_text?: string;
  sort_order?: number;
  enabled: boolean;
}

export interface CharacterRefImageOptions {
  set_as_avatar?: boolean;
  extract_tags?: boolean;
  overwrite_tags?: boolean;
}

export interface GenerateCharacterRefImagePayload extends CharacterRefImageOptions {
  backend_override?: string | null;
  extra_prompt?: string;
}

export interface GenerateCharacterRefImageResponse {
  character: Character;
  generated_image_id: string;
  backend_used: string;
  prompt_used: string;
}

export type ChatImageMode = 'scene' | 'selfie';

export type CharReferenceMode = 'bare_b64' | 'data_uri' | 'degraded_t2i' | 'none';

export interface CharReferenceStatusFields {
  char_reference_used?: boolean | null;
  char_reference_degraded?: boolean;
  char_reference_mode?: CharReferenceMode | string | null;
  char_reference_degrade_reason?: string | null;
}

export interface ChatAttachment extends CharReferenceStatusFields {
  id: string;
  path?: string;
  mime: string;
  bytes: number;
  sha256?: string;
  filename?: string;
  url: string;
  width?: number;
  height?: number;
  source?: string;
  mode?: ChatImageMode | string;
  image_prompt?: string;
  seed?: number;
}

export interface GenerateMessageImageResponse extends CharReferenceStatusFields {
  ok: boolean;
  message_id: number;
  mode: ChatImageMode | string;
  attachment: ChatAttachment;
  final_prompt?: string;
  elapsed_ms?: number;
}

export interface MessageReplyTo {
  id: number;
  seq?: number;
  sender_type: string;
  sender_id: string;
  sender_name: string;
  excerpt: string;
  has_attachments: boolean;
  attachment_count: number;
  recalled: boolean;
  created_at?: string;
}

export type {
  TvConfig,
  TvConfigResponse,
  TvConfigUpdatePayload,
} from './tvTypes';

export interface TvShareMetadata {
  platform: 'bilibili' | string;
  bvid: string;
  source_url: string;
  title: string;
  author: string;
  duration_sec: number;
  cover_url?: string | null;
  cover_proxy_url?: string | null;
  tname?: string | null;
  tv_room_id: string;
  tv_room_name?: string | null;
  world_id?: string | null;
  shared_by_char_id?: string | null;
  shared_at?: string | null;
}

export interface TimelineMessageMetadata {
  voice_only?: boolean;
  voice_text?: string | null;
  voice_target_sec?: number | null;
  voice_source?: string | null;
  tv_share?: TvShareMetadata | null;
  burst_group_id?: string;
  burst_index?: number;
  burst_total?: number;
  [key: string]: unknown;
}

export interface TimelineMessage {
  id: number;
  seq: number;
  channel: ChatChannel;
  room_key: string;
  room_id?: string | null;
  sender_type: 'user' | 'character' | 'system_event';
  sender_id: string;
  visible_char_ids: string[];
  content: string;
  attachments: ChatAttachment[];
  reply_to_message_id?: number | null;
  reply_to?: MessageReplyTo | null;
  thought_content?: string | null;
  raw_reasoning?: string | null;
  audio_asset_id?: string | null;
  audio_duration_ms?: number | null;
  audio_used_default_voice?: boolean;
  audio_generating?: boolean;
  audio_target_sec?: number | null;
  audio_error?: string | null;
  metadata?: TimelineMessageMetadata | null;
  is_proactive?: boolean;
  bookmarked?: boolean;
  recalled_at?: string | null;
  trace_id?: string | null;
  created_at: string;
  // Client-side UI helpers
  _streaming?: boolean;
  _pending?: boolean;
  _draft_id?: string;
}

export interface PromptSlot {
  id: string;
  slot_key: string;
  display_name?: string;
  section?: PromptSection;
  sort_order: number;
  enabled: boolean;
  template_text?: string | null;
  max_chars?: number | null;
  updated_at?: string;
}

export interface PromptManifestSlot {
  order?: number;
  slot_key: string;
  display_name?: string;
  section?: PromptSection;
  enabled?: boolean;
  chars?: number;
  truncated?: boolean;
  truncate_reason?: string;
  rendered_text?: string;
  route_layer?: string;
  recalled_ids?: number[];
  matched_entries?: Array<{ id?: string; name?: string; hit?: string }>;
  blocked_candidates?: Array<{ id?: number | string; reason?: string; content?: string }>;
  degraded_to_fts?: boolean;
  [key: string]: unknown;
}

export interface PromptManifest {
  channel?: string;
  character_id?: string;
  room_key?: string;
  total_chars?: number;
  estimated_tokens?: number;
  route_layer?: string;
  slots?: PromptManifestSlot[];
  dropped_items?: Array<{ source?: string; reason?: string; [key: string]: unknown }>;
  [key: string]: unknown;
}

export interface LlmCallTrace {
  id: string;
  purpose: string;
  character_id: string | null;
  provider_id: string | null;
  model_id: string | null;
  manifest: PromptManifest;
  wire_request: Record<string, unknown>;
  wire_response_meta: Record<string, unknown>;
  status: 'ok' | 'error' | 'aborted' | string;
  created_at: string;
}

export interface ToastItem {
  id: string;
  type: 'success' | 'error' | 'info';
  code?: string;
  message: string;
  actionLabel?: string;
  actionTo?: string;
  durationMs?: number;
}

export type ToastMessage = ToastItem;

export interface CharacterMovedNotice {
  character_id: string;
  character_name: string;
  from_room_id?: string | null;
  from_room_name?: string;
  to_room_id: string;
  to_place_id?: string;
  to_place_name?: string;
  to_room_name?: string;
  reason?: string;
  walk_id?: string;
  is_walking?: boolean;
  via_walk?: boolean;
  arrive_at?: string;
  duration_ms?: number;
  phase?: TransitPhase;
  dress_ends_at?: string | null;
  dress_label?: string;
  timeline_revision?: number;
  transit_seq?: number;
  owner_token?: string;
  transit_instance_id?: string;
  hops?: number;
  timestamp?: number;
}

// --- M2 Map, Assets, Schedule & Revision Types ---

export type TimeOfDay = 'morning' | 'afternoon' | 'dusk' | 'night';
export type TimeOfDayChoice = 'auto' | TimeOfDay;
export type SleepState = 'awake' | 'drowsy' | 'asleep';

export type MapBgMode = 'preset' | 'custom' | 'svg';

export interface PlaceFloor {
  id: string;
  name: string;
  sort_order: number;
  image_url: string | null;
  has_preset: boolean;
  /** True when a custom floorplan file exists on disk (even while hidden in SVG mode). */
  has_custom?: boolean;
  bg_mode: MapBgMode;
  bg_cleared?: boolean;
  floorplan_prompt?: string;
}

export type Floor = PlaceFloor;

export interface FloorItemInput {
  id?: string;
  name: string;
  sort_order?: number;
  floorplan_prompt?: string | null;
}

export interface PlaceFloorsUpdateResponse {
  place_id: string;
  floors: PlaceFloor[];
}

export interface FloorplanAssetResponse {
  cleared?: boolean;
  restored?: boolean;
  place_id: string;
  floor_id: string;
  bg_mode: MapBgMode;
  bg_cleared: boolean;
  has_preset: boolean;
  /** True when the floor still owns a custom floorplan file on disk. */
  has_custom?: boolean;
  image_url: string | null;
  floor: PlaceFloor;
  floors: PlaceFloor[];
}

export interface MapConfig {
  bg_asset_id?: string | null;
  bg_image_url?: string | null;
  bg_night_asset_id?: string | null;
  bg_night_image_url?: string | null;
  time_of_day_override?: TimeOfDay | null;
  day_prompt?: string;
  night_prompt?: string;
  bg_cleared?: boolean;
  has_preset_bg?: boolean;
  /** True when a custom town background file exists on disk (even while hidden in SVG mode). */
  has_custom_bg?: boolean;
  bg_mode?: MapBgMode;
}

export interface MapConfigUpdatePayload {
  time_of_day_override?: TimeOfDay | null;
  day_prompt?: string;
  night_prompt?: string;
  world_id?: string;
}

export interface MapCharacterBrief {
  id: string;
  name: string;
  avatar_url: string | null;
  room_id?: string | null;
  room_name?: string | null;
  activity_text: string;
  activity_basis?: string;
  sleep_state?: SleepState | string;
  mood_whisper?: string | null;
  current_outfit?: CurrentOutfit | null;
  transit?: CharacterTransit | null;
}

export type PlaceRoomCharacter = MapCharacterBrief;

export interface TownMapPlace {
  id: string;
  world_id?: string;
  name: string;
  description: string;
  category: string;
  map_x: number;
  map_y: number;
  cover_image_url?: string | null;
  cover_prompt?: string;
  icon?: string | null;
  sort_order?: number;
  enabled?: boolean;
  room_count: number;
  floors?: PlaceFloor[];
  rooms?: Room[];
  characters: MapCharacterBrief[];
}

export interface TownMapResponse {
  user_room_id: string | null;
  map_config: MapConfig;
  world?: WorldSummary;
  places: TownMapPlace[];
}

export interface PlaceRoomDetail extends Room {
  characters: PlaceRoomCharacter[];
}

export interface PlaceDetailResponse {
  place: TownMapPlace;
  user_room_id: string | null;
  rooms: PlaceRoomDetail[];
}

export type MapAssetRole =
  | 'town_bg'
  | 'town_bg_night'
  | 'place_cover'
  | 'room_bg'
  | 'place_floorplan';

export interface PlaceCreatePayload {
  id?: string;
  world_id?: string | null;
  name: string;
  description?: string;
  category?: 'residential' | 'commercial' | 'outdoor' | 'public' | string;
  map_x?: number;
  map_y?: number;
  cover_image_url?: string | null;
  cover_prompt?: string;
  icon?: string | null;
  sort_order?: number | null;
  enabled?: boolean;
}

export interface PlaceUpdatePayload {
  name?: string;
  description?: string;
  category?: 'residential' | 'commercial' | 'outdoor' | 'public' | string;
  map_x?: number;
  map_y?: number;
  cover_image_url?: string | null;
  cover_prompt?: string;
  icon?: string | null;
  sort_order?: number | null;
  enabled?: boolean;
}

export interface RoomCreatePayload {
  id?: string;
  place_id: string;
  floor_id?: string | null;
  name: string;
  description?: string;
  room_role?: RoomRole;
  auto_schedule_excluded?: boolean;
  room_x?: number;
  room_y?: number;
  bg_image_url?: string | null;
  bg_prompt?: string;
  icon?: string | null;
  sort_order?: number | null;
  enabled?: boolean;
}

export interface RoomUpdatePayload {
  place_id?: string;
  floor_id?: string | null;
  name?: string;
  description?: string;
  room_role?: RoomRole;
  auto_schedule_excluded?: boolean;
  room_x?: number;
  room_y?: number;
  bg_image_url?: string | null;
  bg_prompt?: string;
  icon?: string | null;
  sort_order?: number | null;
  enabled?: boolean;
}

export interface MapAssetUploadResponse {
  asset_id: string;
  url: string;
  image_url?: string | null;
  etag?: string | null;
  role?: MapAssetRole | string;
  target_id?: string | null;
  place_id?: string;
  floor_id?: string | null;
  mime?: string;
  bytes?: number;
  sha256?: string;
  source_generated_image_id?: string;
  bg_mode?: MapBgMode;
  bg_cleared?: boolean;
  has_preset_bg?: boolean;
  has_preset?: boolean;
  has_custom_bg?: boolean;
  has_custom?: boolean;
  map_config?: MapConfig;
  floor?: PlaceFloor;
  floors?: PlaceFloor[];
}

export type ScheduleSlotStatus =
  | 'planned'
  | 'in_progress'
  | 'completed'
  | 'modified'
  | 'skipped';

export type ScheduleSlotSource =
  | 'daily_gen'
  | 'user_interaction'
  | 'peer_interaction'
  | 'manual'
  | 'manual_override'
  | 'fallback';

export interface ScheduleSlot {
  id: number;
  character_id: string;
  local_date: string;
  hour: number;
  start_minute: number;
  duration_minutes: number;
  end_minute: number;
  time_label: string;
  room_id: string | null;
  room_name?: string | null;
  place_id?: string | null;
  place_name?: string | null;
  activity: string;
  detail_note: string;
  companion_with: string[];
  status: ScheduleSlotStatus | string;
  sleep_state?: SleepState;
  is_sleep?: boolean;
  execution_receipt?: string | null;
  source: ScheduleSlotSource | string;
  locked_by_user: boolean;
  updated_at: string;
}

export interface ScheduleResponse {
  character_id: string;
  local_date: string;
  town_weather?: string | null;
  daily_outfit?: string | null;
  current_hour?: number | null;
  current_minute?: number | null;
  slots: ScheduleSlot[];
}

export interface ScheduleSplitHourPayload {
  date: string;
  hour: number;
  mode?: 'split_at' | 'quarters';
  split_at_minute?: 15 | 30 | 45;
  second_room_id?: string;
  second_activity?: string;
}

export interface ScheduleMergeHourPayload {
  date: string;
  hour: number;
  keep_slot_id?: number;
}

export interface ScheduleSlotPatchPayload {
  room_id?: string | null;
  activity?: string;
  detail_note?: string;
  companion_with?: string[];
  locked_by_user?: boolean;
  status?: ScheduleSlotStatus | string;
  execution_receipt?: string | null;
  reason?: string;
}

export interface ScheduleRevisionSnapshot {
  room_id?: string | null;
  room_name?: string | null;
  place_name?: string | null;
  activity?: string;
  detail_note?: string;
  companion_with?: string[];
  status?: string;
  source?: string;
  locked_by_user?: boolean;
  start_minute?: number;
  duration_minutes?: number;
  time_label?: string;
  segments?: ScheduleRevisionSnapshot[];
  [key: string]: unknown;
}

export interface ScheduleRevision {
  id: number;
  character_id: string;
  local_date: string;
  hour: number;
  start_minute: number;
  duration_minutes: number;
  before: ScheduleRevisionSnapshot;
  after: ScheduleRevisionSnapshot;
  reason: string;
  trigger_type:
    | 'user_interaction'
    | 'peer_interaction'
    | 'manual'
    | 'manual_override'
    | 'daily_regen'
    | string;
  trigger_message_id?: number | null;
  trace_id?: string | null;
  created_at: string;
}

// --- M3 Worldbook, Character-Isolated Long-Term Memory & Backstage Types ---

export type WorldbookTriggerMode = 'constant' | 'keyword' | 'regex';
export type WorldbookSecondaryLogic = 'and_any' | 'and_all' | 'not_any';
export type WorldbookInsertionSlot = 'static_prefix' | 'dynamic_tail';

export interface WorldbookEntry {
  id: string;
  name: string;
  content: string;
  enabled: boolean;
  trigger_mode: WorldbookTriggerMode;
  keywords: string[];
  secondary_keys: string[];
  secondary_logic: WorldbookSecondaryLogic;
  scan_depth: number;
  insertion_slot: WorldbookInsertionSlot;
  priority: number;
  scope_character_id: string | null;
  scope_place_id: string | null;
  scope_room_id: string | null;
  updated_at: string;
}

export interface WorldbookEntryUpsertPayload {
  id?: string;
  name: string;
  content: string;
  enabled: boolean;
  trigger_mode: WorldbookTriggerMode;
  keywords: string[];
  secondary_keys: string[];
  secondary_logic: WorldbookSecondaryLogic;
  scan_depth: number;
  insertion_slot: WorldbookInsertionSlot;
  priority: number;
  scope_character_id: string | null;
  scope_place_id: string | null;
  scope_room_id: string | null;
}

export interface WorldbookMatchedEntry {
  id: string;
  name: string;
  trigger_mode: WorldbookTriggerMode | string;
  hit: string;
  insertion_slot: WorldbookInsertionSlot | string;
  recursion_depth: number;
  chars: number;
  priority?: number;
}

export interface WorldbookDroppedItem {
  source: string;
  id?: string;
  name?: string;
  reason: 'budget' | 'oversize' | string;
  chars?: number;
  priority?: number;
  insertion_slot?: string;
}

export interface WorldbookTestRequest {
  messages: string[];
  character_id?: string | null;
  place_id?: string | null;
  room_id?: string | null;
  max_chars?: number | null;
  recursion_enabled?: boolean;
  recursion_depth?: number | null;
}

export interface WorldbookTestResult {
  static_entries: Array<Record<string, unknown>>;
  dynamic_entries: Array<Record<string, unknown>>;
  static_text: string;
  dynamic_text: string;
  matched_entries: WorldbookMatchedEntry[];
  dropped_items: WorldbookDroppedItem[];
  max_chars: number;
  used_chars: number;
}

export interface WorldbookExportPayload {
  format: string;
  version: number;
  exported_at?: string;
  entries: WorldbookEntry[];
}

export interface WorldbookImportResult {
  imported: number;
  created: number;
  updated: number;
  replaced: boolean;
  source_format?: string;
  warnings: string[];
  entries: WorldbookEntry[];
}

export type CoreCardKind =
  | 'address'
  | 'profile'
  | 'boundary'
  | 'relationship'
  | 'promise'
  | 'rule';

export interface CharacterCoreCard {
  id: number;
  character_id: string;
  label: string;
  kind: CoreCardKind | string;
  content: string;
  priority: number;
  enabled: boolean;
  updated_by: 'user' | 'auto_accepted' | 'curator' | string;
  updated_at: string;
}

export interface CoreCardUpsertPayload {
  character_id: string;
  label: string;
  kind: CoreCardKind;
  content: string;
  priority: number;
  enabled: boolean;
}

export type MemoryTier = 'pinned' | 'atom' | 'episodic' | 'self_experience' | 'diary';
export type MemoryAtomType =
  | 'planned'
  | 'episodic'
  | 'preference'
  | 'relational'
  | 'factual'
  | 'unknown';
export type MemoryDurability = 'ephemeral' | 'short' | 'normal' | 'durable' | 'pinned';
export type MemoryImprintLevel = 'normal' | 'important' | 'imprint';
export type MemoryPolarity = 'affirm' | 'negate';
export type MemoryMentionPolicy = 'direct' | 'soft_echo' | 'tone_only' | 'avoid_unless_asked';
export type MemoryStatus = 'active' | 'superseded' | 'expired' | 'archived' | 'forgotten';

export interface MemoryItem {
  id: number;
  character_id: string;
  tier: MemoryTier | string;
  atom_type: MemoryAtomType | string;
  durability: MemoryDurability | string;
  imprint_level: MemoryImprintLevel | string;
  diary_date: string | null;
  subject: string;
  polarity: MemoryPolarity | string;
  content: string;
  evidence_excerpt: string | null;
  topics: string[];
  importance: number;
  salience: number;
  reinforcement_count: number;
  mention_policy: MemoryMentionPolicy | string;
  event_time: string | null;
  valid_from: string | null;
  valid_to: string | null;
  superseded_by: number | null;
  mention_feedback: Record<string, unknown>;
  source_msg_ids: number[];
  status: MemoryStatus | string;
  last_accessed_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface MemoryUpsertPayload {
  character_id: string;
  tier: MemoryTier;
  atom_type?: MemoryAtomType;
  durability?: MemoryDurability;
  imprint_level?: MemoryImprintLevel;
  diary_date?: string | null;
  subject?: string;
  polarity?: MemoryPolarity;
  content: string;
  evidence_excerpt?: string | null;
  topics?: string[];
  importance?: number;
  mention_policy?: MemoryMentionPolicy;
  event_time?: string | null;
  valid_from?: string | null;
  valid_to?: string | null;
  status?: MemoryStatus;
}

export interface MemoryRecallCandidate {
  id: number;
  character_id?: string;
  tier?: string;
  atom_type?: string;
  imprint_level?: string;
  mention_policy?: string;
  content: string;
  evidence_excerpt?: string | null;
  score?: number;
  fts_score?: number;
  vector_score?: number;
  graph_score?: number;
  rerank_score?: number;
  freshness?: number;
  emotion_mod?: number;
  importance?: number;
  channels?: string[];
  [key: string]: unknown;
}

export interface MemoryBlockedCandidate {
  id: number | string;
  reason: string;
  content?: string;
  tier?: string;
  status?: string;
  mention_policy?: string;
  [key: string]: unknown;
}

export interface MemoryRecallTestResult {
  route_layer: string;
  route_reason?: string;
  window_label?: string | null;
  degraded_to_fts: boolean;
  recalled: MemoryRecallCandidate[];
  blocked_candidates: MemoryBlockedCandidate[];
  memory_briefing_text: string;
  relevant_memories_text: string;
  core_cards_text?: string;
}

export interface MemoryCuratedBadge {
  mutation_id: string;
  summary: string;
  character_id?: string;
  message_id?: number | null;
  action?: string;
  undone?: boolean;
  undoing?: boolean;
}

export interface MemorySummarizeResult {
  ok?: boolean;
  character_id?: string;
  created_count?: number;
  merged_count?: number;
  processed_messages?: number;
  skipped_reason?: string | null;
  [key: string]: unknown;
}

export interface MemoryReindexResult {
  ok?: boolean;
  reindexed?: number;
  failed?: number;
  model_id?: string | null;
  dim?: number | null;
  [key: string]: unknown;
}

export interface MemoryUndoResult {
  ok?: boolean;
  undone?: boolean;
  mutation_id: string;
  summary?: string;
  [key: string]: unknown;
}

export interface BackgroundTickResult {
  tick?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface ActiveChatDraft {
  draft_id?: string;
  character_id: string;
  character_name?: string;
  content: string;
  thought_content: string;
  started_at?: string | null;
  status?: string;
  delta_seq?: number;
  is_followup?: boolean;
  followup_style?: string;
}

export interface ActiveChatGenerationsResponse {
  active: boolean;
  room_key: string;
  run_id?: string | null;
  stage?: string;
  pending_target_ids?: string[];
  drafts: ActiveChatDraft[];
}

export interface StopChatGenerationResponse {
  ok: boolean;
  stopped?: boolean;
  room_key?: string;
  stopped_count?: number;
  [key: string]: unknown;
}

export interface WakeInPersonRoomPayload {
  room_id: string;
  room_key?: string;
  character_ids?: string[];
  message_id?: number | null;
}

export interface WakeInPersonRoomResponse {
  ok: boolean;
  woken_character_ids: string[];
  replied: boolean;
  run_id?: string | null;
  message_id?: number | null;
}

// --- Wardrobe & Daily Outfit Types ---

export type WardrobeCategory =
  | 'outdoor'
  | 'homewear'
  | 'sleepwear'
  | 'formal'
  | 'special'
  | 'accessory';

export type WardrobeSeason = 'spring' | 'summer' | 'autumn' | 'winter';

export type WardrobeItemSource = 'preset' | 'user' | 'gift' | 'ai';

export type WardrobeImageStyle = 'character_tryon' | 'item_display' | '';

export type OutfitLogSource =
  | 'daily_gen'
  | 'manual'
  | 'chat_change'
  | 'chat_gift'
  | 'fallback';

export interface CurrentOutfit {
  local_date: string;
  wardrobe_item_id: string | null;
  name: string;
  category: WardrobeCategory | string;
  description: string;
  visual_tags: string;
  accessories_text: string;
  state_note: string;
  image_asset_id: string | null;
  image_etag: string | null;
  image_url: string | null;
  image_style?: WardrobeImageStyle;
  source: OutfitLogSource | string;
  item_source?: WardrobeItemSource | string | null;
  wear_count?: number | null;
  locked_by_user: boolean;
  updated_at: string;
}

export interface WardrobeItem {
  id: string;
  character_id: string;
  name: string;
  category: WardrobeCategory | string;
  description: string;
  visual_tags: string;
  seasons: string[];
  weather_tags: string[];
  image_asset_id: string | null;
  image_etag: string | null;
  image_url: string | null;
  image_style?: WardrobeImageStyle;
  source: WardrobeItemSource | string;
  source_message_id: number | null;
  is_favorite: boolean;
  wear_count: number;
  last_worn_date: string | null;
  archived: boolean;
  created_at: string;
  updated_at: string;
}

export interface OutfitLog {
  id: string;
  character_id: string;
  local_date: string;
  hour: number | null;
  wardrobe_item_id: string | null;
  outfit_name: string;
  outfit_description: string;
  visual_tags: string;
  accessories_text: string;
  state_note: string;
  image_asset_id: string | null;
  image_etag?: string | null;
  image_url?: string | null;
  source: OutfitLogSource | string;
  locked_by_user: boolean;
  trigger_message_id: number | null;
  created_at: string;
}

export interface WardrobeStarterCandidate {
  name: string;
  category: WardrobeCategory | string;
  description: string;
  visual_tags: string;
  seasons: string[];
  weather_tags: string[];
  source?: WardrobeItemSource | string;
  is_favorite?: boolean;
}

export interface WardrobePendingGiftItem {
  name: string;
  category: WardrobeCategory | string;
  description: string;
  visual_tags?: string;
  seasons?: string[];
  weather_tags?: string[];
  [key: string]: unknown;
}

export interface WardrobePendingGift {
  id: string;
  room_key: string;
  trigger_message_id: number;
  image_asset_id: string | null;
  image_etag: string | null;
  image_url: string | null;
  item: WardrobePendingGiftItem;
  candidate_characters: Array<{ id: string; name: string }>;
  wear_immediately: boolean;
  status: 'pending' | 'claimed' | 'dismissed' | string;
  created_at: string;
  updated_at?: string;
}

// --- Wave 1D / v5 Product Feature Types ---

export interface UpcomingDateItem extends ImportantDateItem {
  id: string;
  note: string;
  target_date: string;
  days_until: number;
  is_today: boolean;
}

export interface TownDigestCharacter {
  id: string;
  name: string;
  avatar_url: string | null;
  room_id: string | null;
  room_name: string | null;
  place_id: string | null;
  place_name: string | null;
  activity_text: string;
  sleep_state: SleepState | string;
  current_outfit: CurrentOutfit | null;
  outfit_summary: string;
  mood_whisper: string | null;
  transit?: CharacterTransit | null;
}

export interface TownDigestResponse {
  local_date: string;
  weekday_cn: string;
  day_type: string;
  lunar_text: string;
  solar_term: string | null;
  festival: string | null;
  season: string;
  brief_tag: string;
  important_events: string[];
  upcoming_dates: UpcomingDateItem[];
  weather: string;
  /** Structured local-weather fields (optional; older backends omit them). */
  weather_code?: number | null;
  weather_is_day?: boolean | null;
  weather_condition?: string | null;
  weather_temp_c?: number | null;
  weather_feels_like_c?: number | null;
  weather_mode?: WeatherMode | null;
  diary_count_today: number;
  latest_diary_at: string | null;
  backstage_count_today: number;
  backstage_message_count_today: number;
  latest_backstage_at: string | null;
  characters: TownDigestCharacter[];
}

export type WeatherMode = 'real' | 'override' | 'virtual';

/**
 * Structured weather fields attached to the town digest payload.
 * Every field is optional so that backends without local weather support stay compatible.
 */
export type WeatherDigestFields = Pick<
  TownDigestResponse,
  | 'weather_code'
  | 'weather_is_day'
  | 'weather_condition'
  | 'weather_temp_c'
  | 'weather_feels_like_c'
  | 'weather_mode'
>;

export interface WeatherLocation {
  name: string;
  admin1: string;
  country: string;
  latitude: number;
  longitude: number;
  timezone: string;
  display_name: string;
}

export interface WeatherOverride {
  condition: string;
  weather_code: number;
  temperature_c: number;
  feels_like_c: number;
  label: string;
  expires_at: string;
  preset: string;
}

export interface LocalWeatherConfig {
  enabled: boolean;
  provider: string;
  location: WeatherLocation | null;
  override: WeatherOverride | null;
}

export interface WeatherTodayCurve {
  min_c: number;
  max_c: number;
  range_c: number;
  morning_feels_c: number;
  noon_feels_c: number;
  evening_feels_c: number;
  night_feels_c: number;
  peak_rain_probability_pct: number;
  next_2h_rain_probability_pct: number;
}

export interface WeatherEffectiveView {
  mode: WeatherMode;
  text: string;
  weather_code: number | null;
  is_day: boolean;
  condition: string;
  temperature_c: number | null;
  feels_like_c: number | null;
  today: WeatherTodayCurve | null;
  is_fresh: boolean;
  override: WeatherOverride | null;
  fetched_at: string | null;
  observed_at: string | null;
  location: WeatherLocation | null;
  last_error: string | null;
}

export interface LocalWeatherResponse {
  config: LocalWeatherConfig;
  effective: WeatherEffectiveView | null;
  snapshot: WeatherEffectiveView | null;
}

export interface LocalWeatherConfigUpdatePayload {
  enabled?: boolean;
  location?: Partial<WeatherLocation> | null;
}

export interface LocalWeatherOverridePayload {
  condition: string;
  weather_code?: number;
  temperature_c: number;
  label?: string;
  preset?: string;
  /** `1h` / `3h` / `end_of_day` — mapped onto the backend `ttl_minutes` field. */
  duration?: '1h' | '3h' | 'end_of_day' | string;
}

export interface ChatSearchResultItem {
  id: number;
  seq: number;
  room_key: string;
  room_id: string | null;
  room_name: string | null;
  place_name: string | null;
  channel: ChatChannel | string;
  sender_type: 'user' | 'character' | 'system_event' | string;
  sender_id: string;
  sender_name: string;
  content: string;
  created_at: string;
  bookmarked: boolean;
}

export interface PhoneChannelSummary {
  room_key: string;
  kind: 'dm' | 'group' | string;
  character_id: string | null;
  title: string;
  avatar_url: string | null;
  last_message_id: number | null;
  seq: number;
  last_seq: number;
  sender_type: string | null;
  sender_id: string | null;
  sender_name: string;
  excerpt: string;
  content: string;
  created_at: string | null;
  has_message: boolean;
  unread_count: number;
  last_read_seq: number;
}

export interface PhoneSummariesResponse {
  summaries: PhoneChannelSummary[];
  by_room_key: Record<string, PhoneChannelSummary>;
  total_unread: number;
}

export interface PhoneReadResponse {
  ok: boolean;
  room_key: string;
  last_read_seq: number;
  unread_count: number;
  total_unread: number;
}

export interface MessageBookmarkItem {
  id: number;
  message_id: number;
  seq: number;
  room_key: string;
  room_name: string | null;
  place_name: string | null;
  channel: ChatChannel | string;
  sender_type: string;
  sender_id: string;
  sender_name: string;
  character_name: string | null;
  content: string;
  note: string;
  message_created_at: string;
  created_at: string;
  bookmarked?: boolean;
}

export interface MemoirDiaryItem {
  id: number;
  character_id: string;
  character_name: string;
  diary_date: string;
  content: string;
  created_at: string;
}

export interface MemoirBookmarkItem {
  id: number;
  message_id: number;
  seq: number;
  room_key: string;
  room_label: string;
  channel: ChatChannel | string;
  sender_type: string;
  sender_id: string;
  sender_name: string;
  content: string;
  note: string;
  local_time: string;
  created_at: string;
  bookmarked_at: string;
}

export interface MemoirOutfitItem {
  id: string;
  character_id: string;
  character_name: string;
  local_date: string;
  hour: number | null;
  outfit_name: string;
  outfit_description: string;
  state_note: string;
  image_asset_id: string | null;
  image_url: string | null;
  source: OutfitLogSource | string;
  created_at: string;
}

export interface MemoirImageItem extends CharReferenceStatusFields {
  id: string;
  character_id: string | null;
  character_name: string;
  kind: string;
  prompt: string;
  asset_url: string;
  message_id?: number | null;
  room_key?: string | null;
  width: number | null;
  height: number | null;
  pinned: boolean;
  local_time: string;
  created_at: string;
}

export interface MemoirBackstageItem {
  id: number;
  seq: number;
  room_key: string;
  room_label: string;
  sender_id: string;
  sender_name: string;
  content: string;
  trace_id: string | null;
  local_time: string;
  created_at: string;
}

export interface MemoirTvWatchBookmarkedQuote {
  message_id: number;
  sender_name: string;
  content: string;
  note: string;
  local_time: string;
}

export interface MemoirTvWatchItem {
  date: string;
  title: string;
  source_kind: string;
  world_id?: string | null;
  world_name?: string | null;
  room_id?: string | null;
  room_label?: string | null;
  companions: string[];
  message_count: number;
  bookmarked_quotes: MemoirTvWatchBookmarkedQuote[];
}

export interface MemoirSummary {
  diaries: number;
  bookmarks: number;
  outfits: number;
  images: number;
  backstage: number;
}

export interface MemoirDayGroup {
  local_date: string;
  weekday_cn: string;
  lunar_text: string;
  solar_term: string | null;
  festival: string | null;
  weather: string;
  diaries: MemoirDiaryItem[];
  bookmarks: MemoirBookmarkItem[];
  outfits: MemoirOutfitItem[];
  images: MemoirImageItem[];
  backstage: MemoirBackstageItem[];
  tv_watchlist?: MemoirTvWatchItem[];
}

export interface MemoirResponse {
  month: string;
  days_window?: number | null;
  start_date?: string;
  end_date?: string;
  range_label?: string;
  world_scope?: WorldScope;
  world_id?: string;
  world_name?: string;
  scope_note?: string;
  timezone: string;
  total_days: number;
  summary: MemoirSummary;
  tv_watchlist?: MemoirTvWatchItem[];
  days: MemoirDayGroup[];
}

export interface ScheduleInvitePayload {
  character_id: string;
  date?: string;
  hour: number;
  slot_id?: number | null;
  start_minute?: number | null;
  duration_minutes?: number | null;
  activity?: string;
  room_id?: string | null;
  detail_note?: string;
}

export interface ScheduleInviteContext {
  character_id: string;
  character_name: string;
  local_date: string;
  hour: number;
  slot_id?: number | null;
  start_minute?: number;
  duration_minutes?: number;
  time_label?: string;
  room_id: string | null;
  room_name: string;
  place_name: string;
  activity: string;
  suggested_opener: string;
  recommended_channel: 'in_person' | 'phone' | string;
  recommended_room_key: string;
}

export interface ScheduleInviteResponse {
  ok: boolean;
  slot: ScheduleSlot;
  suggested_opener: string;
  invite_context: ScheduleInviteContext;
}

export interface CharacterExportCardData {
  name: string;
  aliases: string[];
  short_bio: string;
  appearance_tags?: string;
  persona_text: string;
  default_routine?: CharacterDefaultRoutine;
  tts_provider?: string;
  tts_voice_id?: string | null;
  tts_config?: CharacterTtsConfig;
}

export interface CharacterExportWardrobeItem {
  name: string;
  category: WardrobeCategory | string;
  description: string;
  visual_tags?: string;
  seasons?: string[];
  weather_tags?: string[];
  is_favorite?: boolean;
}

export interface CharacterExportBundle {
  format?: string;
  schema_version?: number;
  exported_at?: string;
  character: CharacterExportCardData;
  wardrobe: CharacterExportWardrobeItem[];
  id?: string;
  room_id?: string | null;
  enabled?: boolean;
}

// --- Multi-World & World-Pack Types ---

export type WorldThemeKey =
  | 'warm_paper'
  | 'cyber_neon'
  | 'ink_wash'
  | 'starry_academy'
  | 'gothic_crimson';

export type RoomRole =
  | 'general'
  | 'living'
  | 'kitchen'
  | 'bath'
  | 'user_bedroom'
  | 'char_bedroom'
  | 'public'
  | 'private_excluded';

export interface WorldSummary {
  id: string;
  name: string;
  badge_char: string;
  subtitle: string;
  genre_style: string;
  theme_key: WorldThemeKey;
  world_prompt?: string;
  visual_style_prompt: string;
  map_negative_prompt?: string;
  map_config?: MapConfig;
  default_spawn_room_id: string | null;
  user_bedroom_room_id: string | null;
  home_place_id: string | null;
  rules?: Record<string, unknown>;
  is_builtin: boolean;
  is_active?: boolean;
  sort_order?: number;
  place_count?: number;
  room_count?: number;
  created_at?: string;
  updated_at?: string;
}

export interface WorldDetail extends WorldSummary {
  world_prompt: string;
  map_negative_prompt: string;
  map_config: MapConfig;
  rules: Record<string, unknown>;
  is_active: boolean;
  sort_order: number;
  place_count: number;
  room_count: number;
  created_at: string;
  updated_at: string;
  places: TownPlace[];
}

export interface WorldListResponse {
  active_world_id: string;
  worlds: WorldSummary[];
}

export interface WorldCreatePayload {
  id?: string;
  name: string;
  badge_char?: string | null;
  subtitle?: string;
  genre_style?: string;
  theme_key?: WorldThemeKey;
  world_prompt?: string;
  visual_style_prompt?: string;
  map_negative_prompt?: string;
  map_config?: Record<string, unknown> | null;
  default_spawn_room_id?: string | null;
  user_bedroom_room_id?: string | null;
  home_place_id?: string | null;
  rules?: Record<string, unknown> | null;
  sort_order?: number | null;
}

export interface WorldUpdatePayload {
  name?: string;
  badge_char?: string | null;
  subtitle?: string;
  genre_style?: string;
  theme_key?: WorldThemeKey;
  world_prompt?: string;
  visual_style_prompt?: string;
  map_negative_prompt?: string;
  map_config?: Record<string, unknown> | null;
  default_spawn_room_id?: string | null;
  user_bedroom_room_id?: string | null;
  home_place_id?: string | null;
  rules?: Record<string, unknown> | null;
  sort_order?: number | null;
}

export interface WorldActivateResponse {
  activated: boolean;
  previous_world_id: string;
  world_id: string;
  user_room_id: string | null;
  world: WorldDetail;
}

export interface WorldPackWorldMeta {
  id: string;
  name: string;
  badge_char?: string;
  subtitle?: string;
  genre_style?: string;
  theme_key?: WorldThemeKey;
  world_prompt?: string;
  visual_style_prompt?: string;
  map_negative_prompt?: string;
  time_of_day_override?: TimeOfDay | null;
  home_place_id?: string | null;
  default_spawn_room_id?: string | null;
  user_bedroom_room_id?: string | null;
  rules?: Record<string, unknown>;
}

export interface WorldPackOverview {
  day_asset?: string | null;
  night_asset?: string | null;
  day_prompt?: string;
  night_prompt?: string;
}

export interface WorldPackFloor {
  id: string;
  name: string;
  sort_order?: number;
  floorplan_asset?: string | null;
  floorplan_prompt?: string;
}

export interface WorldPackRoom {
  id: string;
  place_id?: string;
  floor_id?: string;
  name: string;
  description?: string;
  room_role?: RoomRole;
  auto_schedule_excluded?: boolean;
  room_x?: number;
  room_y?: number;
  icon?: string | null;
  sort_order?: number;
  enabled?: boolean;
  bg_asset?: string | null;
  bg_prompt?: string;
}

export interface WorldPackPlace {
  id: string;
  name: string;
  description?: string;
  category?: string;
  map_x?: number;
  map_y?: number;
  icon?: string | null;
  sort_order?: number;
  enabled?: boolean;
  cover_asset?: string | null;
  cover_prompt?: string;
  floors?: WorldPackFloor[];
  rooms: WorldPackRoom[];
}

export interface WorldPackWorldbookEntry {
  id?: string;
  name: string;
  content: string;
  enabled?: boolean;
  trigger_mode?: WorldbookTriggerMode;
  keywords?: string[];
  secondary_keys?: string[];
  secondary_logic?: WorldbookSecondaryLogic;
  scan_depth?: number;
  insertion_slot?: WorldbookInsertionSlot;
  priority?: number;
  scope_place_id?: string | null;
  scope_room_id?: string | null;
}

export interface WorldPackDraft {
  format: 'tide-town-world-pack' | string;
  schema_version: number;
  world: WorldPackWorldMeta;
  overview?: WorldPackOverview;
  places: WorldPackPlace[];
  rooms?: WorldPackRoom[];
  worldbook_entries?: WorldPackWorldbookEntry[];
}

export interface WorldPackIssue {
  path: string;
  message: string;
}

export interface WorldImportSummary {
  world_id: string;
  world_name: string;
  theme_key: WorldThemeKey | string;
  place_count: number;
  floor_count: number;
  room_count: number;
  worldbook_count: number;
  asset_count: number;
}

export interface WorldImportIdRemaps {
  places: Record<string, string>;
  rooms: Record<string, string>;
  worldbook_entries: Record<string, string>;
}

export interface WorldImportOptions {
  dry_run?: boolean;
  activate?: boolean;
  overwrite_world_id?: string;
}

export interface WorldImportResult {
  valid: boolean;
  dry_run: boolean;
  imported?: boolean;
  activated?: boolean;
  world_id?: string;
  world?: WorldDetail;
  errors?: WorldPackIssue[];
  warnings: WorldPackIssue[];
  summary: WorldImportSummary;
  id_remaps: WorldImportIdRemaps;
}

export interface WorldAiPlanPayload {
  concept: string;
  theme_key?: WorldThemeKey;
  visual_style_hint?: string;
  place_count?: number;
  language?: string;
}

export type WorldAssetJobStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';
export type WorldAssetItemStatus = 'pending' | 'running' | 'succeeded' | 'failed' | 'cancelled';

export interface WorldAssetJobItem {
  index: number;
  role: MapAssetRole | string;
  target_id: string | null;
  floor_id: string | null;
  label: string;
  status: WorldAssetItemStatus;
  asset_id: string | null;
  asset_url: string | null;
  prompt_used: string | null;
  backend_used: string | null;
  error: string | null;
}

export interface WorldAssetJobCurrentItem {
  index: number;
  role: MapAssetRole | string;
  target_id: string | null;
  floor_id: string | null;
  label: string;
}

export interface WorldAssetJob {
  job_id: string;
  world_id: string;
  status: WorldAssetJobStatus;
  backend: string;
  total: number;
  completed: number;
  succeeded: number;
  failed: number;
  processed: number;
  skipped: number;
  current_index: number;
  current_item: WorldAssetJobCurrentItem | null;
  cancelled: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string;
  items: WorldAssetJobItem[];
}

export interface WorldBatchGenerateAssetsTarget {
  role: MapAssetRole | string;
  target_id?: string | null;
  floor_id?: string | null;
  label?: string;
  prompt?: string | null;
  negative_prompt?: string | null;
}

export interface WorldBatchGenerateAssetsPayload {
  include_overview?: boolean;
  include_floorplans?: boolean;
  include_rooms?: boolean;
  targets?: WorldBatchGenerateAssetsTarget[] | null;
  backend_override?: string | null;
  overwrite_existing?: boolean;
}

export interface WorldSingleGenerateAssetPayload {
  role: MapAssetRole | string;
  target_id?: string | null;
  floor_id?: string | null;
  prompt?: string | null;
  negative_prompt?: string | null;
  backend_override?: string | null;
}

export interface WorldSingleAssetResult {
  role: MapAssetRole | string;
  target_id: string | null;
  floor_id: string | null;
  asset_id: string;
  asset_url: string;
  prompt_used: string;
  backend_used: string;
}

// --- v1.1.0 Ops, Fridge Notes, Bond Book & Character Packs ---

export interface StorageMediaDirStat {
  name: string;
  exists: boolean;
  file_count: number;
  bytes: number;
}

export interface StorageStatusResponse {
  db_size_bytes: number;
  wal_size_bytes: number;
  media_dirs: StorageMediaDirStat[];
  total_bytes: number;
  scheduler_running: boolean;
  app_version: string;
}

export interface SystemReadinessResponse {
  has_chat_main: boolean;
  active_character_count: number;
  is_default_password: boolean;
  ready: boolean;
}

export interface LlmStatsBucket {
  call_count: number;
  error_count: number;
  aborted_count?: number;
  avg_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  cache_hit_ratio: number;
}

export interface LlmRouteStatItem extends LlmStatsBucket {
  route_name: string;
}

export interface LlmStatsResponse {
  hours: number;
  since: string;
  retained_trace_count?: number;
  trace_max_rows?: number;
  may_be_truncated?: boolean;
  oldest_retained_at?: string | null;
  total: LlmStatsBucket;
  routes: LlmRouteStatItem[];
  by_mode?: {
    chat?: LlmStatsBucket;
    decision?: LlmStatsBucket;
    retrieval?: LlmStatsBucket;
  };
}

export interface FridgeNote {
  id: string;
  text: string;
  ttl_hours: 24 | 48 | number;
  created_at: string;
  expires_at: string;
}

export interface FridgeNotesResponse {
  notes: FridgeNote[];
  max_count: number;
}

export interface FridgeNoteCreateResponse extends FridgeNotesResponse {
  note: FridgeNote;
}

export interface FridgeNoteDeleteResponse extends FridgeNotesResponse {
  ok: boolean;
  deleted_id: string;
}

export interface CharacterBondMilestone {
  days_together: number;
  first_met_date: string | null;
  rooms_chatted_count: number;
  total_messages: number;
  bookmarked_count: number;
  diary_count: number;
  next_important_date: UpcomingDateItem | null;
}

export interface CharacterBondImprintItem {
  id: number;
  tier: string;
  atom_type: string;
  imprint_level: string;
  subject: string;
  content: string;
  evidence_excerpt: string | null;
  topics: string[];
  importance: number;
  event_time: string | null;
  created_at: string;
}

export interface CharacterBondSocialPeer {
  character_id: string;
  name: string;
  avatar_url: string | null;
  interaction_count: number;
  backstage_count: number;
  memory_edge_count: number;
  recent_summary: string;
  last_together_at: string | null;
}

export interface CharacterBondCondition {
  label: string;
  description: string;
  category: string;
}

export interface CharacterBondMoodWarmth {
  mood_whisper: string | null;
  tone_summary: string;
  sleep_state: SleepState | string;
  active_conditions: CharacterBondCondition[];
}

export interface CharacterBondBookResponse {
  character: {
    id: string;
    name: string;
    avatar_url: string | null;
    short_bio: string;
    created_at: string;
  };
  milestones: CharacterBondMilestone;
  core_cards: Array<{
    id: number;
    label: string;
    kind: string;
    content: string;
    priority: number;
    updated_by: string;
    updated_at: string;
  }>;
  imprints: CharacterBondImprintItem[];
  social_circle: CharacterBondSocialPeer[];
  mood_warmth: CharacterBondMoodWarmth;
}

export interface CharacterImportCardResponse {
  character: Character;
  source_format: string;
  wardrobe_items: WardrobeItem[];
  imported_wardrobe_count: number;
  imported_core_cards_count: number;
  tags: string[];
  starter_generated: boolean;
  starter_error: string | null;
}
