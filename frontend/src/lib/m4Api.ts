import { apiRequest, buildApiUrl, getStoredToken } from './api';

export type TtsAudioFormat = 'ogg' | 'mp3' | 'wav';

export interface TtsTextFilterConfig {
  enabled: boolean;
  strip_cn_parens: boolean;
  strip_en_parens: boolean;
  strip_cn_quotes: boolean;
  strip_en_quotes: boolean;
  strip_angle_brackets: boolean;
  strip_square_cn: boolean;
  strip_asterisks: boolean;
  preserve_emotion_tags: boolean;
  custom_regexes: string[];
}

export const DEFAULT_TTS_TEXT_FILTER: TtsTextFilterConfig = {
  enabled: true,
  strip_cn_parens: true,
  strip_en_parens: true,
  strip_cn_quotes: true,
  strip_en_quotes: false,
  strip_angle_brackets: true,
  strip_square_cn: true,
  strip_asterisks: false,
  preserve_emotion_tags: true,
  custom_regexes: [],
};

export interface TtsConfig {
  enabled: boolean;
  provider: string;
  base_url: string;
  proxy_url: string;
  model_id: string;
  format: TtsAudioFormat | string;
  speed: number;
  volume: number;
  has_api_key: boolean;
  key_hint: string | null;
  auto_voice_in_phone: boolean;
  auto_voice_autonomous: boolean;
  llm_voice_enabled: boolean;
  llm_voice_cooldown_turns: number;
  llm_voice_max_seconds: number;
  llm_voice_max_chars: number;
  allow_default_voice_fallback: boolean;
  cache_max_mb: number;
  cache_used_bytes: number;
  cache_asset_count: number;
  text_filter: TtsTextFilterConfig;
}

export interface TtsConfigUpdatePayload {
  enabled?: boolean;
  provider?: string;
  base_url?: string;
  proxy_url?: string;
  model_id?: string;
  format?: string;
  speed?: number;
  volume?: number;
  api_key?: string;
  clear_api_key?: boolean;
  auto_voice_in_phone?: boolean;
  auto_voice_autonomous?: boolean;
  llm_voice_enabled?: boolean;
  llm_voice_cooldown_turns?: number;
  llm_voice_max_seconds?: number;
  llm_voice_max_chars?: number;
  allow_default_voice_fallback?: boolean;
  cache_max_mb?: number;
  text_filter?: TtsTextFilterConfig;
}

export interface TtsPreviewTextRequest {
  text: string;
  model_id?: string;
  text_filter?: TtsTextFilterConfig;
}

export interface TtsPreviewTextResponse {
  original_text: string;
  processed_text: string;
  has_speakable_content: boolean;
  model_id: string;
}

export interface TtsSynthesizeRequest {
  message_id?: number;
  character_id?: string;
  text?: string;
  voice_id?: string;
  target_duration_sec?: number;
}

export interface TtsSynthesizeResponse {
  asset_id: string;
  audio_url: string;
  cached: boolean;
  format: string;
  byte_size: number;
  duration_ms?: number | null;
  used_default_voice?: boolean;
}

export interface TtsClearCacheResponse {
  ok: boolean;
  deleted_assets: number;
  freed_bytes: number;
}

export interface CharacterVoiceBinding {
  id: string;
  name: string;
  avatar_url: string | null;
  enabled: boolean;
  tts_provider: string;
  tts_voice_id: string | null;
  tts_config: Record<string, unknown>;
}

export interface CharacterVoiceUpdatePayload {
  tts_provider?: string;
  tts_voice_id: string | null;
  tts_config?: Record<string, unknown>;
}

export type ProactiveIntensity = 'restrained' | 'balanced' | 'clingy';

export type ProactiveRecordStatus =
  | 'pending'
  | 'judged_drop'
  | 'dispatched'
  | 'acked'
  | 'fallback_sent'
  | 'failed';

export interface ProactiveConfig {
  enabled: boolean;
  quiet_start: string;
  quiet_end: string;
  intensity: ProactiveIntensity;
  daily_limit_per_char: number;
  unanswered_pause_after: number;
  cooldown_minutes: number;
  persona_judge_min_score: number;
  native_apk_push_enabled: boolean;
  town_event_push_enabled?: boolean;
  ack_timeout_seconds: number;
  ntfy_enabled: boolean;
  ntfy_url: string;
  ntfy_topic: string;
  public_base_url: string;
  has_ntfy_token: boolean;
  ntfy_token_hint: string | null;
}

export interface ProactiveConfigUpdatePayload {
  enabled?: boolean;
  quiet_start?: string;
  quiet_end?: string;
  intensity?: ProactiveIntensity;
  daily_limit_per_char?: number;
  unanswered_pause_after?: number;
  cooldown_minutes?: number;
  persona_judge_min_score?: number;
  native_apk_push_enabled?: boolean;
  town_event_push_enabled?: boolean;
  ack_timeout_seconds?: number;
  ntfy_enabled?: boolean;
  ntfy_url?: string;
  ntfy_topic?: string;
  public_base_url?: string;
  ntfy_token?: string;
  clear_ntfy_token?: boolean;
}

export interface ProactiveJudgeResult {
  decision?: string;
  score?: number;
  reason?: string;
  [key: string]: unknown;
}

export interface ProactiveRecord {
  id: number;
  character_id: string;
  character_name?: string | null;
  intent: string;
  dedupe_key: string;
  status: ProactiveRecordStatus | string;
  judge_result: ProactiveJudgeResult | null;
  message_id: number | null;
  delivery_channel: string | null;
  fallback_used: boolean;
  error_text: string | null;
  created_at: string;
  updated_at: string;
}

export interface ProactiveRecordsQuery {
  character_id?: string;
  status?: string;
  limit?: number;
}

export interface ProactiveTestPushRequest {
  character_id?: string;
  text?: string;
}

export interface ProactiveTestPushResponse {
  ok: boolean;
  delivery_channel: string | null;
  status: string;
  error: string | null;
  record_id?: number | null;
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function asNumber(value: unknown, fallback: number): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

function asNullableNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function asString(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback;
}

function asNullableString(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null;
}

function safeParseObject(value: unknown): Record<string, unknown> | null {
  if (!value) return null;
  if (typeof value === 'object' && !Array.isArray(value)) {
    return value as Record<string, unknown>;
  }
  if (typeof value === 'string') {
    try {
      const parsed: unknown = JSON.parse(value);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
    } catch {
      return { raw: value };
    }
  }
  return null;
}

function normalizeIntensity(value: unknown): ProactiveIntensity {
  if (value === 'restrained' || value === 'balanced' || value === 'clingy') {
    return value;
  }
  return 'balanced';
}

function asBoolean(value: unknown, fallback: boolean): boolean {
  return typeof value === 'boolean' ? value : fallback;
}

export function normalizeTtsTextFilter(rawInput: unknown): TtsTextFilterConfig {
  const raw = asRecord(rawInput);
  const customRaw = Array.isArray(raw.custom_regexes) ? raw.custom_regexes : [];
  const customRegexes = customRaw
    .filter((item): item is string => typeof item === 'string')
    .map((item) => item.replace(/\r$/, ''))
    .filter((item) => item.trim().length > 0);

  return {
    enabled: asBoolean(raw.enabled, DEFAULT_TTS_TEXT_FILTER.enabled),
    strip_cn_parens: asBoolean(raw.strip_cn_parens, DEFAULT_TTS_TEXT_FILTER.strip_cn_parens),
    strip_en_parens: asBoolean(raw.strip_en_parens, DEFAULT_TTS_TEXT_FILTER.strip_en_parens),
    strip_cn_quotes: asBoolean(raw.strip_cn_quotes, DEFAULT_TTS_TEXT_FILTER.strip_cn_quotes),
    strip_en_quotes: asBoolean(raw.strip_en_quotes, DEFAULT_TTS_TEXT_FILTER.strip_en_quotes),
    strip_angle_brackets: asBoolean(
      raw.strip_angle_brackets,
      DEFAULT_TTS_TEXT_FILTER.strip_angle_brackets,
    ),
    strip_square_cn: asBoolean(raw.strip_square_cn, DEFAULT_TTS_TEXT_FILTER.strip_square_cn),
    strip_asterisks: asBoolean(raw.strip_asterisks, DEFAULT_TTS_TEXT_FILTER.strip_asterisks),
    preserve_emotion_tags: asBoolean(
      raw.preserve_emotion_tags,
      DEFAULT_TTS_TEXT_FILTER.preserve_emotion_tags,
    ),
    custom_regexes: customRegexes,
  };
}

function normalizeTtsConfig(rawInput: unknown): TtsConfig {
  const outer = asRecord(rawInput);
  const raw = outer.config && typeof outer.config === 'object' ? asRecord(outer.config) : outer;

  return {
    enabled: Boolean(raw.enabled ?? raw.tts_enabled ?? false),
    provider: asString(raw.provider, 'fish_audio') || 'fish_audio',
    base_url: asString(raw.base_url, 'https://api.fish.audio') || 'https://api.fish.audio',
    proxy_url: asString(raw.proxy_url, ''),
    model_id: asString(raw.model_id, 's2.1-pro') || 's2.1-pro',
    format: asString(raw.format, 'ogg') || 'ogg',
    speed: asNumber(raw.speed, 1.0),
    volume: asNumber(raw.volume, 0),
    has_api_key: Boolean(raw.has_api_key ?? raw.has_key ?? false),
    key_hint: asNullableString(raw.key_hint),
    auto_voice_in_phone: Boolean(raw.auto_voice_in_phone ?? false),
    auto_voice_autonomous: Boolean(raw.auto_voice_autonomous ?? false),
    llm_voice_enabled:
      raw.llm_voice_enabled === undefined || raw.llm_voice_enabled === null
        ? true
        : Boolean(raw.llm_voice_enabled),
    llm_voice_cooldown_turns: Math.min(
      20,
      Math.max(0, Math.round(asNumber(raw.llm_voice_cooldown_turns, 2))),
    ),
    llm_voice_max_seconds: Math.min(
      120,
      Math.max(5, Math.round(asNumber(raw.llm_voice_max_seconds, 60))),
    ),
    llm_voice_max_chars: Math.min(
      800,
      Math.max(40, Math.round(asNumber(raw.llm_voice_max_chars, 360))),
    ),
    allow_default_voice_fallback:
      raw.allow_default_voice_fallback === undefined || raw.allow_default_voice_fallback === null
        ? true
        : Boolean(raw.allow_default_voice_fallback),
    cache_max_mb: asNumber(raw.cache_max_mb, 500),
    cache_used_bytes: Math.max(0, asNumber(raw.cache_used_bytes, 0)),
    cache_asset_count: Math.max(0, asNumber(raw.cache_asset_count, 0)),
    text_filter: normalizeTtsTextFilter(raw.text_filter),
  };
}

function normalizeSynthesizeResponse(rawInput: unknown): TtsSynthesizeResponse {
  const raw = asRecord(rawInput);
  const assetId = asString(raw.asset_id || raw.id);
  const audioUrlRaw = asString(raw.audio_url) || (assetId ? `/api/audio/${encodeURIComponent(assetId)}` : '');

  return {
    asset_id: assetId,
    audio_url: audioUrlRaw,
    cached: Boolean(raw.cached),
    format: asString(raw.format, 'ogg') || 'ogg',
    byte_size: Math.max(0, asNumber(raw.byte_size, 0)),
    duration_ms: asNullableNumber(raw.duration_ms),
    used_default_voice:
      raw.used_default_voice === undefined || raw.used_default_voice === null
        ? undefined
        : Boolean(raw.used_default_voice),
  };
}

function normalizeCharacterVoice(rawInput: unknown): CharacterVoiceBinding {
  const raw = asRecord(rawInput);
  const ttsConfig = safeParseObject(raw.tts_config ?? raw.tts_config_json) ?? {};

  return {
    id: asString(raw.id),
    name: asString(raw.name),
    avatar_url: asNullableString(raw.avatar_url),
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
    tts_provider: asString(raw.tts_provider, 'fish_audio') || 'fish_audio',
    tts_voice_id: asNullableString(raw.tts_voice_id),
    tts_config: ttsConfig,
  };
}

function normalizeProactiveConfig(rawInput: unknown): ProactiveConfig {
  const outer = asRecord(rawInput);
  const raw = outer.config && typeof outer.config === 'object' ? asRecord(outer.config) : outer;
  const rawAckTimeout = asNumber(raw.ack_timeout_seconds, 20);
  const ackTimeoutSeconds =
    rawAckTimeout > 0 ? Math.min(300, Math.max(0.05, rawAckTimeout)) : 20;

  return {
    enabled: Boolean(raw.enabled ?? false),
    quiet_start: asString(raw.quiet_start, '23:30') || '23:30',
    quiet_end: asString(raw.quiet_end, '08:00') || '08:00',
    intensity: normalizeIntensity(raw.intensity),
    daily_limit_per_char: Math.max(0, Math.round(asNumber(raw.daily_limit_per_char, 4))),
    unanswered_pause_after: Math.max(1, Math.round(asNumber(raw.unanswered_pause_after, 2))),
    cooldown_minutes: Math.max(0, Math.round(asNumber(raw.cooldown_minutes, 15))),
    persona_judge_min_score: Math.min(100, Math.max(0, Math.round(asNumber(raw.persona_judge_min_score, 70)))),
    native_apk_push_enabled: asBoolean(raw.native_apk_push_enabled, true),
    town_event_push_enabled: asBoolean(raw.town_event_push_enabled, true),
    ack_timeout_seconds: ackTimeoutSeconds,
    ntfy_enabled: Boolean(raw.ntfy_enabled ?? false),
    ntfy_url: asString(raw.ntfy_url, 'http://127.0.0.1:8415'),
    ntfy_topic: asString(raw.ntfy_topic, ''),
    public_base_url: asString(raw.public_base_url, ''),
    has_ntfy_token: Boolean(raw.has_ntfy_token ?? false),
    ntfy_token_hint: asNullableString(raw.ntfy_token_hint),
  };
}

function normalizeProactiveRecord(rawInput: unknown): ProactiveRecord {
  const raw = asRecord(rawInput);
  const judgeParsed = safeParseObject(raw.judge_result ?? raw.judge_result_json);

  return {
    id: Math.round(asNumber(raw.id, 0)),
    character_id: asString(raw.character_id),
    character_name: asNullableString(raw.character_name),
    intent: asString(raw.intent),
    dedupe_key: asString(raw.dedupe_key),
    status: asString(raw.status, 'pending') || 'pending',
    judge_result: judgeParsed as ProactiveJudgeResult | null,
    message_id: asNullableNumber(raw.message_id),
    delivery_channel: asNullableString(raw.delivery_channel),
    fallback_used: Boolean(raw.fallback_used),
    error_text: asNullableString(raw.error_text),
    created_at: asString(raw.created_at),
    updated_at: asString(raw.updated_at),
  };
}

export function buildAudioUrl(assetIdOrUrl: string): string {
  const trimmed = assetIdOrUrl.trim();
  if (!trimmed) return '';
  if (/^https?:\/\//i.test(trimmed) || trimmed.startsWith('/')) {
    return buildApiUrl(trimmed);
  }
  return buildApiUrl(`/api/audio/${encodeURIComponent(trimmed)}`);
}

/**
 * Fallback helper for environments (e.g., cross-origin Capacitor WebView) where
 * <audio src> cannot carry an Authorization Bearer header automatically.
 */
export async function fetchAudioBlobUrl(audioUrl: string, signal?: AbortSignal): Promise<string> {
  const headers = new Headers();
  const token = getStoredToken();
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  const res = await fetch(audioUrl, {
    method: 'GET',
    credentials: 'include',
    cache: 'no-cache',
    headers,
    signal,
  });
  if (!res.ok) {
    throw new Error(`音频加载失败 (HTTP ${res.status})`);
  }
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(2)} MB`;
  return `${(mb / 1024).toFixed(2)} GB`;
}

export async function previewTtsText(
  payload: TtsPreviewTextRequest,
): Promise<TtsPreviewTextResponse> {
  const body: Record<string, unknown> = {
    text: payload.text,
  };
  if (payload.model_id !== undefined && payload.model_id.trim()) {
    body.model_id = payload.model_id.trim();
  }
  if (payload.text_filter !== undefined) {
    body.text_filter = payload.text_filter;
  }

  const raw = asRecord(
    await apiRequest<unknown>('/api/tts/preview-text', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  );
  const processedText = asString(raw.processed_text, '');
  const hasSpeakable =
    typeof raw.has_speakable_content === 'boolean'
      ? raw.has_speakable_content
      : processedText.trim().length > 0;

  return {
    original_text: asString(raw.original_text, payload.text),
    processed_text: processedText,
    has_speakable_content: hasSpeakable,
    model_id: asString(raw.model_id, payload.model_id ?? ''),
  };
}

export const m4Api = {
  // --- TTS ---
  getTtsConfig: async (): Promise<TtsConfig> => {
    const raw = await apiRequest<unknown>('/api/tts/config');
    return normalizeTtsConfig(raw);
  },

  updateTtsConfig: async (payload: TtsConfigUpdatePayload): Promise<TtsConfig> => {
    const raw = await apiRequest<unknown>('/api/tts/config', {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
    return normalizeTtsConfig(raw);
  },

  previewTtsText,

  synthesizeTts: async (payload: TtsSynthesizeRequest): Promise<TtsSynthesizeResponse> => {
    const body: Record<string, unknown> = {};
    if (payload.message_id !== undefined) body.message_id = payload.message_id;
    if (payload.character_id) body.character_id = payload.character_id;
    if (payload.text !== undefined) body.text = payload.text;
    if (payload.voice_id) body.voice_id = payload.voice_id;
    if (
      payload.target_duration_sec !== undefined &&
      Number.isFinite(payload.target_duration_sec) &&
      payload.target_duration_sec > 0
    ) {
      body.target_duration_sec = payload.target_duration_sec;
    }

    const raw = await apiRequest<unknown>('/api/tts/synthesize', {
      method: 'POST',
      body: JSON.stringify(body),
    });
    return normalizeSynthesizeResponse(raw);
  },

  clearAudioCache: async (): Promise<TtsClearCacheResponse> => {
    const raw = asRecord(
      await apiRequest<unknown>('/api/audio/cache', {
        method: 'DELETE',
      }),
    );
    return {
      ok: raw.ok === undefined ? true : Boolean(raw.ok),
      deleted_assets: Math.max(
        0,
        Math.round(asNumber(raw.deleted_assets ?? raw.deleted_count ?? raw.removed_assets, 0)),
      ),
      freed_bytes: Math.max(0, asNumber(raw.freed_bytes ?? raw.cleared_bytes, 0)),
    };
  },

  // --- Character Voice Bindings (direct via /api/characters to preserve 0-collision) ---
  getCharacterVoices: async (): Promise<CharacterVoiceBinding[]> => {
    const raw = await apiRequest<unknown>('/api/characters');
    const outer = asRecord(raw);
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray(outer.characters)
        ? outer.characters
        : Array.isArray(outer.items)
          ? outer.items
          : [];
    return list.map(normalizeCharacterVoice).filter((c) => Boolean(c.id));
  },

  updateCharacterVoice: async (
    characterId: string,
    payload: CharacterVoiceUpdatePayload,
  ): Promise<CharacterVoiceBinding> => {
    const raw = await apiRequest<unknown>(`/api/characters/${encodeURIComponent(characterId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
    const outer = asRecord(raw);
    return normalizeCharacterVoice(outer.character ?? outer);
  },

  // --- Proactive & Push ---
  getProactiveConfig: async (): Promise<ProactiveConfig> => {
    const raw = await apiRequest<unknown>('/api/proactive/config');
    return normalizeProactiveConfig(raw);
  },

  updateProactiveConfig: async (
    payload: ProactiveConfigUpdatePayload,
  ): Promise<ProactiveConfig> => {
    const raw = await apiRequest<unknown>('/api/proactive/config', {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
    return normalizeProactiveConfig(raw);
  },

  getProactiveRecords: async (params?: ProactiveRecordsQuery): Promise<ProactiveRecord[]> => {
    const qs = new URLSearchParams();
    if (params?.character_id) qs.set('character_id', params.character_id);
    if (params?.status) qs.set('status', params.status);
    qs.set('limit', String(params?.limit ?? 50));
    const suffix = qs.toString() ? `?${qs.toString()}` : '';

    const raw = await apiRequest<unknown>(`/api/proactive/records${suffix}`);
    const outer = asRecord(raw);
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray(outer.records)
        ? outer.records
        : Array.isArray(outer.items)
          ? outer.items
          : [];
    return list.map(normalizeProactiveRecord);
  },

  sendProactiveTestPush: async (
    payload?: ProactiveTestPushRequest,
  ): Promise<ProactiveTestPushResponse> => {
    const body: Record<string, unknown> = {};
    if (payload?.character_id) body.character_id = payload.character_id;
    if (payload?.text && payload.text.trim()) body.text = payload.text.trim();

    const raw = asRecord(
      await apiRequest<unknown>('/api/proactive/test-push', {
        method: 'POST',
        body: JSON.stringify(body),
      }),
    );
    return {
      ok: Boolean(raw.ok),
      delivery_channel: asNullableString(raw.delivery_channel),
      status: asString(raw.status, raw.ok ? 'dispatched' : 'failed'),
      error: asNullableString(raw.error ?? raw.error_text),
      record_id: asNullableNumber(raw.record_id),
    };
  },
};
