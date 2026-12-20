import { apiRequest, getApiBase } from '../lib/api';
import type {
  TvConfig,
  TvConfigResponse,
  TvConfigUpdatePayload,
  TvLiveAudioPayload,
  TvLiveFramePayload,
  TvLoadPayload,
  TvMobileCompanionConfig,
  TvReactPayload,
  TvReactResponse,
  TvRoomSession,
  TvSttResult,
  TvSyncPayload,
} from '../lib/tvTypes';

export const DEFAULT_TV_MOBILE_PACKAGES: readonly string[] = [
  'com.ss.android.ugc.aweme',
  'tv.danmaku.bili',
  'com.xingin.xhs',
];

export const DEFAULT_TV_MOBILE_COMPANION: TvMobileCompanionConfig = {
  allowed_packages: [...DEFAULT_TV_MOBILE_PACKAGES],
  floating_bubble_enabled: true,
  capture_interval_sec: 4,
  dwell_debounce_sec: 4,
  internal_audio_enabled: false,
};

export const DEFAULT_TV_CONFIG: TvConfig = {
  enabled: false,
  room_id_by_world: { tide_town: 'home_living' },
  vision_provider_id: null,
  vision_provider_key_id: null,
  vision_model_id: null,
  auto_comment_enabled: false,
  auto_comment_cooldown_sec: 60,
  auto_comment_max_speakers: 1,
  attach_live_frame_to_chat: false,
  local_capture_interval_sec: 8,
  stt_enabled: false,
  stt_provider_id: null,
  stt_provider_key_id: null,
  stt_model_id: null,
  auto_browse_share_enabled: true,
  auto_browse_daily_limit_per_char: 2,
  auto_browse_probability: 0.35,
  mobile_companion: {
    ...DEFAULT_TV_MOBILE_COMPANION,
    allowed_packages: [...DEFAULT_TV_MOBILE_PACKAGES],
  },
};

export type TvLiveAudioResponse = TvSttResult & {
  session?: TvRoomSession;
};

const TV_LONG_TIMEOUT_MS = 60_000;
const TV_CONFIG_DEFAULT_CACHE_TTL_MS = 30_000;

let cachedConfigResponse: TvConfigResponse | null = null;
let cachedConfigTimestamp = 0;
let inflightConfigPromise: Promise<TvConfigResponse> | null = null;
const configListeners = new Set<(res: TvConfigResponse | null) => void>();

function notifyConfigListeners(res: TvConfigResponse | null): void {
  for (const listener of configListeners) {
    try {
      listener(res);
    } catch {
      // Never let a subscriber error break API callers
    }
  }
}

function setCachedConfigResponse(res: TvConfigResponse): void {
  cachedConfigResponse = res;
  cachedConfigTimestamp = Date.now();
  notifyConfigListeners(res);
}

export function getCachedTvConfig(): TvConfigResponse | null {
  return cachedConfigResponse;
}

export function invalidateTvConfigCache(): void {
  cachedConfigResponse = null;
  cachedConfigTimestamp = 0;
  notifyConfigListeners(null);
}

export function subscribeTvConfig(
  listener: (res: TvConfigResponse | null) => void,
): () => void {
  configListeners.add(listener);
  return () => {
    configListeners.delete(listener);
  };
}

function asRecord(val: unknown): Record<string, unknown> {
  return val && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : {};
}

function asOptionalNullableString(val: unknown): string | null {
  if (typeof val !== 'string') return null;
  const trimmed = val.trim();
  return trimmed ? trimmed : null;
}

function clampInt(val: unknown, min: number, max: number, fallback: number): number {
  const num = typeof val === 'number' ? val : typeof val === 'string' && val.trim() ? Number(val) : NaN;
  if (!Number.isFinite(num)) return fallback;
  return Math.min(max, Math.max(min, Math.round(num)));
}

function clampFloat(val: unknown, min: number, max: number, fallback: number): number {
  const num = typeof val === 'number' ? val : typeof val === 'string' && val.trim() ? Number(val) : NaN;
  if (!Number.isFinite(num)) return fallback;
  const clamped = Math.min(max, Math.max(min, num));
  return Math.round(clamped * 100) / 100;
}

function normalizeMobileCompanion(rawInput: unknown): TvMobileCompanionConfig {
  const raw = asRecord(rawInput);
  const rawPackages = Array.isArray(raw.allowed_packages) ? raw.allowed_packages : null;
  let packages: string[];
  if (rawPackages) {
    const seen = new Set<string>();
    packages = [];
    for (const item of rawPackages) {
      const cleaned = typeof item === 'string' ? item.trim() : '';
      if (cleaned && cleaned.length <= 128 && !seen.has(cleaned)) {
        seen.add(cleaned);
        packages.push(cleaned);
      }
      if (packages.length >= 30) break;
    }
  } else {
    packages = [...DEFAULT_TV_MOBILE_PACKAGES];
  }

  return {
    allowed_packages: packages,
    floating_bubble_enabled:
      raw.floating_bubble_enabled === undefined
        ? DEFAULT_TV_MOBILE_COMPANION.floating_bubble_enabled
        : Boolean(raw.floating_bubble_enabled),
    capture_interval_sec: clampInt(
      raw.capture_interval_sec,
      2,
      30,
      DEFAULT_TV_MOBILE_COMPANION.capture_interval_sec,
    ),
    dwell_debounce_sec: clampInt(
      raw.dwell_debounce_sec,
      1,
      15,
      DEFAULT_TV_MOBILE_COMPANION.dwell_debounce_sec,
    ),
    internal_audio_enabled:
      raw.internal_audio_enabled === undefined
        ? DEFAULT_TV_MOBILE_COMPANION.internal_audio_enabled
        : Boolean(raw.internal_audio_enabled),
  };
}

function normalizeRoomMap(rawInput: unknown): Record<string, string> {
  if (!rawInput || typeof rawInput !== 'object' || Array.isArray(rawInput)) {
    return { ...DEFAULT_TV_CONFIG.room_id_by_world };
  }
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(rawInput as Record<string, unknown>)) {
    const wk = k.trim();
    const rv = typeof v === 'string' ? v.trim() : '';
    if (wk && rv) {
      out[wk] = rv;
    }
  }
  return out;
}

export function normalizeTvConfig(rawInput: unknown): TvConfig {
  const raw = asRecord(rawInput);
  return {
    enabled: Boolean(raw.enabled),
    room_id_by_world: normalizeRoomMap(raw.room_id_by_world),
    vision_provider_id: asOptionalNullableString(raw.vision_provider_id),
    vision_provider_key_id: asOptionalNullableString(raw.vision_provider_key_id),
    vision_model_id: asOptionalNullableString(raw.vision_model_id),
    auto_comment_enabled: Boolean(raw.auto_comment_enabled),
    auto_comment_cooldown_sec: clampInt(
      raw.auto_comment_cooldown_sec,
      20,
      300,
      DEFAULT_TV_CONFIG.auto_comment_cooldown_sec,
    ),
    auto_comment_max_speakers: clampInt(
      raw.auto_comment_max_speakers,
      1,
      3,
      DEFAULT_TV_CONFIG.auto_comment_max_speakers,
    ),
    attach_live_frame_to_chat: Boolean(raw.attach_live_frame_to_chat),
    local_capture_interval_sec: clampInt(
      raw.local_capture_interval_sec,
      3,
      60,
      DEFAULT_TV_CONFIG.local_capture_interval_sec,
    ),
    stt_enabled: Boolean(raw.stt_enabled),
    stt_provider_id: asOptionalNullableString(raw.stt_provider_id),
    stt_provider_key_id: asOptionalNullableString(raw.stt_provider_key_id),
    stt_model_id: asOptionalNullableString(raw.stt_model_id),
    auto_browse_share_enabled:
      raw.auto_browse_share_enabled === undefined || raw.auto_browse_share_enabled === null
        ? DEFAULT_TV_CONFIG.auto_browse_share_enabled
        : Boolean(raw.auto_browse_share_enabled),
    auto_browse_daily_limit_per_char: clampInt(
      raw.auto_browse_daily_limit_per_char,
      1,
      5,
      DEFAULT_TV_CONFIG.auto_browse_daily_limit_per_char,
    ),
    auto_browse_probability: clampFloat(
      raw.auto_browse_probability,
      0.05,
      1.0,
      DEFAULT_TV_CONFIG.auto_browse_probability,
    ),
    mobile_companion: normalizeMobileCompanion(raw.mobile_companion),
  };
}

export function normalizeTvConfigResponse(rawInput: unknown): TvConfigResponse {
  const raw = asRecord(rawInput);
  const config = normalizeTvConfig(raw.config ?? raw);
  const activeWorldId =
    typeof raw.active_world_id === 'string' && raw.active_world_id.trim()
      ? raw.active_world_id.trim()
      : 'tide_town';
  const activeRoomId =
    asOptionalNullableString(raw.active_room_id) ?? config.room_id_by_world[activeWorldId] ?? null;

  return {
    config,
    active_world_id: activeWorldId,
    active_room_id: activeRoomId,
    active_room_valid: Boolean(raw.active_room_valid),
    active_room_label: asOptionalNullableString(raw.active_room_label),
    missing_room_warning: asOptionalNullableString(raw.missing_room_warning),
  };
}

function unwrapSession(rawInput: unknown): TvRoomSession {
  const raw = asRecord(rawInput);
  if (raw.session && typeof raw.session === 'object' && !Array.isArray(raw.session)) {
    return raw.session as TvRoomSession;
  }
  return rawInput as TvRoomSession;
}

function buildRoomQuery(roomId: string, worldId?: string | null): string {
  const qs = new URLSearchParams();
  qs.set('room_id', roomId);
  if (worldId && worldId.trim()) {
    qs.set('world_id', worldId.trim());
  }
  return qs.toString();
}

function buildRoomTargetBody(
  roomId: string,
  worldId?: string | null,
): { room_id: string; world_id?: string } {
  const body: { room_id: string; world_id?: string } = { room_id: roomId };
  if (worldId && worldId.trim()) {
    body.world_id = worldId.trim();
  }
  return body;
}

/**
 * Resolve a TV media URL (cover or stream) against the configured API base URL
 * for Capacitor / custom backend setups.
 *
 * Security invariant: TV media URLs carry short-lived HMAC capability tokens inside
 * the path (`/api/tv/cover/{media_token}` / `/api/tv/stream/{media_token}`), so we
 * NEVER append the user's primary session auth token as a query parameter.
 */
export function resolveTvMediaUrl(url: string | null | undefined): string | null {
  if (typeof url !== 'string') return null;
  const trimmed = url.trim();
  if (!trimmed) return null;
  if (/^(?:blob:|data:|https?:\/\/|\/\/)/i.test(trimmed)) {
    return trimmed;
  }
  const normalized = trimmed.startsWith('/') ? trimmed : `/${trimmed}`;
  const base = getApiBase();
  return base ? `${base}${normalized}` : normalized;
}

export async function getTvConfig(): Promise<TvConfigResponse> {
  const raw = await apiRequest<unknown>('/api/tv/config');
  const normalized = normalizeTvConfigResponse(raw);
  setCachedConfigResponse(normalized);
  return normalized;
}

/**
 * Lightweight coalesced config getter for ambient indicators (e.g. PlaceRoomsView room badge).
 * Deduplicates concurrent requests and respects a short TTL unless forced or worldId changed.
 */
export async function getTvConfigCached(opts?: {
  force?: boolean;
  maxAgeMs?: number;
  expectedWorldId?: string | null;
}): Promise<TvConfigResponse> {
  const maxAgeMs = opts?.maxAgeMs ?? TV_CONFIG_DEFAULT_CACHE_TTL_MS;
  const expectedWorldId = opts?.expectedWorldId?.trim() || null;
  const worldMatches =
    !expectedWorldId ||
    !cachedConfigResponse ||
    cachedConfigResponse.active_world_id === expectedWorldId;

  if (
    !opts?.force &&
    cachedConfigResponse &&
    worldMatches &&
    Date.now() - cachedConfigTimestamp < maxAgeMs
  ) {
    return cachedConfigResponse;
  }

  if (inflightConfigPromise) {
    return inflightConfigPromise;
  }

  inflightConfigPromise = getTvConfig().finally(() => {
    inflightConfigPromise = null;
  });
  return inflightConfigPromise;
}

export async function updateTvConfig(
  payload: TvConfigUpdatePayload,
): Promise<TvConfigResponse> {
  const raw = await apiRequest<unknown>('/api/tv/config', {
    method: 'PUT',
    body: JSON.stringify(payload),
  });
  const normalized = normalizeTvConfigResponse(raw);
  setCachedConfigResponse(normalized);
  return normalized;
}

export async function getTvSession(
  roomId: string,
  worldId?: string | null,
): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>(`/api/tv/session?${buildRoomQuery(roomId, worldId)}`);
  return unwrapSession(raw);
}

export async function openTv(
  roomId: string,
  worldId?: string | null,
): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>('/api/tv/open', {
    method: 'POST',
    body: JSON.stringify(buildRoomTargetBody(roomId, worldId)),
  });
  return unwrapSession(raw);
}

export async function closeTv(
  roomId: string,
  worldId?: string | null,
): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>('/api/tv/close', {
    method: 'POST',
    body: JSON.stringify(buildRoomTargetBody(roomId, worldId)),
  });
  return unwrapSession(raw);
}

export async function loadTvMedia(payload: TvLoadPayload): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>('/api/tv/load', {
    method: 'POST',
    body: JSON.stringify(payload),
    timeoutMs: TV_LONG_TIMEOUT_MS,
  });
  return unwrapSession(raw);
}

export async function enqueueTvMedia(payload: TvLoadPayload): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>('/api/tv/queue', {
    method: 'POST',
    body: JSON.stringify({ ...payload, enqueue_only: true }),
    timeoutMs: TV_LONG_TIMEOUT_MS,
  });
  return unwrapSession(raw);
}

export async function removeTvQueueItem(
  itemId: string,
  roomId: string,
  worldId?: string | null,
): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>(
    `/api/tv/queue/${encodeURIComponent(itemId)}?${buildRoomQuery(roomId, worldId)}`,
    {
      method: 'DELETE',
    },
  );
  return unwrapSession(raw);
}

export async function nextTvQueueItem(
  roomId: string,
  worldId?: string | null,
): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>('/api/tv/queue/next', {
    method: 'POST',
    body: JSON.stringify(buildRoomTargetBody(roomId, worldId)),
    timeoutMs: TV_LONG_TIMEOUT_MS,
  });
  return unwrapSession(raw);
}

export async function syncTvState(payload: TvSyncPayload): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>('/api/tv/sync', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return unwrapSession(raw);
}

export async function ingestTvLiveFrame(
  payload: TvLiveFramePayload,
): Promise<TvRoomSession> {
  const raw = await apiRequest<unknown>('/api/tv/live/frame', {
    method: 'POST',
    body: JSON.stringify(payload),
    timeoutMs: TV_LONG_TIMEOUT_MS,
  });
  return unwrapSession(raw);
}

export async function ingestTvLiveAudio(
  payload: TvLiveAudioPayload,
): Promise<TvLiveAudioResponse> {
  const raw = await apiRequest<unknown>('/api/tv/live/audio', {
    method: 'POST',
    body: JSON.stringify(payload),
    timeoutMs: TV_LONG_TIMEOUT_MS,
  });
  const outer = asRecord(raw);
  const sttObj =
    outer.stt && typeof outer.stt === 'object' && !Array.isArray(outer.stt)
      ? asRecord(outer.stt)
      : outer;
  const rawStatus = sttObj.status;
  const status: TvSttResult['status'] =
    rawStatus === 'ok' ||
    rawStatus === 'unavailable' ||
    rawStatus === 'empty' ||
    rawStatus === 'error'
      ? rawStatus
      : 'error';
  const session =
    outer.session && typeof outer.session === 'object' && !Array.isArray(outer.session)
      ? (outer.session as TvRoomSession)
      : undefined;

  return {
    status,
    text: typeof sttObj.text === 'string' ? sttObj.text : '',
    reason: asOptionalNullableString(sttObj.reason),
    provider_id: asOptionalNullableString(sttObj.provider_id),
    model_id: asOptionalNullableString(sttObj.model_id),
    ...(session ? { session } : {}),
  };
}

export async function triggerTvReact(payload: TvReactPayload): Promise<TvReactResponse> {
  const raw = await apiRequest<unknown>('/api/tv/react', {
    method: 'POST',
    body: JSON.stringify(payload),
    timeoutMs: TV_LONG_TIMEOUT_MS,
  });
  const obj = asRecord(raw);
  return {
    status: obj.status === 'triggered' ? 'triggered' : 'skipped',
    reason: asOptionalNullableString(obj.reason),
    session: unwrapSession(obj.session ?? obj),
    speakers: Array.isArray(obj.speakers)
      ? obj.speakers.filter((item): item is string => typeof item === 'string')
      : undefined,
  };
}

export const tvApi = {
  getConfig: getTvConfig,
  getConfigCached: getTvConfigCached,
  getCachedConfig: getCachedTvConfig,
  invalidateConfigCache: invalidateTvConfigCache,
  subscribeConfig: subscribeTvConfig,
  updateConfig: updateTvConfig,
  getSession: getTvSession,
  open: openTv,
  close: closeTv,
  load: loadTvMedia,
  enqueue: enqueueTvMedia,
  removeQueueItem: removeTvQueueItem,
  nextQueueItem: nextTvQueueItem,
  sync: syncTvState,
  ingestLiveFrame: ingestTvLiveFrame,
  ingestLiveAudio: ingestTvLiveAudio,
  react: triggerTvReact,
  resolveMediaUrl: resolveTvMediaUrl,
};
