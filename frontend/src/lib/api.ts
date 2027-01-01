import { normalizeChatAssistPreset } from './chatAssistPresets';
import { normalizeAirRelayConfig } from './chatStreamMerge';
import { DEFAULT_NATIVE_API_BASE } from './serverPresets';
import { isProviderProtocol } from './providerProtocolHelpers';
import { parseTransitPhaseFields } from './transitPhase';
import type {
  ActiveChatDraft,
  ActiveChatGenerationsResponse,
  ApiErrorBody,
  AuthMeResponse,
  AuthSessionItem,
  AuthSessionsResponse,
  BackgroundTickResult,
  ChangePasswordPayload,
  ChangePasswordResponse,
  Character,
  CharacterBondBookResponse,
  CharacterCoreCard,
  CharacterDefaultRoutine,
  CharacterExportBundle,
  CharacterImportCardResponse,
  CharacterRefImageOptions,
  CharacterTransit,
  CharacterTtsConfig,
  CharacterUpsertPayload,
  CharReferenceStatusFields,
  ChatAssistRequest,
  ChatAssistResponse,
  ChatAttachment,
  ChatSearchResultItem,
  CoreCardUpsertPayload,
  CurrentOutfit,
  FloorItemInput,
  FloorplanAssetResponse,
  FridgeNoteCreateResponse,
  FridgeNoteDeleteResponse,
  FridgeNotesResponse,
  GenerateCharacterRefImagePayload,
  GenerateCharacterRefImageResponse,
  GenerateMessageImageResponse,
  HolidayOverrideValue,
  ImportantDateItem,
  LlmCallTrace,
  LlmStatsResponse,
  LoginRequest,
  LoginResponse,
  MapAssetRole,
  MapAssetUploadResponse,
  MapBgMode,
  MapCharacterBrief,
  MapConfig,
  MapConfigUpdatePayload,
  MemoirBackstageItem,
  MemoirBookmarkItem,
  MemoirDayGroup,
  MemoirDiaryItem,
  MemoirImageItem,
  MemoirOutfitItem,
  MemoirResponse,
  MemoirTvWatchItem,
  MemoryBlockedCandidate,
  MemoryItem,
  MemoryRecallCandidate,
  MemoryRecallTestResult,
  MemoryReindexResult,
  MemorySummarizeResult,
  MemoryUndoResult,
  MemoryUpsertPayload,
  MessageBookmarkItem,
  MessageReplyTo,
  ModelRoute,
  ModelRouteTestPayload,
  ModelRouteTestPurpose,
  ModelRouteTestResult,
  ProviderModelTestPayload,
  ProviderModelTestResult,
  ProviderProtocol,
  MultiCharReplyMode,
  PhoneChannelSummary,
  PhoneReadResponse,
  PhoneSummariesResponse,
  PlaceCreatePayload,
  PlaceDetailResponse,
  PlaceFloor,
  PlaceFloorsUpdateResponse,
  PlaceRoomDetail,
  PlacesResponse,
  PlaceUpdatePayload,
  PromptManifest,
  PromptSlot,
  Provider,
  ProviderKeyGroup,
  ProviderKeyGroupCreatePayload,
  ProviderKeyGroupDeleteResponse,
  ProviderKeyGroupMutationResponse,
  ProviderKeyGroupUpdatePayload,
  ProviderProbeResponse,
  ProviderUpsertPayload,
  Room,
  RoomCreatePayload,
  RoomRole,
  RoomUpdatePayload,
  ScheduleInvitePayload,
  ScheduleInviteResponse,
  ScheduleMergeHourPayload,
  ScheduleResponse,
  ScheduleRevision,
  ScheduleRevisionSnapshot,
  ScheduleSlot,
  ScheduleSlotPatchPayload,
  ScheduleSplitHourPayload,
  SleepState,
  StopChatGenerationResponse,
  StorageStatusResponse,
  SystemConfig,
  SystemConfigPatch,
  SystemReadinessResponse,
  TimeOfDay,
  TimelineMessage,
  TimelineMessageMetadata,
  TvShareMetadata,
  TownDigestCharacter,
  TownDigestResponse,
  TownMapPlace,
  TownMapResponse,
  TownPlace,
  TransitWaypoint,
  UpcomingDateItem,
  UserPersona,
  UserRefImageDeleteResponse,
  UserRefImageMutationResponse,
  UserRefImageUploadOptions,
  WakeInPersonRoomPayload,
  WakeInPersonRoomResponse,
  WardrobeImageStyle,
  WeatherDigestFields,
  WeatherEffectiveView as BaseWeatherEffectiveView,
  WeatherLocation,
  WeatherMode,
  WeatherOverride,
  WeatherTodayCurve,
  LocalWeatherConfig,
  LocalWeatherConfigUpdatePayload,
  LocalWeatherOverridePayload,
  LocalWeatherResponse as BaseLocalWeatherResponse,
  WardrobeItem,
  WorldbookDroppedItem,
  WorldbookEntry,
  WorldbookEntryUpsertPayload,
  WorldbookExportPayload,
  WorldbookImportResult,
  WorldbookInsertionSlot,
  WorldbookMatchedEntry,
  WorldbookSecondaryLogic,
  WorldbookTestRequest,
  WorldbookTestResult,
  WorldbookTriggerMode,
  WorldScope,
  WorldSummary,
} from './types';
import { isValidRoomRole, resolveWorldThemeKey } from './worldThemes';

declare global {
  interface Window {
    __RP_INFLIGHT_FETCHES__?: number;
    __RP_TOTAL_FETCHES__?: number;
  }
}

if (typeof window !== 'undefined') {
  if (typeof window.__RP_INFLIGHT_FETCHES__ !== 'number') {
    window.__RP_INFLIGHT_FETCHES__ = 0;
  }
  if (typeof window.__RP_TOTAL_FETCHES__ !== 'number') {
    window.__RP_TOTAL_FETCHES__ = 0;
  }
}

const API_BASE_STORAGE_KEY = 'rp_town_api_base';
const TOKEN_STORAGE_KEY = 'rp_town_auth_token';

export { DEFAULT_NATIVE_API_BASE };

const INVALID_SERVER_RESPONSE_MESSAGE =
  '连接到的地址返回的不是潮汐小镇服务端数据，请检查服务器地址设置';

const MEDIA_ASSET_PATH_RE =
  /^\/api\/(?:map\/assets|characters\/assets|system\/user-persona\/assets|image-gen\/assets|wardrobe\/assets|chat\/uploads|audio)\/[^/?#]+$/;
const APP_RELEASE_DOWNLOAD_PATH = '/api/app/android/download';

let unauthorizedHandler: (() => void) | null = null;

export function setUnauthorizedHandler(fn: (() => void) | null): void {
  unauthorizedHandler = fn;
}

export function isCapacitorNative(): boolean {
  if (typeof window === 'undefined') return false;
  const cap = (window as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor;
  try {
    return Boolean(cap?.isNativePlatform?.());
  } catch {
    return false;
  }
}

export function getApiBase(): string {
  const nativeFallback = isCapacitorNative() ? DEFAULT_NATIVE_API_BASE : '';
  try {
    const raw = localStorage.getItem(API_BASE_STORAGE_KEY);
    if (raw === null) return nativeFallback;
    const cleaned = raw.trim().replace(/\/+$/, '');
    return cleaned || nativeFallback;
  } catch {
    return nativeFallback;
  }
}

export function setApiBase(url: string): void {
  const cleaned = url.trim().replace(/\/+$/, '');
  try {
    if (!cleaned) {
      localStorage.removeItem(API_BASE_STORAGE_KEY);
    } else {
      localStorage.setItem(API_BASE_STORAGE_KEY, cleaned);
    }
  } catch {
    // ignore storage errors
  }
}

export function getStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (!token) {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
    } else {
      localStorage.setItem(TOKEN_STORAGE_KEY, token);
    }
  } catch {
    // ignore
  }
}

export function isMediaAssetPath(pathname: string): boolean {
  if (!pathname) return false;
  const cleanPath = pathname.split(/[?#]/, 1)[0];
  return cleanPath === APP_RELEASE_DOWNLOAD_PATH || MEDIA_ASSET_PATH_RE.test(cleanPath);
}

function appendMediaToken(url: string, pathname: string): string {
  if (!isMediaAssetPath(pathname)) return url;
  const token = getStoredToken()?.trim();
  if (!token) return url;

  const hashIdx = url.indexOf('#');
  const withoutHash = hashIdx >= 0 ? url.slice(0, hashIdx) : url;
  const hashPart = hashIdx >= 0 ? url.slice(hashIdx) : '';
  const queryIdx = withoutHash.indexOf('?');
  const queryStr = queryIdx >= 0 ? withoutHash.slice(queryIdx + 1) : '';
  if (queryStr && /(?:^|&)token(?:=|&|$)/i.test(queryStr)) {
    return url;
  }

  const sep = queryIdx < 0 ? '?' : queryStr === '' || queryStr.endsWith('&') ? '' : '&';
  return `${withoutHash}${sep}token=${encodeURIComponent(token)}${hashPart}`;
}

function buildRequestUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) return path;
  const base = getApiBase();
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${base}${normalized}`;
}

export function buildApiUrl(path: string): string {
  if (/^(?:blob:|data:)/i.test(path)) return path;
  const base = getApiBase();
  if (/^https?:\/\//i.test(path)) {
    if (!base) return path;
    try {
      const targetUrl = new URL(path);
      const baseUrl = new URL(base);
      if (targetUrl.origin !== baseUrl.origin) return path;
      const basePrefix = baseUrl.pathname.replace(/\/+$/, '');
      const relPathname =
        basePrefix && targetUrl.pathname.startsWith(`${basePrefix}/`)
          ? targetUrl.pathname.slice(basePrefix.length)
          : targetUrl.pathname;
      return appendMediaToken(path, relPathname);
    } catch {
      return path;
    }
  }
  const normalized = path.startsWith('/') ? path : `/${path}`;
  const fullUrl = `${base}${normalized}`;
  if (!base) return fullUrl;
  return appendMediaToken(fullUrl, normalized);
}

function looksLikeHtmlDocument(text: string): boolean {
  const trimmed = text.trimStart();
  return /^<!doctype\b/i.test(trimmed) || /^<html\b/i.test(trimmed);
}

export class ApiError extends Error {
  status: number;
  code: string;
  detail?: unknown;

  constructor(status: number, code: string, message: string, detail?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

function beginFetch(): void {
  if (typeof window !== 'undefined') {
    window.__RP_INFLIGHT_FETCHES__ = (window.__RP_INFLIGHT_FETCHES__ ?? 0) + 1;
    window.__RP_TOTAL_FETCHES__ = (window.__RP_TOTAL_FETCHES__ ?? 0) + 1;
  }
}

function endFetch(): void {
  if (typeof window !== 'undefined') {
    window.__RP_INFLIGHT_FETCHES__ = Math.max(0, (window.__RP_INFLIGHT_FETCHES__ ?? 1) - 1);
  }
}

function buildHeaders(extra?: HeadersInit, isJson = true): Headers {
  const headers = new Headers(extra);
  if (isJson && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const token = getStoredToken();
  if (token && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  return headers;
}

async function parseErrorResponse(res: Response): Promise<ApiError> {
  let code = `HTTP_${res.status}`;
  let message = res.statusText || `请求失败 (${res.status})`;
  let detail: unknown = undefined;

  try {
    const text = await res.text();
    if (text) {
      try {
        const data = JSON.parse(text) as Record<string, unknown>;
        if (data && typeof data === 'object') {
          const errObj = data.error as Partial<ApiErrorBody> | undefined;
          if (errObj && typeof errObj === 'object') {
            if (typeof errObj.code === 'string' && errObj.code) code = errObj.code;
            if (typeof errObj.message === 'string' && errObj.message) message = errObj.message;
            detail = errObj.detail;
          } else if (typeof data.detail === 'string') {
            message = data.detail;
          } else if (data.detail && typeof data.detail === 'object') {
            const d = data.detail as Record<string, unknown>;
            if (typeof d.code === 'string') code = d.code;
            if (typeof d.message === 'string') message = d.message;
            detail = d;
          } else if (typeof data.message === 'string') {
            message = data.message;
          }
        }
      } catch {
        message = text.slice(0, 240);
      }
    }
  } catch {
    // ignore read error
  }

  return new ApiError(res.status, code, message, detail);
}

const DEFAULT_REQUEST_TIMEOUT_MS = 30_000;
const DEFAULT_SSE_IDLE_TIMEOUT_MS = 180_000;
const UPLOAD_REQUEST_TIMEOUT_MS = 90_000;
export const LONG_REQUEST_TIMEOUT_MS = 180_000;

export interface RequestOptions extends RequestInit {
  skipAuthCallback?: boolean;
  isFormData?: boolean;
  /** Per-request timeout in ms (defaults to 30_000; pass 0 or Infinity to disable). */
  timeoutMs?: number;
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const {
    skipAuthCallback,
    isFormData,
    headers,
    timeoutMs,
    signal: externalSignal,
    ...rest
  } = options;
  const effectiveTimeout = timeoutMs === undefined ? DEFAULT_REQUEST_TIMEOUT_MS : timeoutMs;
  const useTimeout =
    typeof effectiveTimeout === 'number' &&
    Number.isFinite(effectiveTimeout) &&
    effectiveTimeout > 0;

  const controller = useTimeout || externalSignal ? new AbortController() : null;
  let timedOut = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const onExternalAbort = () => {
    controller?.abort(externalSignal?.reason);
  };

  if (controller && externalSignal) {
    if (externalSignal.aborted) {
      controller.abort(externalSignal.reason);
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }
  if (controller && useTimeout) {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, effectiveTimeout);
  }

  beginFetch();
  try {
    const res = await fetch(buildRequestUrl(path), {
      ...rest,
      credentials: 'include',
      headers: buildHeaders(headers, !isFormData && rest.body !== undefined),
      signal: controller ? controller.signal : undefined,
    });

    if (res.status === 401 && !skipAuthCallback && unauthorizedHandler) {
      unauthorizedHandler();
    }

    if (!res.ok) {
      throw await parseErrorResponse(res);
    }

    if (res.status === 204) {
      return undefined as T;
    }

    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    if (contentType.includes('text/html')) {
      throw new ApiError(0, 'INVALID_SERVER_RESPONSE', INVALID_SERVER_RESPONSE_MESSAGE);
    }

    if (!contentType.includes('application/json')) {
      const txt = await res.text();
      if (!txt) return undefined as T;
      if (looksLikeHtmlDocument(txt)) {
        throw new ApiError(0, 'INVALID_SERVER_RESPONSE', INVALID_SERVER_RESPONSE_MESSAGE);
      }
      try {
        return JSON.parse(txt) as T;
      } catch {
        throw new ApiError(0, 'INVALID_SERVER_RESPONSE', INVALID_SERVER_RESPONSE_MESSAGE);
      }
    }

    try {
      return (await res.json()) as T;
    } catch {
      throw new ApiError(0, 'INVALID_SERVER_RESPONSE', INVALID_SERVER_RESPONSE_MESSAGE);
    }
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (timedOut) {
      throw new ApiError(0, 'TIMEOUT', '请求超时，请检查网络或服务器连接后重试');
    }
    if (externalSignal?.aborted) {
      if (
        (err instanceof DOMException && err.name === 'AbortError') ||
        (err instanceof Error && err.name === 'AbortError') ||
        (externalSignal.reason !== undefined && err === externalSignal.reason)
      ) {
        throw err;
      }
    }
    const msg = err instanceof Error ? err.message : '网络连接失败';
    throw new ApiError(0, 'NETWORK_ERROR', `无法连接服务器：${msg}`);
  } finally {
    if (timer !== null) clearTimeout(timer);
    if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
    endFetch();
  }
}

export interface SseEvent {
  type: string;
  data: Record<string, unknown>;
}

export async function apiStreamSSE(
  path: string,
  body: unknown,
  onEvent: (evt: SseEvent) => void,
  signal?: AbortSignal,
  idleTimeoutMs = DEFAULT_SSE_IDLE_TIMEOUT_MS,
): Promise<void> {
  const useIdleTimeout =
    typeof idleTimeoutMs === 'number' && Number.isFinite(idleTimeoutMs) && idleTimeoutMs > 0;
  const controller = new AbortController();
  let timedOut = false;
  let idleTimer: ReturnType<typeof setTimeout> | null = null;
  let activeReader: ReadableStreamDefaultReader<Uint8Array> | null = null;

  const clearIdleTimer = () => {
    if (idleTimer !== null) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
  };
  const armIdleTimer = () => {
    clearIdleTimer();
    if (!useIdleTimeout) return;
    idleTimer = setTimeout(() => {
      timedOut = true;
      controller.abort();
      if (activeReader) {
        void activeReader.cancel().catch(() => {});
      }
    }, idleTimeoutMs);
  };

  const onExternalAbort = () => {
    controller.abort(signal?.reason);
  };
  if (signal) {
    if (signal.aborted) {
      return;
    }
    signal.addEventListener('abort', onExternalAbort, { once: true });
  }

  beginFetch();
  armIdleTimer();
  try {
    const res = await fetch(buildRequestUrl(path), {
      method: 'POST',
      credentials: 'include',
      headers: buildHeaders({ Accept: 'text/event-stream' }, true),
      body: JSON.stringify(body),
      signal: controller.signal,
    });

    if (res.status === 401 && unauthorizedHandler) {
      unauthorizedHandler();
    }

    if (!res.ok) {
      throw await parseErrorResponse(res);
    }

    if (!res.body) {
      throw new ApiError(res.status, 'EMPTY_STREAM', '服务端未返回流式数据');
    }

    const reader = res.body.getReader();
    activeReader = reader;
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    const emitFrame = (rawFrame: string) => {
      const trimmed = rawFrame.trim();
      if (!trimmed) return;
      let eventName = '';
      const dataLines: string[] = [];
      for (const line of trimmed.split(/\r?\n/)) {
        if (line.startsWith(':')) continue;
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;
      const joined = dataLines.join('\n').trim();
      if (!joined || joined === '[DONE]') return;
      try {
        const parsed = JSON.parse(joined) as Record<string, unknown>;
        const inferredType =
          (typeof parsed.type === 'string' && parsed.type) ||
          (typeof parsed.event === 'string' && parsed.event) ||
          eventName ||
          'message';
        onEvent({ type: inferredType, data: parsed });
      } catch {
        onEvent({ type: eventName || 'message', data: { raw: joined } });
      }
    };

    while (true) {
      armIdleTimer();
      const { value, done } = await reader.read();
      if (timedOut) {
        throw new ApiError(0, 'STREAM_TIMEOUT', '流式响应长时间无数据，连接已自动中断');
      }
      if (done) {
        buffer += decoder.decode();
        break;
      }
      armIdleTimer();
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? '';
      for (const part of parts) {
        emitFrame(part);
      }
    }

    if (timedOut) {
      throw new ApiError(0, 'STREAM_TIMEOUT', '流式响应长时间无数据，连接已自动中断');
    }

    if (buffer.trim()) {
      emitFrame(buffer);
    }
  } catch (err) {
    if (timedOut) {
      throw new ApiError(0, 'STREAM_TIMEOUT', '流式响应长时间无数据，连接已自动中断');
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      return;
    }
    if (err instanceof ApiError) throw err;
    const msg = err instanceof Error ? err.message : '流式连接中断';
    throw new ApiError(0, 'STREAM_ERROR', msg);
  } finally {
    clearIdleTimer();
    if (signal) signal.removeEventListener('abort', onExternalAbort);
    if (activeReader) {
      try {
        activeReader.releaseLock();
      } catch {
        // ignore release lock errors
      }
      activeReader = null;
    }
    endFetch();
  }
}

// --- Normalizers (resilient against wrapped or direct JSON responses) ---

function safeParseJson<T>(val: unknown, fallback: T): T {
  if (val === null || val === undefined) return fallback;
  if (typeof val === 'string') {
    try {
      return JSON.parse(val) as T;
    } catch {
      return fallback;
    }
  }
  return val as T;
}

function asOptionalNumber(val: unknown): number | undefined {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string' && val.trim() !== '') {
    const parsed = Number(val);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function asOptionalNullableBoolean(val: unknown): boolean | null | undefined {
  if (val === undefined) return undefined;
  if (val === null) return null;
  if (typeof val === 'boolean') return val;
  if (val === 1 || val === 'true') return true;
  if (val === 0 || val === 'false') return false;
  return undefined;
}

function asOptionalNullableString(val: unknown): string | null | undefined {
  if (val === undefined) return undefined;
  if (val === null) return null;
  if (typeof val === 'string') {
    const trimmed = val.trim();
    return trimmed ? trimmed : null;
  }
  return undefined;
}

/**
 * Extract character-reference execution metadata from an attachment or gallery record,
 * preferring top-level fields and falling back to nested `params` / `params_json`.
 */
export function extractCharReferenceFields(
  raw: Record<string, unknown>,
): CharReferenceStatusFields {
  const parsedParams = safeParseJson<unknown>(raw.params ?? raw.params_json, null);
  const params =
    parsedParams && typeof parsedParams === 'object' && !Array.isArray(parsedParams)
      ? (parsedParams as Record<string, unknown>)
      : null;

  const pick = (key: string): unknown => {
    const top = raw[key];
    if (top !== undefined && top !== null) return top;
    if (params && params[key] !== undefined && params[key] !== null) {
      return params[key];
    }
    return top !== undefined ? top : params?.[key];
  };

  const used = asOptionalNullableBoolean(pick('char_reference_used'));
  const degraded = asOptionalNullableBoolean(pick('char_reference_degraded'));
  const mode = asOptionalNullableString(pick('char_reference_mode'));
  const reason = asOptionalNullableString(pick('char_reference_degrade_reason'));

  const out: CharReferenceStatusFields = {};
  if (used !== undefined) out.char_reference_used = used;
  if (typeof degraded === 'boolean') out.char_reference_degraded = degraded;
  if (mode !== undefined) out.char_reference_mode = mode;
  if (reason !== undefined) out.char_reference_degrade_reason = reason;
  return out;
}

function mergeCharReferenceFields(
  primary: CharReferenceStatusFields,
  fallback: CharReferenceStatusFields,
): CharReferenceStatusFields {
  const pick = <K extends keyof CharReferenceStatusFields>(key: K) => {
    const a = primary[key];
    if (a !== undefined && a !== null) return a;
    const b = fallback[key];
    if (b !== undefined && b !== null) return b;
    return a !== undefined ? a : b;
  };
  const used = pick('char_reference_used');
  const degraded = pick('char_reference_degraded');
  const mode = pick('char_reference_mode');
  const reason = pick('char_reference_degrade_reason');
  const out: CharReferenceStatusFields = {};
  if (used !== undefined) out.char_reference_used = used;
  if (typeof degraded === 'boolean') out.char_reference_degraded = degraded;
  if (mode !== undefined) out.char_reference_mode = mode;
  if (reason !== undefined) out.char_reference_degrade_reason = reason;
  return out;
}

function asStringArray(val: unknown): string[] {
  const parsed = safeParseJson<unknown>(val, []);
  if (!Array.isArray(parsed)) return [];
  return parsed.map((x) => (typeof x === 'string' ? x : String(x ?? ''))).filter((x) => x !== '');
}

function asNumberArray(val: unknown): number[] {
  const parsed = safeParseJson<unknown>(val, []);
  if (!Array.isArray(parsed)) return [];
  return parsed
    .map((x) => Number(x))
    .filter((n) => Number.isFinite(n));
}

function normalizeTrace(raw: Record<string, unknown>): LlmCallTrace {
  const manifest = safeParseJson<PromptManifest>(
    raw.manifest ?? raw.manifest_json,
    {},
  );
  const wireRequest = safeParseJson<Record<string, unknown>>(
    raw.wire_request ?? raw.wire_request_json,
    {},
  );
  const wireMeta = safeParseJson<Record<string, unknown>>(
    raw.wire_response_meta,
    {},
  );
  return {
    id: String(raw.id ?? ''),
    purpose: String(raw.purpose ?? 'chat_main'),
    character_id: (raw.character_id as string | null) ?? null,
    provider_id: (raw.provider_id as string | null) ?? null,
    model_id: (raw.model_id as string | null) ?? null,
    manifest,
    wire_request: wireRequest,
    wire_response_meta: wireMeta,
    status: String(raw.status ?? 'ok'),
    created_at: String(raw.created_at ?? ''),
  };
}

export function normalizeChatAttachment(raw: unknown): ChatAttachment | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const a = raw as Record<string, unknown>;
  const id = String(a.id ?? a.asset_id ?? '').trim();
  const rawUrl = typeof a.url === 'string' ? a.url.trim() : '';
  const url = rawUrl || (id ? `/api/chat/uploads/${id}` : '');
  if (!id && !url) return null;
  return {
    id: id || url,
    path: typeof a.path === 'string' ? a.path : undefined,
    mime: String(a.mime ?? a.mime_type ?? 'image/png'),
    bytes: asOptionalNumber(a.bytes ?? a.byte_size) ?? 0,
    sha256: typeof a.sha256 === 'string' ? a.sha256 : undefined,
    filename: typeof a.filename === 'string' ? a.filename : undefined,
    url,
    width: asOptionalNumber(a.width),
    height: asOptionalNumber(a.height),
    source: typeof a.source === 'string' && a.source.trim() ? a.source.trim() : undefined,
    mode: typeof a.mode === 'string' && a.mode.trim() ? a.mode.trim() : undefined,
    image_prompt:
      typeof a.image_prompt === 'string' && a.image_prompt.trim()
        ? a.image_prompt.trim()
        : undefined,
    seed: asOptionalNumber(a.seed),
    ...extractCharReferenceFields(a),
  };
}

export function normalizeMessageReplyTo(raw: unknown): MessageReplyTo | null {
  const parsed = safeParseJson<unknown>(raw, null);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return null;
  }
  const obj = parsed as Record<string, unknown>;
  const id = asOptionalNumber(obj.id ?? obj.message_id);
  if (id === undefined || id <= 0) {
    return null;
  }
  const recalled = Boolean(obj.recalled ?? obj.recalled_at);
  const rawExcerpt =
    typeof obj.excerpt === 'string'
      ? obj.excerpt
      : typeof obj.content_excerpt === 'string'
        ? obj.content_excerpt
        : '';
  const excerpt = recalled ? '' : rawExcerpt;
  const rawCount = asOptionalNumber(obj.attachment_count);
  const attachmentCount = recalled
    ? 0
    : rawCount !== undefined
      ? Math.max(0, Math.round(rawCount))
      : obj.has_attachments
        ? 1
        : 0;
  const hasAttachments = recalled
    ? false
    : obj.has_attachments !== undefined
      ? Boolean(obj.has_attachments)
      : attachmentCount > 0;
  const seq = asOptionalNumber(obj.seq);
  const createdAt =
    typeof obj.created_at === 'string' && obj.created_at ? obj.created_at : undefined;

  return {
    id: Math.round(id),
    seq: seq !== undefined ? Math.round(seq) : undefined,
    sender_type: typeof obj.sender_type === 'string' ? obj.sender_type : '',
    sender_id: typeof obj.sender_id === 'string' ? obj.sender_id : '',
    sender_name: typeof obj.sender_name === 'string' ? obj.sender_name : '',
    excerpt,
    has_attachments: hasAttachments,
    attachment_count: attachmentCount,
    recalled,
    created_at: createdAt,
  };
}

export function normalizeTvShareMetadata(raw: unknown): TvShareMetadata | null {
  const parsed = safeParseJson<unknown>(raw, null);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return null;
  }
  const obj = parsed as Record<string, unknown>;
  const bvid = typeof obj.bvid === 'string' ? obj.bvid.trim() : '';
  const sourceUrl = typeof obj.source_url === 'string' ? obj.source_url.trim() : '';
  const title = typeof obj.title === 'string' ? obj.title.trim() : '';
  const tvRoomId = typeof obj.tv_room_id === 'string' ? obj.tv_room_id.trim() : '';
  if (!sourceUrl && !bvid) {
    return null;
  }
  const platform =
    typeof obj.platform === 'string' && obj.platform.trim() ? obj.platform.trim() : 'bilibili';
  const author = typeof obj.author === 'string' ? obj.author.trim() : '';
  const rawDuration = asOptionalNumber(obj.duration_sec);
  const durationSec = rawDuration !== undefined && rawDuration >= 0 ? Math.round(rawDuration) : 0;

  const out: TvShareMetadata = {
    platform,
    bvid,
    source_url: sourceUrl,
    title: title || bvid || '分享视频',
    author,
    duration_sec: durationSec,
    tv_room_id: tvRoomId,
  };

  const coverUrl = asOptionalNullableString(obj.cover_url);
  if (coverUrl !== undefined) out.cover_url = coverUrl;
  const coverProxyUrl = asOptionalNullableString(obj.cover_proxy_url);
  if (coverProxyUrl !== undefined) out.cover_proxy_url = coverProxyUrl;
  const tname = asOptionalNullableString(obj.tname);
  if (tname !== undefined) out.tname = tname;
  const tvRoomName = asOptionalNullableString(obj.tv_room_name);
  if (tvRoomName !== undefined) out.tv_room_name = tvRoomName;
  const worldId = asOptionalNullableString(obj.world_id);
  if (worldId !== undefined) out.world_id = worldId;
  const sharedByCharId = asOptionalNullableString(obj.shared_by_char_id);
  if (sharedByCharId !== undefined) out.shared_by_char_id = sharedByCharId;
  const sharedAt = asOptionalNullableString(obj.shared_at);
  if (sharedAt !== undefined) out.shared_at = sharedAt;

  return out;
}

function normalizeMessageMetadata(raw: unknown): TimelineMessageMetadata | null {
  const parsed = safeParseJson<unknown>(raw, null);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return null;
  }
  const obj = parsed as Record<string, unknown>;
  const out: TimelineMessageMetadata = { ...obj };
  if ('voice_only' in obj) {
    out.voice_only = asOptionalNullableBoolean(obj.voice_only) === true;
  }
  if ('voice_text' in obj) {
    out.voice_text = typeof obj.voice_text === 'string' ? obj.voice_text : null;
  }
  if ('voice_target_sec' in obj) {
    const sec = asOptionalNumber(obj.voice_target_sec);
    out.voice_target_sec = sec !== undefined && sec > 0 ? sec : null;
  }
  if ('voice_source' in obj) {
    out.voice_source = asOptionalNullableString(obj.voice_source) ?? null;
  }
  if ('tv_share' in obj) {
    out.tv_share = normalizeTvShareMetadata(obj.tv_share);
  }
  if ('burst_group_id' in obj) {
    const groupId = asOptionalNullableString(obj.burst_group_id);
    if (groupId) {
      out.burst_group_id = groupId;
    } else {
      delete out.burst_group_id;
    }
  }
  if ('burst_index' in obj) {
    const burstIndex = asOptionalNumber(obj.burst_index);
    if (burstIndex !== undefined && Number.isInteger(burstIndex) && burstIndex >= 0) {
      out.burst_index = burstIndex;
    } else {
      delete out.burst_index;
    }
  }
  if ('burst_total' in obj) {
    const burstTotal = asOptionalNumber(obj.burst_total);
    if (burstTotal !== undefined && Number.isInteger(burstTotal) && burstTotal >= 1) {
      out.burst_total = burstTotal;
    } else {
      delete out.burst_total;
    }
  }
  return out;
}

export function normalizeMessage(raw: Record<string, unknown>): TimelineMessage {
  const visible = safeParseJson<string[]>(
    raw.visible_char_ids ?? raw.visible_char_ids_json,
    [],
  );
  const attachmentsRaw = safeParseJson<Array<Record<string, unknown>>>(
    raw.attachments ?? raw.attachments_json,
    [],
  );
  const attachments: ChatAttachment[] = (Array.isArray(attachmentsRaw) ? attachmentsRaw : [])
    .map((a) => normalizeChatAttachment(a))
    .filter((a): a is ChatAttachment => a !== null);

  const replyTo = normalizeMessageReplyTo(raw.reply_to);
  const rawReplyToId = asOptionalNumber(raw.reply_to_message_id);
  const replyToMessageId =
    rawReplyToId !== undefined && rawReplyToId > 0
      ? Math.round(rawReplyToId)
      : replyTo
        ? replyTo.id
        : null;

  const rawAudioDurationMs = asOptionalNumber(raw.audio_duration_ms);
  const audioDurationMs =
    rawAudioDurationMs !== undefined && rawAudioDurationMs >= 0
      ? Math.round(rawAudioDurationMs)
      : null;
  const rawUsedDefaultVoice = asOptionalNullableBoolean(raw.audio_used_default_voice);
  const audioUsedDefaultVoice =
    rawUsedDefaultVoice === undefined || rawUsedDefaultVoice === null
      ? undefined
      : rawUsedDefaultVoice;
  const metadata = normalizeMessageMetadata(raw.metadata ?? raw.metadata_json);

  return {
    id: Number(raw.id ?? 0),
    seq: Number(raw.seq ?? 0),
    channel: (raw.channel as TimelineMessage['channel']) ?? 'in_person',
    room_key: String(raw.room_key ?? ''),
    room_id: (raw.room_id as string | null) ?? null,
    sender_type: (raw.sender_type as TimelineMessage['sender_type']) ?? 'user',
    sender_id: String(raw.sender_id ?? ''),
    visible_char_ids: Array.isArray(visible) ? visible : [],
    content: typeof raw.content === 'string' ? raw.content : '',
    attachments,
    reply_to_message_id: replyToMessageId,
    reply_to: replyTo,
    thought_content: typeof raw.thought_content === 'string' ? raw.thought_content : null,
    raw_reasoning: typeof raw.raw_reasoning === 'string' ? raw.raw_reasoning : null,
    audio_asset_id: typeof raw.audio_asset_id === 'string' ? raw.audio_asset_id : null,
    audio_duration_ms: audioDurationMs,
    audio_used_default_voice: audioUsedDefaultVoice,
    metadata,
    is_proactive: Boolean(raw.is_proactive),
    bookmarked: raw.bookmarked === undefined ? undefined : Boolean(raw.bookmarked),
    recalled_at: typeof raw.recalled_at === 'string' ? raw.recalled_at : null,
    trace_id: typeof raw.trace_id === 'string' ? raw.trace_id : null,
    created_at: String(raw.created_at ?? ''),
  };
}

function normalizeCharacterDefaultRoutine(raw: unknown): CharacterDefaultRoutine {
  const parsed = safeParseJson<unknown>(raw, {});
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return {};
  }
  const source = parsed as Record<string, unknown>;
  const out: CharacterDefaultRoutine = { ...source };

  if ('bedroom_room_id' in source) {
    if (typeof source.bedroom_room_id === 'string') {
      const cleaned = source.bedroom_room_id.trim();
      out.bedroom_room_id = cleaned || null;
    } else if (source.bedroom_room_id === null) {
      out.bedroom_room_id = null;
    } else {
      delete out.bedroom_room_id;
    }
  }

  for (const hourKey of ['wake_hour', 'sleep_hour'] as const) {
    if (hourKey in source) {
      const val = source[hourKey];
      if (val === null) {
        out[hourKey] = null;
      } else if (typeof val === 'number' && Number.isInteger(val) && val >= 0 && val <= 23) {
        out[hourKey] = val;
      } else if (typeof val === 'string' && /^\d{1,2}$/.test(val.trim())) {
        const parsedHour = Number.parseInt(val.trim(), 10);
        if (parsedHour >= 0 && parsedHour <= 23) {
          out[hourKey] = parsedHour;
        } else {
          delete out[hourKey];
        }
      } else {
        delete out[hourKey];
      }
    }
  }

  if ('favorite_rooms' in source) {
    if (Array.isArray(source.favorite_rooms)) {
      const seen = new Set<string>();
      const cleanedRooms: string[] = [];
      for (const item of source.favorite_rooms) {
        if (typeof item === 'string') {
          const id = item.trim();
          if (id && !seen.has(id)) {
            seen.add(id);
            cleanedRooms.push(id);
          }
        }
      }
      out.favorite_rooms = cleanedRooms;
    } else {
      delete out.favorite_rooms;
    }
  }

  if ('default_outfit' in source) {
    if (typeof source.default_outfit === 'string') {
      out.default_outfit = source.default_outfit;
    } else if (source.default_outfit === null) {
      out.default_outfit = null;
    } else {
      delete out.default_outfit;
    }
  }

  return out;
}

export function normalizeWardrobeImageStyle(raw: unknown): WardrobeImageStyle {
  if (raw === 'character_tryon' || raw === 'item_display') {
    return raw;
  }
  return '';
}

export function normalizeCurrentOutfit(raw: unknown): CurrentOutfit | null {
  const parsed = safeParseJson<unknown>(raw, null);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return null;
  }
  const obj = parsed as Record<string, unknown>;
  const name =
    typeof obj.name === 'string'
      ? obj.name
      : typeof obj.outfit_name === 'string'
        ? obj.outfit_name
        : '';
  const description =
    typeof obj.description === 'string'
      ? obj.description
      : typeof obj.outfit_description === 'string'
        ? obj.outfit_description
        : '';
  const wardrobeItemId =
    typeof obj.wardrobe_item_id === 'string' && obj.wardrobe_item_id ? obj.wardrobe_item_id : null;
  const imageAssetId =
    typeof obj.image_asset_id === 'string' && obj.image_asset_id ? obj.image_asset_id : null;
  const imageUrl =
    typeof obj.image_url === 'string' && obj.image_url ? obj.image_url : null;

  if (!name && !description && !wardrobeItemId && !imageAssetId && !imageUrl) {
    return null;
  }

  return {
    local_date: typeof obj.local_date === 'string' ? obj.local_date : '',
    wardrobe_item_id: wardrobeItemId,
    name,
    category: typeof obj.category === 'string' && obj.category ? obj.category : 'outdoor',
    description,
    visual_tags: typeof obj.visual_tags === 'string' ? obj.visual_tags : '',
    accessories_text: typeof obj.accessories_text === 'string' ? obj.accessories_text : '',
    state_note: typeof obj.state_note === 'string' ? obj.state_note : '',
    image_asset_id: imageAssetId,
    image_etag: typeof obj.image_etag === 'string' && obj.image_etag ? obj.image_etag : null,
    image_url: imageUrl,
    image_style: normalizeWardrobeImageStyle(obj.image_style),
    source: typeof obj.source === 'string' && obj.source ? obj.source : 'daily_gen',
    item_source:
      typeof obj.item_source === 'string' && obj.item_source ? obj.item_source : null,
    wear_count: asOptionalNumber(obj.wear_count) ?? null,
    locked_by_user: Boolean(obj.locked_by_user),
    updated_at: typeof obj.updated_at === 'string' ? obj.updated_at : '',
  };
}

function normalizeCharacterTtsConfig(raw: unknown): CharacterTtsConfig | null {
  const parsed = safeParseJson<unknown>(raw, null);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return null;
  }
  const src = parsed as Record<string, unknown>;
  const out: CharacterTtsConfig = { ...src };
  if ('speed' in src) {
    const n = asOptionalNumber(src.speed);
    if (n !== undefined) out.speed = n;
    else delete out.speed;
  }
  if ('volume' in src) {
    const n = asOptionalNumber(src.volume);
    if (n !== undefined) out.volume = n;
    else delete out.volume;
  }
  return out;
}

const TRANSIT_EXPIRY_GRACE_MS = 5_000;

export function isCharacterTransitExpired(
  transit: Pick<CharacterTransit, 'arrive_at'> | null | undefined,
  graceMs = TRANSIT_EXPIRY_GRACE_MS,
  nowMs = Date.now(),
): boolean {
  if (!transit || typeof transit.arrive_at !== 'string' || !transit.arrive_at.trim()) {
    return true;
  }
  const arriveMs = Date.parse(transit.arrive_at);
  if (!Number.isFinite(arriveMs)) return true;
  return nowMs - arriveMs > graceMs;
}

function clampUnit(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function normalizeTransitWaypoint(raw: unknown): TransitWaypoint | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const wp = raw as Record<string, unknown>;
  const scope = wp.scope;
  if (scope !== 'floor' && scope !== 'town') return null;

  const placeId = typeof wp.place_id === 'string' ? wp.place_id.trim() : '';
  if (scope === 'floor' && !placeId) return null;

  const floorId =
    typeof wp.floor_id === 'string' && wp.floor_id.trim()
      ? wp.floor_id.trim().toLowerCase()
      : null;

  const fromX = asOptionalNumber(wp.from_x);
  const fromY = asOptionalNumber(wp.from_y);
  const toX = asOptionalNumber(wp.to_x);
  const toY = asOptionalNumber(wp.to_y);
  const rawTStart = asOptionalNumber(wp.t_start);
  const rawTEnd = asOptionalNumber(wp.t_end);

  if (
    fromX === undefined ||
    fromY === undefined ||
    toX === undefined ||
    toY === undefined ||
    rawTStart === undefined ||
    rawTEnd === undefined
  ) {
    return null;
  }
  if (rawTStart < -0.001 || rawTEnd > 1.001 || rawTEnd < rawTStart - 0.001) {
    return null;
  }

  const tStart = clampUnit(rawTStart);
  const tEnd = Math.max(tStart, clampUnit(rawTEnd));

  return {
    scope,
    place_id: placeId,
    floor_id: scope === 'floor' ? floorId : null,
    from_x: fromX,
    from_y: fromY,
    to_x: toX,
    to_y: toY,
    t_start: tStart,
    t_end: tEnd,
  };
}

export function normalizeCharacterTransit(
  raw: unknown,
  nowMs = Date.now(),
): CharacterTransit | null {
  if (raw === null || raw === undefined) return null;
  const parsed = safeParseJson<unknown>(raw, null);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    console.warn('[transit] ignored invalid transit payload (expected object):', { raw });
    return null;
  }
  const obj = parsed as Record<string, unknown>;

  const characterId = typeof obj.character_id === 'string' ? obj.character_id.trim() : '';
  const fromRoomId = typeof obj.from_room_id === 'string' ? obj.from_room_id.trim() : '';
  const toRoomId = typeof obj.to_room_id === 'string' ? obj.to_room_id.trim() : '';
  const rawStartedAt = typeof obj.started_at === 'string' ? obj.started_at.trim() : '';
  const rawArriveAt = typeof obj.arrive_at === 'string' ? obj.arrive_at.trim() : '';
  const durationMs = asOptionalNumber(obj.duration_ms);

  if (
    !characterId ||
    !fromRoomId ||
    !toRoomId ||
    !rawStartedAt ||
    !rawArriveAt ||
    durationMs === undefined ||
    durationMs <= 0
  ) {
    console.warn('[transit] ignored invalid transit payload (missing required fields):', {
      character_id: obj.character_id,
      from_room_id: obj.from_room_id,
      to_room_id: obj.to_room_id,
      duration_ms: obj.duration_ms,
    });
    return null;
  }

  const rawStartMs = Date.parse(rawStartedAt);
  const rawArriveMs = Date.parse(rawArriveAt);
  if (!Number.isFinite(rawStartMs) || !Number.isFinite(rawArriveMs) || rawArriveMs < rawStartMs) {
    console.warn('[transit] ignored invalid transit timestamps:', {
      character_id: characterId,
      started_at: rawStartedAt,
      arrive_at: rawArriveAt,
    });
    return null;
  }

  const effectiveNowMs = Number.isFinite(nowMs) ? nowMs : Date.now();
  const normalizedDurationMs = Math.max(1, Math.round(durationMs));

  const remainingMs =
    typeof obj.remaining_ms === 'number' && Number.isFinite(obj.remaining_ms)
      ? obj.remaining_ms
      : undefined;
  const elapsedMs =
    typeof obj.elapsed_ms === 'number' && Number.isFinite(obj.elapsed_ms)
      ? obj.elapsed_ms
      : undefined;
  const serverNowStr =
    typeof obj.server_now === 'string' && obj.server_now.trim()
      ? obj.server_now.trim()
      : undefined;
  const fallbackTsStr =
    typeof obj.ts === 'string' && obj.ts.trim()
      ? obj.ts.trim()
      : undefined;
  const parsedServerNowMs = serverNowStr !== undefined ? Date.parse(serverNowStr) : Number.NaN;
  const parsedFallbackTsMs = fallbackTsStr !== undefined ? Date.parse(fallbackTsStr) : Number.NaN;
  const serverNowMs = Number.isFinite(parsedServerNowMs)
    ? parsedServerNowMs
    : Number.isFinite(parsedFallbackTsMs)
      ? parsedFallbackTsMs
      : Number.NaN;
  const normalizedServerNow = Number.isFinite(parsedServerNowMs)
    ? serverNowStr
    : Number.isFinite(parsedFallbackTsMs)
      ? fallbackTsStr
      : undefined;

  let localStartMs: number;
  let localArriveMs: number;
  let anchorMode: 'remaining_ms' | 'server_now' | 'raw_timestamps';

  if (remainingMs !== undefined) {
    if (remainingMs <= 0 && elapsedMs !== undefined && elapsedMs >= durationMs) {
      console.warn('[transit] dropped expired transit', {
        reason: 'server_completed',
        character_id: characterId,
        walk_id: obj.walk_id,
        duration_ms: normalizedDurationMs,
        elapsed_ms: elapsedMs,
        remaining_ms: remainingMs,
        server_now: normalizedServerNow,
      });
      return null;
    }
    anchorMode = 'remaining_ms';
    localArriveMs = effectiveNowMs + Math.max(0, remainingMs);
    localStartMs = localArriveMs - normalizedDurationMs;
  } else if (Number.isFinite(serverNowMs)) {
    anchorMode = 'server_now';
    const skewMs = effectiveNowMs - serverNowMs;
    localStartMs = rawStartMs + skewMs;
    localArriveMs = rawArriveMs + skewMs;
  } else {
    anchorMode = 'raw_timestamps';
    localStartMs = rawStartMs;
    localArriveMs = rawArriveMs;
  }

  if (effectiveNowMs - localArriveMs > TRANSIT_EXPIRY_GRACE_MS) {
    console.warn('[transit] dropped expired transit', {
      reason: 'grace_exceeded',
      character_id: characterId,
      walk_id: obj.walk_id,
      raw_started_at: rawStartedAt,
      raw_arrive_at: rawArriveAt,
      local_arrive_at: new Date(localArriveMs).toISOString(),
      overdue_ms: Math.round(effectiveNowMs - localArriveMs),
      grace_ms: TRANSIT_EXPIRY_GRACE_MS,
      anchor_mode: anchorMode,
    });
    return null;
  }

  const rawWaypoints = safeParseJson<unknown>(obj.waypoints, null);
  if (!Array.isArray(rawWaypoints) || rawWaypoints.length === 0) {
    console.warn('[transit] ignored transit payload with missing waypoints:', {
      character_id: characterId,
      walk_id: obj.walk_id,
    });
    return null;
  }

  const waypoints: TransitWaypoint[] = [];
  for (const item of rawWaypoints) {
    const normalized = normalizeTransitWaypoint(item);
    if (normalized) {
      waypoints.push(normalized);
    }
  }
  if (waypoints.length !== rawWaypoints.length) {
    console.warn('[transit] dropped malformed transit waypoints:', {
      character_id: characterId,
      kept: waypoints.length,
      total: rawWaypoints.length,
    });
  }
  if (waypoints.length === 0) {
    return null;
  }

  const walkId =
    typeof obj.walk_id === 'string' && obj.walk_id.trim()
      ? obj.walk_id.trim()
      : `${characterId}:${rawStartedAt}`;
  const rawHops = asOptionalNumber(obj.hops);
  const hops =
    rawHops !== undefined && rawHops >= 0 ? Math.round(rawHops) : Math.max(1, waypoints.length);
  const phaseFields = parseTransitPhaseFields(obj, {
    effectiveNowMs,
    localStartMs,
    rawStartMs,
    serverNowMs,
    anchorMode,
  });

  return {
    walk_id: walkId,
    character_id: characterId,
    character_name: typeof obj.character_name === 'string' ? obj.character_name : '',
    from_room_id: fromRoomId,
    from_room_name: typeof obj.from_room_name === 'string' ? obj.from_room_name : '',
    from_place_id: typeof obj.from_place_id === 'string' ? obj.from_place_id.trim() : '',
    from_place_name: typeof obj.from_place_name === 'string' ? obj.from_place_name : '',
    from_floor_id:
      typeof obj.from_floor_id === 'string' && obj.from_floor_id.trim()
        ? obj.from_floor_id.trim().toLowerCase()
        : '',
    to_room_id: toRoomId,
    to_room_name: typeof obj.to_room_name === 'string' ? obj.to_room_name : '',
    to_place_id: typeof obj.to_place_id === 'string' ? obj.to_place_id.trim() : '',
    to_place_name: typeof obj.to_place_name === 'string' ? obj.to_place_name : '',
    to_floor_id:
      typeof obj.to_floor_id === 'string' && obj.to_floor_id.trim()
        ? obj.to_floor_id.trim().toLowerCase()
        : '',
    started_at: new Date(localStartMs).toISOString(),
    arrive_at: new Date(localArriveMs).toISOString(),
    duration_ms: normalizedDurationMs,
    ...(normalizedServerNow !== undefined ? { server_now: normalizedServerNow } : {}),
    ...(elapsedMs !== undefined ? { elapsed_ms: Math.max(0, Math.round(elapsedMs)) } : {}),
    ...(remainingMs !== undefined ? { remaining_ms: Math.max(0, Math.round(remainingMs)) } : {}),
    ...phaseFields,
    hops,
    source: typeof obj.source === 'string' && obj.source.trim() ? obj.source.trim() : undefined,
    waypoints,
  };
}

function normalizeCharacter(raw: Record<string, unknown>): Character {
  const aliases = safeParseJson<string[]>(raw.aliases ?? raw.aliases_json, []);
  const defaultRoutine = normalizeCharacterDefaultRoutine(
    raw.default_routine ?? raw.default_routine_json,
  );
  const ttsConfig = normalizeCharacterTtsConfig(raw.tts_config ?? raw.tts_config_json);
  const refImageAssetId =
    typeof raw.ref_image_asset_id === 'string' && raw.ref_image_asset_id.trim()
      ? raw.ref_image_asset_id.trim()
      : null;
  const refImageEtag =
    typeof raw.ref_image_etag === 'string' && raw.ref_image_etag.trim()
      ? raw.ref_image_etag.trim().replace(/^W\//i, '').replace(/^"+|"+$/g, '')
      : null;
  const rawRefImageUrl =
    typeof raw.ref_image_url === 'string' && raw.ref_image_url.trim()
      ? raw.ref_image_url.trim()
      : null;
  const refImageUrl =
    rawRefImageUrl ??
    (refImageAssetId
      ? refImageEtag
        ? `/api/characters/assets/${encodeURIComponent(refImageAssetId)}?v=${encodeURIComponent(refImageEtag)}`
        : `/api/characters/assets/${encodeURIComponent(refImageAssetId)}`
      : null);
  const appearanceTags = typeof raw.appearance_tags === 'string' ? raw.appearance_tags : '';
  const moodWhisper =
    typeof raw.mood_whisper === 'string' && raw.mood_whisper.trim()
      ? raw.mood_whisper.trim()
      : null;

  return {
    id: String(raw.id ?? ''),
    name: String(raw.name ?? ''),
    aliases: Array.isArray(aliases) ? aliases : [],
    avatar_url: typeof raw.avatar_url === 'string' ? raw.avatar_url : null,
    ref_image_asset_id: refImageAssetId,
    ref_image_etag: refImageEtag,
    ref_image_url: refImageUrl,
    appearance_tags: appearanceTags,
    short_bio: typeof raw.short_bio === 'string' ? raw.short_bio : '',
    // NEVER .trim() persona_text! Preserve every byte verbatim.
    persona_text: typeof raw.persona_text === 'string' ? raw.persona_text : '',
    default_routine: defaultRoutine,
    tts_provider: typeof raw.tts_provider === 'string' ? raw.tts_provider : null,
    tts_voice_id:
      typeof raw.tts_voice_id === 'string' && raw.tts_voice_id ? raw.tts_voice_id : null,
    tts_config: ttsConfig,
    room_id: typeof raw.room_id === 'string' ? raw.room_id : null,
    room_name: typeof raw.room_name === 'string' ? raw.room_name : null,
    place_id: typeof raw.place_id === 'string' ? raw.place_id : null,
    place_name: typeof raw.place_name === 'string' ? raw.place_name : null,
    activity_text: typeof raw.activity_text === 'string' ? raw.activity_text : '',
    sleep_state: typeof raw.sleep_state === 'string' ? raw.sleep_state : undefined,
    mood_whisper: moodWhisper,
    current_outfit: normalizeCurrentOutfit(raw.current_outfit ?? raw.current_outfit_json),
    transit: normalizeCharacterTransit(raw.transit),
    same_room_as_user: Boolean(raw.same_room_as_user),
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
    sort_order: typeof raw.sort_order === 'number' ? raw.sort_order : 0,
  };
}

function normalizeProviderKeyGroup(
  raw: Record<string, unknown>,
  fallbackProviderId = '',
): ProviderKeyGroup {
  const models = safeParseJson<string[]>(raw.models ?? raw.models_json, []);
  const hasApiKey = Boolean(raw.has_api_key ?? raw.has_key);
  const apiKeyMasked =
    typeof raw.api_key_masked === 'string'
      ? raw.api_key_masked
      : typeof raw.key_hint === 'string'
        ? raw.key_hint
        : null;
  return {
    id: String(raw.id ?? ''),
    provider_id: String(raw.provider_id ?? fallbackProviderId),
    name: String(raw.name ?? '默认分组'),
    has_api_key: hasApiKey,
    api_key_masked: apiKeyMasked,
    models: Array.isArray(models)
      ? models.map((m) => String(m)).filter((m) => m.trim() !== '')
      : [],
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
    sort_order: asOptionalNumber(raw.sort_order) ?? 0,
    created_at: typeof raw.created_at === 'string' ? raw.created_at : undefined,
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : undefined,
  };
}

function normalizeProviderProtocol(raw: unknown, providerId: string): ProviderProtocol {
  if (isProviderProtocol(raw)) return raw;
  if (raw !== undefined && raw !== null && raw !== '') {
    console.warn(
      `[providers] unknown protocol ${JSON.stringify(raw)} on provider ${providerId}; displaying as openai_chat`,
    );
  }
  return 'openai_chat';
}

/** Extracts a readable error string from `string | {message}` error payloads. */
function readErrorText(errRaw: unknown): string | null {
  if (typeof errRaw === 'string') return errRaw.trim() || null;
  if (errRaw && typeof errRaw === 'object') {
    const message = (errRaw as { message?: unknown }).message;
    if (typeof message === 'string') return message.trim() || null;
  }
  return null;
}

function normalizeProvider(raw: Record<string, unknown>): Provider {
  const id = String(raw.id ?? '');
  const models = safeParseJson<string[]>(raw.models ?? raw.models_json, []);
  const extraHeaders = safeParseJson<Record<string, string>>(
    raw.extra_headers ?? raw.extra_headers_json,
    {},
  );
  const keyGroupsRaw = Array.isArray(raw.key_groups) ? raw.key_groups : undefined;
  const keyGroups = keyGroupsRaw
    ? keyGroupsRaw
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => normalizeProviderKeyGroup(item, id))
    : undefined;
  const hasKey = Boolean(raw.has_key ?? raw.has_api_key);
  const keyHint =
    typeof raw.key_hint === 'string'
      ? raw.key_hint
      : typeof raw.api_key_masked === 'string'
        ? raw.api_key_masked
        : null;
  const effectiveDecisionProtocol = asOptionalNullableString(raw.effective_decision_protocol);
  return {
    id,
    name: String(raw.name ?? ''),
    protocol: normalizeProviderProtocol(raw.protocol, id),
    base_url: String(raw.base_url ?? ''),
    is_aether_tunnel: Boolean(raw.is_aether_tunnel),
    extra_headers: extraHeaders && typeof extraHeaders === 'object' ? extraHeaders : {},
    models: Array.isArray(models) ? models : [],
    key_groups: keyGroups,
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
    has_key: hasKey,
    key_hint: keyHint,
    ...(effectiveDecisionProtocol !== undefined
      ? { effective_decision_protocol: effectiveDecisionProtocol }
      : {}),
    created_at: typeof raw.created_at === 'string' ? raw.created_at : undefined,
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : undefined,
  };
}

function normalizeModelRoute(raw: Record<string, unknown>): ModelRoute {
  const params = safeParseJson<Record<string, unknown>>(
    raw.params ?? raw.params_json,
    {},
  );
  const fallbackKeyLabel =
    typeof raw.fallback_provider_key_label === 'string' && raw.fallback_provider_key_label.trim()
      ? raw.fallback_provider_key_label.trim()
      : typeof raw.fallback_provider_key_name === 'string' && raw.fallback_provider_key_name.trim()
        ? raw.fallback_provider_key_name.trim()
        : null;
  const effectiveDecisionProtocol = asOptionalNullableString(raw.effective_decision_protocol);
  const resolvedFromPurpose = asOptionalNullableString(raw.resolved_from_purpose);
  const inherited = asOptionalNullableBoolean(raw.inherited);
  return {
    purpose: String(raw.purpose ?? 'chat_main') as ModelRoute['purpose'],
    provider_id:
      typeof raw.provider_id === 'string' && raw.provider_id ? raw.provider_id : null,
    provider_key_id:
      typeof raw.provider_key_id === 'string' && raw.provider_key_id
        ? raw.provider_key_id
        : null,
    provider_key_name:
      typeof raw.provider_key_name === 'string' && raw.provider_key_name
        ? raw.provider_key_name
        : null,
    model_id: typeof raw.model_id === 'string' && raw.model_id ? raw.model_id : null,
    fallback_provider_id:
      typeof raw.fallback_provider_id === 'string' && raw.fallback_provider_id.trim()
        ? raw.fallback_provider_id.trim()
        : null,
    fallback_provider_key_id:
      typeof raw.fallback_provider_key_id === 'string' && raw.fallback_provider_key_id.trim()
        ? raw.fallback_provider_key_id.trim()
        : null,
    fallback_model_id:
      typeof raw.fallback_model_id === 'string' && raw.fallback_model_id.trim()
        ? raw.fallback_model_id.trim()
        : null,
    fallback_provider_name:
      typeof raw.fallback_provider_name === 'string' && raw.fallback_provider_name.trim()
        ? raw.fallback_provider_name.trim()
        : null,
    fallback_provider_key_label: fallbackKeyLabel,
    ...(effectiveDecisionProtocol !== undefined
      ? { effective_decision_protocol: effectiveDecisionProtocol }
      : {}),
    ...(resolvedFromPurpose !== undefined ? { resolved_from_purpose: resolvedFromPurpose } : {}),
    ...(typeof inherited === 'boolean' ? { inherited } : {}),
    params: params && typeof params === 'object' && !Array.isArray(params) ? params : {},
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : undefined,
  };
}

function normalizeImportantDateItem(raw: unknown): ImportantDateItem | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  const title =
    typeof obj.title === 'string' && obj.title.trim()
      ? obj.title.trim()
      : typeof obj.name === 'string' && obj.name.trim()
        ? obj.name.trim()
        : '';
  const month = asOptionalNumber(obj.month);
  const day = asOptionalNumber(obj.day);
  if (!title || month === undefined || day === undefined) return null;
  const isLunar =
    typeof obj.is_lunar === 'boolean'
      ? obj.is_lunar
      : String(obj.calendar ?? 'solar').toLowerCase() === 'lunar';
  return {
    id: typeof obj.id === 'string' && obj.id ? obj.id : undefined,
    title,
    name: title,
    month: Math.round(month),
    day: Math.round(day),
    is_lunar: isLunar,
    calendar: isLunar ? 'lunar' : 'solar',
    note: typeof obj.note === 'string' ? obj.note : '',
  };
}

function normalizeUserPersona(raw: unknown): UserPersona {
  const up =
    raw && typeof raw === 'object' && !Array.isArray(raw)
      ? (raw as Record<string, unknown>)
      : {};
  const refImageAssetId =
    typeof up.ref_image_asset_id === 'string' && up.ref_image_asset_id.trim()
      ? up.ref_image_asset_id.trim()
      : null;
  const refImageEtag =
    typeof up.ref_image_etag === 'string' && up.ref_image_etag.trim()
      ? up.ref_image_etag.trim().replace(/^W\//i, '').replace(/^"+|"+$/g, '')
      : null;
  const rawRefImageUrl =
    typeof up.ref_image_url === 'string' && up.ref_image_url.trim()
      ? up.ref_image_url.trim()
      : null;
  const refImageUrl =
    rawRefImageUrl ??
    (refImageAssetId
      ? refImageEtag
        ? `/api/system/user-persona/assets/${encodeURIComponent(refImageAssetId)}?v=${encodeURIComponent(refImageEtag)}`
        : `/api/system/user-persona/assets/${encodeURIComponent(refImageAssetId)}`
      : null);
  return {
    // NEVER .trim() name or description — preserve user text verbatim.
    name: typeof up.name === 'string' ? up.name : '',
    description: typeof up.description === 'string' ? up.description : '',
    appearance_tags: typeof up.appearance_tags === 'string' ? up.appearance_tags : '',
    ref_image_asset_id: refImageAssetId,
    ref_image_etag: refImageEtag,
    ref_image_url: refImageUrl,
  };
}

export const DEFAULT_PHONE_DEBOUNCE_MS = 2200;
export const DEFAULT_CONTEXT_MAX_INPUT_TOKENS = 32000;
export const MIN_CONTEXT_MAX_INPUT_TOKENS = 4000;
export const MAX_CONTEXT_MAX_INPUT_TOKENS = 1_000_000;

export type ContextMaxInputTokensValidationResult =
  | { ok: true; value: number }
  | { ok: false; error: string };

const CONTEXT_MAX_INPUT_TOKENS_NON_INT_ERROR =
  '单次输入 Token 硬上限必须为整数（允许 0 表示关闭硬裁剪，或 4000..1,000,000）';
const CONTEXT_MAX_INPUT_TOKENS_RANGE_ERROR =
  '单次输入 Token 硬上限必须为 0（关闭硬裁剪）或 4000..1,000,000 范围内的整数';
const STRICT_INTEGER_INPUT_RE = /^-?\d+$/;

export function validateContextMaxInputTokensInput(
  raw: string,
  badInput = false,
): ContextMaxInputTokensValidationResult {
  if (badInput) {
    return { ok: false, error: CONTEXT_MAX_INPUT_TOKENS_NON_INT_ERROR };
  }
  const trimmed = raw.trim();
  if (trimmed === '' || !STRICT_INTEGER_INPUT_RE.test(trimmed)) {
    return { ok: false, error: CONTEXT_MAX_INPUT_TOKENS_NON_INT_ERROR };
  }
  const parsed = Number(trimmed);
  if (!Number.isSafeInteger(parsed)) {
    return { ok: false, error: CONTEXT_MAX_INPUT_TOKENS_RANGE_ERROR };
  }
  if (parsed === 0) {
    return { ok: true, value: 0 };
  }
  if (parsed < MIN_CONTEXT_MAX_INPUT_TOKENS || parsed > MAX_CONTEXT_MAX_INPUT_TOKENS) {
    return { ok: false, error: CONTEXT_MAX_INPUT_TOKENS_RANGE_ERROR };
  }
  return { ok: true, value: parsed };
}

function parseContextMaxInputTokens(val: unknown): number {
  const parsed = asOptionalNumber(val);
  if (parsed === undefined || !Number.isInteger(parsed)) {
    return DEFAULT_CONTEXT_MAX_INPUT_TOKENS;
  }
  if (parsed === 0) return 0;
  if (parsed >= MIN_CONTEXT_MAX_INPUT_TOKENS && parsed <= MAX_CONTEXT_MAX_INPUT_TOKENS) {
    return parsed;
  }
  return DEFAULT_CONTEXT_MAX_INPUT_TOKENS;
}

function parseBooleanWithDefault(val: unknown, fallback: boolean): boolean {
  if (val === undefined || val === null) return fallback;
  if (typeof val === 'boolean') return val;
  if (typeof val === 'number') return val !== 0;
  if (typeof val === 'string') {
    const normalized = val.trim().toLowerCase();
    if (!normalized) return fallback;
    if (normalized === 'false' || normalized === '0' || normalized === 'off' || normalized === 'no') {
      return false;
    }
    if (normalized === 'true' || normalized === '1' || normalized === 'on' || normalized === 'yes') {
      return true;
    }
  }
  return Boolean(val);
}

declare module './types' {
  interface SystemConfig { worldbook_max_chars?: number }
}

export function normalizeSystemConfig(raw: Record<string, unknown>): SystemConfig {
  const cfg = (raw.config ?? raw) as Record<string, unknown>;
  const multiCharReplyMode: MultiCharReplyMode =
    cfg.multi_char_reply_mode === 'parallel' ? 'parallel' : 'serial';
  const airRelay = normalizeAirRelayConfig(cfg);
  const importantDatesRaw = Array.isArray(cfg.important_dates) ? cfg.important_dates : [];
  const importantDates = importantDatesRaw
    .map((item) => normalizeImportantDateItem(item))
    .filter((item): item is ImportantDateItem => item !== null);
  const holidayOverrides =
    cfg.holiday_overrides &&
    typeof cfg.holiday_overrides === 'object' &&
    !Array.isArray(cfg.holiday_overrides)
      ? (cfg.holiday_overrides as Record<string, HolidayOverrideValue>)
      : {};
  const rawPhoneDebounceMs = asOptionalNumber(cfg.phone_debounce_ms);
  return {
    system_timezone: String(cfg.system_timezone ?? 'Asia/Shanghai'),
    user_persona: normalizeUserPersona(cfg.user_persona),
    town_world_prompt: typeof cfg.town_world_prompt === 'string' ? cfg.town_world_prompt : '',
    user_room_id: typeof cfg.user_room_id === 'string' ? cfg.user_room_id : null,
    history_max_turns: Number(cfg.history_max_turns ?? 20),
    history_max_chars: Number(cfg.history_max_chars ?? 12000),
    worldbook_max_chars: Number(cfg.worldbook_max_chars ?? 2500),
    vision_recent_turns: Number(cfg.vision_recent_turns ?? 3),
    context_bridge_summary_enabled: parseBooleanWithDefault(
      cfg.context_bridge_summary_enabled,
      true,
    ),
    context_max_input_tokens: parseContextMaxInputTokens(cfg.context_max_input_tokens),
    phone_debounce_enabled: parseBooleanWithDefault(cfg.phone_debounce_enabled, true),
    phone_debounce_ms:
      rawPhoneDebounceMs !== undefined ? rawPhoneDebounceMs : DEFAULT_PHONE_DEBOUNCE_MS,
    phone_casual_mode: parseBooleanWithDefault(cfg.phone_casual_mode, true),
    aether_filter_english_cot: parseBooleanWithDefault(cfg.aether_filter_english_cot, true),
    sleep_gate_enabled:
      cfg.sleep_gate_enabled === undefined ? undefined : Boolean(cfg.sleep_gate_enabled),
    multi_char_reply_mode: multiCharReplyMode,
    air_max_bot_chain: airRelay.air_max_bot_chain,
    air_allow_banter: airRelay.air_allow_banter,
    air_followup_mode: airRelay.air_followup_mode,
    important_dates: importantDates,
    holiday_overrides: holidayOverrides,
    chat_assist_prompt_preset: normalizeChatAssistPreset(cfg.chat_assist_prompt_preset),
    // NEVER .trim() chat_assist_custom_prompt — preserve user indentation/newlines verbatim.
    chat_assist_custom_prompt:
      typeof cfg.chat_assist_custom_prompt === 'string' ? cfg.chat_assist_custom_prompt : '',
    trace_max_rows: Number(cfg.trace_max_rows ?? 300),
    trace_max_bytes: Number(cfg.trace_max_bytes ?? 52428800),
  };
}

function normalizePlaceFloor(raw: Record<string, unknown>, fallbackIndex = 0): PlaceFloor {
  const rawId = typeof raw.id === 'string' ? raw.id.trim().toLowerCase() : '';
  const id = rawId || (fallbackIndex === 0 ? '1f' : `${fallbackIndex + 1}f`);
  const name =
    typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim() : id.toUpperCase();
  const sortOrder = asOptionalNumber(raw.sort_order) ?? fallbackIndex + 1;
  const imageUrl =
    typeof raw.image_url === 'string' && raw.image_url.trim() ? raw.image_url.trim() : null;
  const hasPreset = Boolean(raw.has_preset);
  const hasCustom = typeof raw.has_custom === 'boolean' ? raw.has_custom : undefined;
  const bgCleared = typeof raw.bg_cleared === 'boolean' ? raw.bg_cleared : undefined;
  const rawBgMode = raw.bg_mode;
  const bgMode: MapBgMode =
    rawBgMode === 'preset' || rawBgMode === 'custom' || rawBgMode === 'svg'
      ? rawBgMode
      : bgCleared
        ? 'svg'
        : imageUrl
          ? hasPreset && !imageUrl.includes('?v=')
            ? 'preset'
            : 'custom'
          : 'svg';
  return {
    id,
    name,
    sort_order: sortOrder,
    image_url: imageUrl,
    has_preset: hasPreset,
    has_custom: hasCustom,
    bg_mode: bgMode,
    bg_cleared: bgCleared,
    floorplan_prompt: typeof raw.floorplan_prompt === 'string' ? raw.floorplan_prompt : '',
  };
}

function normalizePlaceFloors(raw: unknown): PlaceFloor[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const seen = new Set<string>();
  const staged: Array<{ floor: PlaceFloor; idx: number }> = [];
  raw.forEach((item, idx) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return;
    const floor = normalizePlaceFloor(item as Record<string, unknown>, idx);
    if (seen.has(floor.id)) return;
    seen.add(floor.id);
    staged.push({ floor, idx });
  });
  staged.sort((a, b) => a.floor.sort_order - b.floor.sort_order || a.idx - b.idx);
  return staged.map((entry) => entry.floor);
}

export function normalizeRoom(raw: Record<string, unknown>, fallbackPlaceId = ''): Room {
  const floorId =
    typeof raw.floor_id === 'string' && raw.floor_id.trim()
      ? raw.floor_id.trim().toLowerCase()
      : '1f';
  const roomRole: RoomRole = isValidRoomRole(raw.room_role) ? raw.room_role : 'general';
  return {
    id: String(raw.id ?? ''),
    place_id: String(raw.place_id ?? fallbackPlaceId),
    floor_id: floorId,
    name: String(raw.name ?? ''),
    description: typeof raw.description === 'string' ? raw.description : '',
    room_role: roomRole,
    auto_schedule_excluded:
      raw.auto_schedule_excluded === undefined
        ? roomRole === 'private_excluded'
        : Boolean(raw.auto_schedule_excluded),
    room_x: asOptionalNumber(raw.room_x),
    room_y: asOptionalNumber(raw.room_y),
    bg_image_url: typeof raw.bg_image_url === 'string' && raw.bg_image_url ? raw.bg_image_url : null,
    bg_prompt: typeof raw.bg_prompt === 'string' ? raw.bg_prompt : '',
    icon: typeof raw.icon === 'string' ? raw.icon : null,
    sort_order: asOptionalNumber(raw.sort_order) ?? 0,
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
  };
}

export function normalizeTownPlace(raw: Record<string, unknown>): TownPlace {
  const id = String(raw.id ?? '');
  const roomsRaw = Array.isArray(raw.rooms) ? raw.rooms : [];
  const rooms = roomsRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => normalizeRoom(item, id));
  const floors = normalizePlaceFloors(raw.floors);
  return {
    id,
    world_id: typeof raw.world_id === 'string' && raw.world_id ? raw.world_id : undefined,
    name: String(raw.name ?? ''),
    description: typeof raw.description === 'string' ? raw.description : '',
    category: typeof raw.category === 'string' ? raw.category : 'public',
    map_x: asOptionalNumber(raw.map_x),
    map_y: asOptionalNumber(raw.map_y),
    cover_image_url: typeof raw.cover_image_url === 'string' && raw.cover_image_url ? raw.cover_image_url : null,
    cover_prompt: typeof raw.cover_prompt === 'string' ? raw.cover_prompt : '',
    icon: typeof raw.icon === 'string' ? raw.icon : null,
    sort_order: asOptionalNumber(raw.sort_order) ?? 0,
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
    floors,
    rooms,
  };
}

function normalizeMapCharacter(raw: Record<string, unknown>): MapCharacterBrief {
  const moodWhisper =
    typeof raw.mood_whisper === 'string' && raw.mood_whisper.trim()
      ? raw.mood_whisper.trim()
      : null;
  return {
    id: String(raw.id ?? ''),
    name: String(raw.name ?? ''),
    avatar_url: typeof raw.avatar_url === 'string' ? raw.avatar_url : null,
    room_id: typeof raw.room_id === 'string' ? raw.room_id : null,
    room_name: typeof raw.room_name === 'string' ? raw.room_name : null,
    activity_text: typeof raw.activity_text === 'string' ? raw.activity_text : '',
    activity_basis: typeof raw.activity_basis === 'string' ? raw.activity_basis : undefined,
    sleep_state: typeof raw.sleep_state === 'string' ? raw.sleep_state : 'awake',
    mood_whisper: moodWhisper,
    current_outfit: normalizeCurrentOutfit(raw.current_outfit ?? raw.current_outfit_json),
    transit: normalizeCharacterTransit(raw.transit),
  };
}

export function normalizeTownMapPlace(raw: Record<string, unknown>): TownMapPlace {
  const id = String(raw.id ?? '');
  const rooms = Array.isArray(raw.rooms)
    ? raw.rooms
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => normalizeRoom(item, id))
    : undefined;
  const floors = normalizePlaceFloors(raw.floors);
  const charsRaw = Array.isArray(raw.characters) ? raw.characters : [];
  return {
    id,
    world_id: typeof raw.world_id === 'string' && raw.world_id ? raw.world_id : undefined,
    name: String(raw.name ?? ''),
    description: typeof raw.description === 'string' ? raw.description : '',
    category: typeof raw.category === 'string' ? raw.category : 'public',
    map_x: typeof raw.map_x === 'number' && Number.isFinite(raw.map_x) ? raw.map_x : 50,
    map_y: typeof raw.map_y === 'number' && Number.isFinite(raw.map_y) ? raw.map_y : 50,
    cover_image_url: typeof raw.cover_image_url === 'string' && raw.cover_image_url ? raw.cover_image_url : null,
    cover_prompt: typeof raw.cover_prompt === 'string' ? raw.cover_prompt : '',
    icon: typeof raw.icon === 'string' ? raw.icon : null,
    sort_order: typeof raw.sort_order === 'number' ? raw.sort_order : 0,
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
    room_count:
      typeof raw.room_count === 'number'
        ? raw.room_count
        : Array.isArray(rooms)
          ? rooms.length
          : 0,
    floors,
    rooms,
    characters: charsRaw.map((c) => normalizeMapCharacter(c as Record<string, unknown>)),
  };
}

export function normalizeMapConfig(raw: unknown): MapConfig {
  const obj = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const tod = obj.time_of_day_override;
  const validTod: TimeOfDay | null =
    tod === 'morning' || tod === 'afternoon' || tod === 'dusk' || tod === 'night' ? tod : null;
  const rawBgMode = obj.bg_mode;
  const bgMode: MapBgMode | undefined =
    rawBgMode === 'preset' || rawBgMode === 'custom' || rawBgMode === 'svg'
      ? rawBgMode
      : undefined;
  const bgCleared = typeof obj.bg_cleared === 'boolean' ? obj.bg_cleared : undefined;
  const hasPresetBg = typeof obj.has_preset_bg === 'boolean' ? obj.has_preset_bg : undefined;
  const hasCustomBg = typeof obj.has_custom_bg === 'boolean' ? obj.has_custom_bg : undefined;
  return {
    bg_asset_id: typeof obj.bg_asset_id === 'string' && obj.bg_asset_id ? obj.bg_asset_id : null,
    bg_image_url: typeof obj.bg_image_url === 'string' && obj.bg_image_url ? obj.bg_image_url : null,
    bg_night_asset_id:
      typeof obj.bg_night_asset_id === 'string' && obj.bg_night_asset_id
        ? obj.bg_night_asset_id
        : null,
    bg_night_image_url:
      typeof obj.bg_night_image_url === 'string' && obj.bg_night_image_url
        ? obj.bg_night_image_url
        : null,
    time_of_day_override: validTod,
    day_prompt: typeof obj.day_prompt === 'string' ? obj.day_prompt : '',
    night_prompt: typeof obj.night_prompt === 'string' ? obj.night_prompt : '',
    bg_cleared: bgCleared,
    has_preset_bg: hasPresetBg,
    has_custom_bg: hasCustomBg,
    bg_mode: bgMode,
  };
}

export function normalizeWorldSummary(raw: Record<string, unknown>): WorldSummary {
  const name = typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim() : '潮汐小镇';
  const badgeRaw = typeof raw.badge_char === 'string' ? raw.badge_char.trim() : '';
  const rulesRaw =
    raw.rules && typeof raw.rules === 'object' && !Array.isArray(raw.rules)
      ? (raw.rules as Record<string, unknown>)
      : undefined;
  return {
    id: String(raw.id ?? 'tide_town'),
    name,
    badge_char: badgeRaw || name[0] || '潮',
    subtitle: typeof raw.subtitle === 'string' ? raw.subtitle : '',
    genre_style: typeof raw.genre_style === 'string' && raw.genre_style ? raw.genre_style : 'slice_of_life',
    theme_key: resolveWorldThemeKey(raw.theme_key),
    world_prompt: typeof raw.world_prompt === 'string' ? raw.world_prompt : undefined,
    visual_style_prompt: typeof raw.visual_style_prompt === 'string' ? raw.visual_style_prompt : '',
    map_negative_prompt: typeof raw.map_negative_prompt === 'string' ? raw.map_negative_prompt : undefined,
    map_config: raw.map_config ? normalizeMapConfig(raw.map_config) : undefined,
    default_spawn_room_id:
      typeof raw.default_spawn_room_id === 'string' && raw.default_spawn_room_id
        ? raw.default_spawn_room_id
        : null,
    user_bedroom_room_id:
      typeof raw.user_bedroom_room_id === 'string' && raw.user_bedroom_room_id
        ? raw.user_bedroom_room_id
        : null,
    home_place_id:
      typeof raw.home_place_id === 'string' && raw.home_place_id ? raw.home_place_id : null,
    rules: rulesRaw,
    is_builtin: Boolean(raw.is_builtin),
    is_active: typeof raw.is_active === 'boolean' ? raw.is_active : undefined,
    sort_order: asOptionalNumber(raw.sort_order),
    place_count: asOptionalNumber(raw.place_count),
    room_count: asOptionalNumber(raw.room_count),
    created_at: typeof raw.created_at === 'string' ? raw.created_at : undefined,
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : undefined,
  };
}

function normalizeScheduleStartMinute(val: unknown): number {
  const num = asOptionalNumber(val);
  if (num === undefined) return 0;
  const clamped = Math.max(0, Math.min(45, Math.floor(num)));
  return Math.floor(clamped / 15) * 15;
}

function normalizeScheduleDurationMinutes(val: unknown, startMinute: number): number {
  const maxRemaining = Math.max(15, 60 - startMinute);
  const num = asOptionalNumber(val);
  if (num === undefined) return maxRemaining;
  const clamped = Math.max(15, Math.min(maxRemaining, Math.round(num / 15) * 15));
  return clamped;
}

export function formatScheduleTimeLabel(
  hour: number,
  startMinute = 0,
  durationMinutes = 60,
): string {
  const h = Number.isFinite(hour) ? Math.max(0, Math.min(23, Math.floor(hour))) : 0;
  const sm = normalizeScheduleStartMinute(startMinute);
  const dm = normalizeScheduleDurationMinutes(durationMinutes, sm);
  const hh = String(h).padStart(2, '0');
  if (sm === 0 && dm === 60) {
    return `${hh}:00`;
  }
  const endTotal = sm + dm;
  const endStr =
    endTotal >= 60
      ? `${String(h + 1).padStart(2, '0')}:00`
      : `${hh}:${String(endTotal).padStart(2, '0')}`;
  return `${hh}:${String(sm).padStart(2, '0')}–${endStr}`;
}

function normalizeOptionalSleepState(val: unknown): SleepState | undefined {
  if (typeof val !== 'string') return undefined;
  const normalized = val.trim().toLowerCase();
  if (normalized === 'awake' || normalized === 'drowsy' || normalized === 'asleep') {
    return normalized;
  }
  return undefined;
}

function normalizeScheduleSlot(raw: Record<string, unknown>): ScheduleSlot {
  const companion = safeParseJson<string[]>(
    raw.companion_with ?? raw.companion_with_json,
    [],
  );
  const hour = Number(raw.hour ?? 0);
  const startMinute = normalizeScheduleStartMinute(raw.start_minute);
  const durationMinutes = normalizeScheduleDurationMinutes(raw.duration_minutes, startMinute);
  const endMinute = Math.min(60, startMinute + durationMinutes);
  const rawLabel = typeof raw.time_label === 'string' ? raw.time_label.trim() : '';
  const timeLabel = rawLabel || formatScheduleTimeLabel(hour, startMinute, durationMinutes);
  const sleepState = normalizeOptionalSleepState(raw.sleep_state);
  const rawIsSleep = asOptionalNullableBoolean(raw.is_sleep);
  const isSleep =
    typeof rawIsSleep === 'boolean'
      ? rawIsSleep
      : sleepState !== undefined
        ? sleepState === 'asleep'
        : undefined;
  return {
    id: Number(raw.id ?? 0),
    character_id: String(raw.character_id ?? ''),
    local_date: String(raw.local_date ?? ''),
    hour,
    start_minute: startMinute,
    duration_minutes: durationMinutes,
    end_minute: endMinute,
    time_label: timeLabel,
    room_id: typeof raw.room_id === 'string' ? raw.room_id : null,
    room_name: typeof raw.room_name === 'string' ? raw.room_name : null,
    place_id: typeof raw.place_id === 'string' ? raw.place_id : null,
    place_name: typeof raw.place_name === 'string' ? raw.place_name : null,
    activity: typeof raw.activity === 'string' ? raw.activity : '',
    detail_note: typeof raw.detail_note === 'string' ? raw.detail_note : '',
    companion_with: Array.isArray(companion) ? companion : [],
    status: typeof raw.status === 'string' ? raw.status : 'planned',
    ...(sleepState !== undefined ? { sleep_state: sleepState } : {}),
    ...(isSleep !== undefined ? { is_sleep: isSleep } : {}),
    execution_receipt:
      typeof raw.execution_receipt === 'string' ? raw.execution_receipt : null,
    source: typeof raw.source === 'string' ? raw.source : 'daily_gen',
    locked_by_user: Boolean(raw.locked_by_user),
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : '',
  };
}

function normalizeScheduleRevision(raw: Record<string, unknown>): ScheduleRevision {
  const before = safeParseJson<ScheduleRevisionSnapshot>(
    raw.before ?? raw.before_json,
    {},
  );
  const after = safeParseJson<ScheduleRevisionSnapshot>(
    raw.after ?? raw.after_json,
    {},
  );
  const startMinute = normalizeScheduleStartMinute(raw.start_minute);
  const durationMinutes = normalizeScheduleDurationMinutes(raw.duration_minutes, startMinute);
  return {
    id: Number(raw.id ?? 0),
    character_id: String(raw.character_id ?? ''),
    local_date: String(raw.local_date ?? ''),
    hour: Number(raw.hour ?? 0),
    start_minute: startMinute,
    duration_minutes: durationMinutes,
    before: before && typeof before === 'object' ? before : {},
    after: after && typeof after === 'object' ? after : {},
    reason: typeof raw.reason === 'string' ? raw.reason : '',
    trigger_type: typeof raw.trigger_type === 'string' ? raw.trigger_type : 'manual',
    trigger_message_id:
      typeof raw.trigger_message_id === 'number' ? raw.trigger_message_id : null,
    trace_id: typeof raw.trace_id === 'string' ? raw.trace_id : null,
    created_at: typeof raw.created_at === 'string' ? raw.created_at : '',
  };
}

// --- M3 Normalizers ---

function normalizeWorldbookEntry(raw: Record<string, unknown>): WorldbookEntry {
  const triggerModeRaw = String(raw.trigger_mode ?? 'keyword');
  const triggerMode: WorldbookTriggerMode =
    triggerModeRaw === 'constant' || triggerModeRaw === 'regex' ? triggerModeRaw : 'keyword';

  const secLogicRaw = String(raw.secondary_logic ?? 'and_any');
  const secondaryLogic: WorldbookSecondaryLogic =
    secLogicRaw === 'and_all' || secLogicRaw === 'not_any' ? secLogicRaw : 'and_any';

  const slotRaw = String(raw.insertion_slot ?? 'dynamic_tail');
  const insertionSlot: WorldbookInsertionSlot =
    slotRaw === 'static_prefix' ? 'static_prefix' : 'dynamic_tail';

  return {
    id: String(raw.id ?? ''),
    name: String(raw.name ?? ''),
    // NEVER .trim() worldbook content! Preserve verbatim.
    content: typeof raw.content === 'string' ? raw.content : '',
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
    trigger_mode: triggerMode,
    keywords: asStringArray(raw.keywords ?? raw.keywords_json),
    secondary_keys: asStringArray(raw.secondary_keys ?? raw.secondary_keys_json),
    secondary_logic: secondaryLogic,
    scan_depth: asOptionalNumber(raw.scan_depth) ?? 6,
    insertion_slot: insertionSlot,
    priority: asOptionalNumber(raw.priority) ?? 100,
    scope_character_id:
      typeof raw.scope_character_id === 'string' && raw.scope_character_id
        ? raw.scope_character_id
        : null,
    scope_place_id:
      typeof raw.scope_place_id === 'string' && raw.scope_place_id ? raw.scope_place_id : null,
    scope_room_id:
      typeof raw.scope_room_id === 'string' && raw.scope_room_id ? raw.scope_room_id : null,
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : '',
  };
}

function normalizeWorldbookTestResult(raw: Record<string, unknown>): WorldbookTestResult {
  const matchedRaw = Array.isArray(raw.matched_entries) ? raw.matched_entries : [];
  const droppedRaw = Array.isArray(raw.dropped_items) ? raw.dropped_items : [];

  const matched_entries: WorldbookMatchedEntry[] = matchedRaw.map((item) => {
    const m = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
    return {
      id: String(m.id ?? ''),
      name: String(m.name ?? m.id ?? ''),
      trigger_mode: String(m.trigger_mode ?? 'keyword'),
      hit: String(m.hit ?? m.matched_keyword ?? ''),
      insertion_slot: String(m.insertion_slot ?? 'dynamic_tail'),
      recursion_depth: asOptionalNumber(m.recursion_depth) ?? 0,
      chars: asOptionalNumber(m.chars) ?? 0,
      priority: asOptionalNumber(m.priority),
    };
  });

  const dropped_items: WorldbookDroppedItem[] = droppedRaw.map((item) => {
    const d = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
    return {
      source: String(d.source ?? d.id ?? ''),
      id: typeof d.id === 'string' ? d.id : undefined,
      name: typeof d.name === 'string' ? d.name : undefined,
      reason: String(d.reason ?? 'budget'),
      chars: asOptionalNumber(d.chars),
      priority: asOptionalNumber(d.priority),
      insertion_slot: typeof d.insertion_slot === 'string' ? d.insertion_slot : undefined,
    };
  });

  return {
    static_entries: Array.isArray(raw.static_entries)
      ? (raw.static_entries as Array<Record<string, unknown>>)
      : [],
    dynamic_entries: Array.isArray(raw.dynamic_entries)
      ? (raw.dynamic_entries as Array<Record<string, unknown>>)
      : [],
    static_text: typeof raw.static_text === 'string' ? raw.static_text : '',
    dynamic_text: typeof raw.dynamic_text === 'string' ? raw.dynamic_text : '',
    matched_entries,
    dropped_items,
    max_chars: asOptionalNumber(raw.max_chars) ?? 2500,
    used_chars: asOptionalNumber(raw.used_chars) ?? 0,
  };
}

function normalizeCoreCard(raw: Record<string, unknown>): CharacterCoreCard {
  return {
    id: Number(raw.id ?? 0),
    character_id: String(raw.character_id ?? ''),
    label: String(raw.label ?? ''),
    kind: String(raw.kind ?? 'profile'),
    content: typeof raw.content === 'string' ? raw.content : '',
    priority: asOptionalNumber(raw.priority) ?? 50,
    enabled: raw.enabled === undefined ? true : Boolean(raw.enabled),
    updated_by: String(raw.updated_by ?? 'user'),
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : '',
  };
}

function normalizeMemoryItem(raw: Record<string, unknown>): MemoryItem {
  const feedback = safeParseJson<Record<string, unknown>>(
    raw.mention_feedback ?? raw.mention_feedback_json,
    {},
  );
  return {
    id: Number(raw.id ?? 0),
    character_id: String(raw.character_id ?? ''),
    tier: String(raw.tier ?? 'atom'),
    atom_type: String(raw.atom_type ?? 'unknown'),
    durability: String(raw.durability ?? 'normal'),
    imprint_level: String(raw.imprint_level ?? 'normal'),
    diary_date: typeof raw.diary_date === 'string' && raw.diary_date ? raw.diary_date : null,
    subject: typeof raw.subject === 'string' ? raw.subject : '',
    polarity: String(raw.polarity ?? 'affirm'),
    content: typeof raw.content === 'string' ? raw.content : '',
    evidence_excerpt:
      typeof raw.evidence_excerpt === 'string' && raw.evidence_excerpt
        ? raw.evidence_excerpt
        : null,
    topics: asStringArray(raw.topics ?? raw.topics_json),
    importance: asOptionalNumber(raw.importance) ?? 0.5,
    salience: asOptionalNumber(raw.salience) ?? 0.5,
    reinforcement_count: asOptionalNumber(raw.reinforcement_count) ?? 0,
    mention_policy: String(raw.mention_policy ?? 'direct'),
    event_time: typeof raw.event_time === 'string' && raw.event_time ? raw.event_time : null,
    valid_from: typeof raw.valid_from === 'string' && raw.valid_from ? raw.valid_from : null,
    valid_to: typeof raw.valid_to === 'string' && raw.valid_to ? raw.valid_to : null,
    superseded_by: asOptionalNumber(raw.superseded_by) ?? null,
    mention_feedback: feedback && typeof feedback === 'object' && !Array.isArray(feedback) ? feedback : {},
    source_msg_ids: asNumberArray(raw.source_msg_ids ?? raw.source_msg_ids_json),
    status: String(raw.status ?? 'active'),
    last_accessed_at:
      typeof raw.last_accessed_at === 'string' && raw.last_accessed_at
        ? raw.last_accessed_at
        : null,
    created_at: typeof raw.created_at === 'string' ? raw.created_at : '',
    updated_at: typeof raw.updated_at === 'string' ? raw.updated_at : '',
  };
}

function normalizeRecallCandidate(raw: Record<string, unknown>): MemoryRecallCandidate {
  const nested =
    raw.memory && typeof raw.memory === 'object' && !Array.isArray(raw.memory)
      ? (raw.memory as Record<string, unknown>)
      : null;
  const scores =
    raw.scores && typeof raw.scores === 'object' && !Array.isArray(raw.scores)
      ? (raw.scores as Record<string, unknown>)
      : null;
  const merged = { ...(nested ?? {}), ...raw };

  return {
    ...merged,
    id: Number(merged.id ?? merged.memory_id ?? 0),
    character_id: typeof merged.character_id === 'string' ? merged.character_id : undefined,
    tier: typeof merged.tier === 'string' ? merged.tier : undefined,
    atom_type: typeof merged.atom_type === 'string' ? merged.atom_type : undefined,
    imprint_level: typeof merged.imprint_level === 'string' ? merged.imprint_level : undefined,
    mention_policy: typeof merged.mention_policy === 'string' ? merged.mention_policy : undefined,
    content: typeof merged.content === 'string' ? merged.content : '',
    evidence_excerpt:
      typeof merged.evidence_excerpt === 'string' && merged.evidence_excerpt
        ? merged.evidence_excerpt
        : null,
    score: asOptionalNumber(
      merged.score ?? merged.final_score ?? merged.total_score ?? scores?.final ?? scores?.total,
    ),
    fts_score: asOptionalNumber(
      merged.fts_score ?? merged.bm25_score ?? merged.sparse_score ?? scores?.fts ?? scores?.bm25,
    ),
    vector_score: asOptionalNumber(
      merged.vector_score ??
        merged.dense_score ??
        merged.cosine_score ??
        scores?.vector ??
        scores?.dense,
    ),
    graph_score: asOptionalNumber(
      merged.graph_score ?? merged.graph_boost ?? scores?.graph,
    ),
    rerank_score: asOptionalNumber(merged.rerank_score ?? scores?.rerank),
    freshness: asOptionalNumber(
      merged.freshness ?? merged.freshness_multiplier ?? merged.decay_multiplier ?? scores?.freshness,
    ),
    emotion_mod: asOptionalNumber(
      merged.emotion_mod ?? merged.emotion_modulation ?? scores?.emotion_mod,
    ),
    importance: asOptionalNumber(merged.importance),
    channels: Array.isArray(merged.channels)
      ? merged.channels.map((c) => String(c))
      : Array.isArray(merged.sources)
        ? merged.sources.map((c) => String(c))
        : undefined,
  };
}

function normalizeBlockedCandidate(raw: Record<string, unknown>): MemoryBlockedCandidate {
  const nested =
    raw.memory && typeof raw.memory === 'object' && !Array.isArray(raw.memory)
      ? (raw.memory as Record<string, unknown>)
      : null;
  const merged = { ...(nested ?? {}), ...raw };
  return {
    ...merged,
    id: (merged.id ?? merged.memory_id ?? '-') as number | string,
    reason: String(merged.reason ?? merged.block_reason ?? 'filtered'),
    content:
      typeof merged.content === 'string'
        ? merged.content
        : typeof merged.snippet === 'string'
          ? merged.snippet
          : undefined,
    tier: typeof merged.tier === 'string' ? merged.tier : undefined,
    status: typeof merged.status === 'string' ? merged.status : undefined,
    mention_policy: typeof merged.mention_policy === 'string' ? merged.mention_policy : undefined,
  };
}

function normalizeRecallTestResult(raw: Record<string, unknown>): MemoryRecallTestResult {
  const recalledRaw = Array.isArray(raw.recalled)
    ? raw.recalled
    : Array.isArray(raw.memories)
      ? raw.memories
      : Array.isArray(raw.items)
        ? raw.items
        : [];
  const blockedRaw = Array.isArray(raw.blocked_candidates)
    ? raw.blocked_candidates
    : Array.isArray(raw.blocked)
      ? raw.blocked
      : [];

  return {
    route_layer: String(raw.route_layer ?? 'standard_recall'),
    route_reason: typeof raw.route_reason === 'string' ? raw.route_reason : undefined,
    window_label: typeof raw.window_label === 'string' ? raw.window_label : null,
    degraded_to_fts: Boolean(raw.degraded_to_fts),
    recalled: recalledRaw.map((item) =>
      normalizeRecallCandidate((item && typeof item === 'object' ? item : {}) as Record<string, unknown>),
    ),
    blocked_candidates: blockedRaw.map((item) =>
      normalizeBlockedCandidate((item && typeof item === 'object' ? item : {}) as Record<string, unknown>),
    ),
    memory_briefing_text:
      typeof raw.memory_briefing_text === 'string'
        ? raw.memory_briefing_text
        : typeof raw.memory_briefing === 'string'
          ? raw.memory_briefing
          : '',
    relevant_memories_text:
      typeof raw.relevant_memories_text === 'string'
        ? raw.relevant_memories_text
        : typeof raw.relevant_memories === 'string'
          ? raw.relevant_memories
          : '',
    core_cards_text: typeof raw.core_cards_text === 'string' ? raw.core_cards_text : undefined,
  };
}

// --- Character Reference Image APIs (standalone & attached to `api`) ---

export async function uploadCharacterRefImage(
  charId: string,
  file: File,
  opts?: CharacterRefImageOptions,
): Promise<Character> {
  const form = new FormData();
  form.append('file', file);
  if (opts?.set_as_avatar !== undefined) {
    form.append('set_as_avatar', opts.set_as_avatar ? 'true' : 'false');
  }
  if (opts?.extract_tags !== undefined) {
    form.append('extract_tags', opts.extract_tags ? 'true' : 'false');
  }
  if (opts?.overwrite_tags !== undefined) {
    form.append('overwrite_tags', opts.overwrite_tags ? 'true' : 'false');
  }
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/characters/${encodeURIComponent(charId)}/reference-image`,
    {
      method: 'POST',
      body: form,
      isFormData: true,
      timeoutMs: UPLOAD_REQUEST_TIMEOUT_MS,
    },
  );
  return normalizeCharacter((raw.character ?? raw) as Record<string, unknown>);
}

export async function adoptCharacterRefFromGallery(
  charId: string,
  generatedImageId: string,
  opts?: CharacterRefImageOptions,
): Promise<Character> {
  const body: Record<string, unknown> = {
    generated_image_id: generatedImageId,
  };
  if (opts?.set_as_avatar !== undefined) body.set_as_avatar = opts.set_as_avatar;
  if (opts?.extract_tags !== undefined) body.extract_tags = opts.extract_tags;
  if (opts?.overwrite_tags !== undefined) body.overwrite_tags = opts.overwrite_tags;
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/characters/${encodeURIComponent(charId)}/reference-image`,
    {
      method: 'POST',
      body: JSON.stringify(body),
      timeoutMs: UPLOAD_REQUEST_TIMEOUT_MS,
    },
  );
  return normalizeCharacter((raw.character ?? raw) as Record<string, unknown>);
}

export async function generateCharacterRefImage(
  charId: string,
  body?: GenerateCharacterRefImagePayload,
): Promise<GenerateCharacterRefImageResponse> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/characters/${encodeURIComponent(charId)}/reference-image/generate`,
    {
      method: 'POST',
      body: JSON.stringify(body ?? {}),
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    },
  );
  return {
    character: normalizeCharacter((raw.character ?? raw) as Record<string, unknown>),
    generated_image_id: String(raw.generated_image_id ?? ''),
    backend_used: String(raw.backend_used ?? ''),
    prompt_used: String(raw.prompt_used ?? ''),
  };
}

export async function setCharacterRefAsAvatar(charId: string): Promise<Character> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/characters/${encodeURIComponent(charId)}/reference-image/set-avatar`,
    {
      method: 'POST',
    },
  );
  return normalizeCharacter((raw.character ?? raw) as Record<string, unknown>);
}

export async function deleteCharacterRefImage(charId: string): Promise<Character> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/characters/${encodeURIComponent(charId)}/reference-image`,
    {
      method: 'DELETE',
    },
  );
  return normalizeCharacter((raw.character ?? raw) as Record<string, unknown>);
}

// --- User Persona Reference Image APIs (standalone & attached to `api`) ---

export async function uploadUserReferenceImage(
  file: File,
  options?: UserRefImageUploadOptions,
): Promise<UserRefImageMutationResponse> {
  const form = new FormData();
  form.append('file', file);
  if (options?.extractTags !== undefined) {
    form.append('extract_tags', options.extractTags ? 'true' : 'false');
  }
  if (options?.overwriteTags !== undefined) {
    form.append('overwrite_tags', options.overwriteTags ? 'true' : 'false');
  }
  const raw = await apiRequest<Record<string, unknown>>(
    '/api/system/user-persona/reference-image',
    {
      method: 'POST',
      body: form,
      isFormData: true,
      timeoutMs: UPLOAD_REQUEST_TIMEOUT_MS,
    },
  );
  return {
    user_persona: normalizeUserPersona(raw.user_persona ?? raw),
    extracted_tags: asOptionalNullableString(raw.extracted_tags) ?? null,
    extract_error: asOptionalNullableString(raw.extract_error) ?? null,
  };
}

export async function extractUserAppearanceTags(
  overwriteTags = true,
): Promise<UserRefImageMutationResponse> {
  const raw = await apiRequest<Record<string, unknown>>(
    '/api/system/user-persona/extract-tags',
    {
      method: 'POST',
      body: JSON.stringify({ overwrite_tags: overwriteTags }),
      timeoutMs: UPLOAD_REQUEST_TIMEOUT_MS,
    },
  );
  return {
    user_persona: normalizeUserPersona(raw.user_persona ?? raw),
    extracted_tags: asOptionalNullableString(raw.extracted_tags) ?? null,
    extract_error: asOptionalNullableString(raw.extract_error) ?? null,
  };
}

export async function deleteUserReferenceImage(): Promise<UserRefImageDeleteResponse> {
  const raw = await apiRequest<Record<string, unknown>>(
    '/api/system/user-persona/reference-image',
    {
      method: 'DELETE',
    },
  );
  return {
    user_persona: normalizeUserPersona(raw.user_persona ?? raw),
  };
}

// --- Wave 1D & Named Standalone API Helpers (also attached to `api`) ---

export interface LoginOptions {
  device_name?: string;
  device_type?: 'web' | 'android_apk' | string;
  issue_token?: boolean;
}

export async function login(payload: LoginRequest): Promise<LoginResponse>;
export async function login(password: string, opts?: LoginOptions): Promise<LoginResponse>;
export async function login(
  passwordOrPayload: string | LoginRequest,
  opts?: LoginOptions,
): Promise<LoginResponse> {
  const payload: LoginRequest =
    typeof passwordOrPayload === 'string'
      ? {
          password: passwordOrPayload,
          device_name:
            opts?.device_name ??
            (opts?.device_type === 'android_apk' ? 'Android APK' : 'Web Browser'),
          device_type: opts?.device_type ?? 'web',
          issue_token: opts?.issue_token ?? opts?.device_type === 'android_apk',
        }
      : passwordOrPayload;
  const res = await apiRequest<LoginResponse>('/api/auth/login', {
    method: 'POST',
    body: JSON.stringify(payload),
    skipAuthCallback: true,
  });
  if (
    !res ||
    typeof res !== 'object' ||
    Array.isArray(res) ||
    (res.authenticated !== true && res.ok !== true)
  ) {
    throw new ApiError(0, 'INVALID_SERVER_RESPONSE', INVALID_SERVER_RESPONSE_MESSAGE);
  }
  if (res.token && typeof res.token === 'string' && res.token.trim()) {
    setStoredToken(res.token.trim());
  }
  return res;
}

function normalizeMapAssetUploadResponse(
  raw: Record<string, unknown>,
  fallbackRole: string,
): MapAssetUploadResponse {
  const mapConfig = raw.map_config ? normalizeMapConfig(raw.map_config) : undefined;
  const floor =
    raw.floor && typeof raw.floor === 'object' && !Array.isArray(raw.floor)
      ? normalizePlaceFloor(raw.floor as Record<string, unknown>)
      : undefined;
  const floors = normalizePlaceFloors(raw.floors);
  const rawBgMode = raw.bg_mode ?? floor?.bg_mode ?? mapConfig?.bg_mode;
  const bgMode: MapBgMode | undefined =
    rawBgMode === 'preset' || rawBgMode === 'custom' || rawBgMode === 'svg'
      ? rawBgMode
      : undefined;
  const url = typeof raw.url === 'string' ? raw.url : (floor?.image_url ?? '');
  return {
    asset_id: String(raw.asset_id ?? raw.id ?? ''),
    url,
    image_url:
      typeof raw.image_url === 'string'
        ? raw.image_url
        : raw.image_url === null
          ? null
          : floor?.image_url,
    etag: typeof raw.etag === 'string' ? raw.etag : null,
    role: typeof raw.role === 'string' ? raw.role : fallbackRole,
    target_id: typeof raw.target_id === 'string' ? raw.target_id : null,
    place_id: typeof raw.place_id === 'string' ? raw.place_id : undefined,
    floor_id: typeof raw.floor_id === 'string' ? raw.floor_id : floor?.id,
    mime: typeof raw.mime === 'string' ? raw.mime : undefined,
    bytes: asOptionalNumber(raw.bytes),
    sha256: typeof raw.sha256 === 'string' ? raw.sha256 : undefined,
    source_generated_image_id:
      typeof raw.source_generated_image_id === 'string'
        ? raw.source_generated_image_id
        : undefined,
    bg_mode: bgMode,
    bg_cleared:
      typeof raw.bg_cleared === 'boolean'
        ? raw.bg_cleared
        : (floor?.bg_cleared ?? mapConfig?.bg_cleared),
    has_preset_bg:
      typeof raw.has_preset_bg === 'boolean' ? raw.has_preset_bg : mapConfig?.has_preset_bg,
    has_preset: typeof raw.has_preset === 'boolean' ? raw.has_preset : floor?.has_preset,
    has_custom_bg:
      typeof raw.has_custom_bg === 'boolean' ? raw.has_custom_bg : mapConfig?.has_custom_bg,
    has_custom: typeof raw.has_custom === 'boolean' ? raw.has_custom : floor?.has_custom,
    map_config: mapConfig,
    floor,
    floors,
  };
}

function normalizeFloorplanAssetResponse(
  raw: Record<string, unknown>,
  fallbackPlaceId: string,
  fallbackFloorId: string,
): FloorplanAssetResponse {
  const floors = normalizePlaceFloors(raw.floors) ?? [];
  const floorRaw =
    raw.floor && typeof raw.floor === 'object' && !Array.isArray(raw.floor)
      ? normalizePlaceFloor(raw.floor as Record<string, unknown>)
      : (floors.find((f) => f.id === fallbackFloorId) ??
          normalizePlaceFloor({
            id: raw.floor_id ?? fallbackFloorId,
            image_url: raw.image_url,
            has_preset: raw.has_preset,
            has_custom: raw.has_custom,
            bg_mode: raw.bg_mode,
            bg_cleared: raw.bg_cleared,
          }));
  const rawBgMode = raw.bg_mode ?? floorRaw.bg_mode;
  const bgMode: MapBgMode =
    rawBgMode === 'preset' || rawBgMode === 'custom' || rawBgMode === 'svg'
      ? rawBgMode
      : floorRaw.bg_mode;
  return {
    cleared: typeof raw.cleared === 'boolean' ? raw.cleared : undefined,
    restored: typeof raw.restored === 'boolean' ? raw.restored : undefined,
    place_id: typeof raw.place_id === 'string' && raw.place_id ? raw.place_id : fallbackPlaceId,
    floor_id: typeof raw.floor_id === 'string' && raw.floor_id ? raw.floor_id : floorRaw.id,
    bg_mode: bgMode,
    bg_cleared:
      typeof raw.bg_cleared === 'boolean' ? raw.bg_cleared : Boolean(floorRaw.bg_cleared),
    has_preset: typeof raw.has_preset === 'boolean' ? raw.has_preset : floorRaw.has_preset,
    has_custom: typeof raw.has_custom === 'boolean' ? raw.has_custom : floorRaw.has_custom,
    image_url:
      typeof raw.image_url === 'string'
        ? raw.image_url
        : raw.image_url === null
          ? null
          : floorRaw.image_url,
    floor: floorRaw,
    floors,
  };
}

export async function createPlace(payload: PlaceCreatePayload): Promise<TownMapPlace> {
  const raw = await apiRequest<Record<string, unknown>>('/api/places', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return normalizeTownMapPlace((raw.place ?? raw) as Record<string, unknown>);
}

export async function updatePlace(
  placeId: string,
  patch: PlaceUpdatePayload,
): Promise<TownMapPlace> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/places/${encodeURIComponent(placeId)}`,
    {
      method: 'PUT',
      body: JSON.stringify(patch),
    },
  );
  return normalizeTownMapPlace((raw.place ?? raw) as Record<string, unknown>);
}

export async function deletePlace(placeId: string): Promise<{ deleted: boolean; id: string }> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/places/${encodeURIComponent(placeId)}`,
    { method: 'DELETE' },
  );
  return {
    deleted: raw?.deleted === undefined ? true : Boolean(raw.deleted),
    id: typeof raw?.id === 'string' ? raw.id : placeId,
  };
}

export async function createRoom(payload: RoomCreatePayload): Promise<Room> {
  const raw = await apiRequest<Record<string, unknown>>('/api/rooms', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return normalizeRoom((raw.room ?? raw) as Record<string, unknown>, payload.place_id);
}

export async function updateRoom(roomId: string, patch: RoomUpdatePayload): Promise<Room> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/rooms/${encodeURIComponent(roomId)}`,
    {
      method: 'PUT',
      body: JSON.stringify(patch),
    },
  );
  return normalizeRoom((raw.room ?? raw) as Record<string, unknown>);
}

export async function deleteRoom(roomId: string): Promise<{ deleted: boolean; id: string }> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/rooms/${encodeURIComponent(roomId)}`,
    { method: 'DELETE' },
  );
  return {
    deleted: raw?.deleted === undefined ? true : Boolean(raw.deleted),
    id: typeof raw?.id === 'string' ? raw.id : roomId,
  };
}

export async function updatePlaceFloors(
  placeId: string,
  floors: FloorItemInput[],
): Promise<PlaceFloorsUpdateResponse> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/places/${encodeURIComponent(placeId)}/floors`,
    {
      method: 'PUT',
      body: JSON.stringify({ floors }),
    },
  );
  return {
    place_id: typeof raw.place_id === 'string' && raw.place_id ? raw.place_id : placeId,
    floors: normalizePlaceFloors(raw.floors) ?? [],
  };
}

export async function uploadMapAsset(
  file: File,
  role: MapAssetRole | string = 'town_bg',
  targetId?: string,
  floorId?: string,
  worldId?: string,
): Promise<MapAssetUploadResponse> {
  const form = new FormData();
  form.append('file', file);
  form.append('role', role);
  if (targetId && targetId.trim()) {
    form.append('target_id', targetId.trim());
  }
  if (floorId && floorId.trim()) {
    form.append('floor_id', floorId.trim());
  }
  if (worldId && worldId.trim()) {
    form.append('world_id', worldId.trim());
  }
  const raw = await apiRequest<Record<string, unknown>>('/api/map/assets', {
    method: 'POST',
    body: form,
    isFormData: true,
    timeoutMs: UPLOAD_REQUEST_TIMEOUT_MS,
  });
  return normalizeMapAssetUploadResponse(raw, role);
}

export async function adoptMapAssetFromGallery(body: {
  generated_image_id: string;
  role: MapAssetRole;
  target_id?: string;
  floor_id?: string;
  world_id?: string;
}): Promise<MapAssetUploadResponse> {
  const payload: Record<string, unknown> = {
    generated_image_id: body.generated_image_id,
    role: body.role,
  };
  if (body.target_id !== undefined && body.target_id !== '') {
    payload.target_id = body.target_id;
  }
  if (body.floor_id !== undefined && body.floor_id.trim() !== '') {
    payload.floor_id = body.floor_id.trim();
  }
  if (body.world_id !== undefined && body.world_id.trim() !== '') {
    payload.world_id = body.world_id.trim();
  }
  const raw = await apiRequest<Record<string, unknown>>('/api/map/assets/from-gallery', {
    method: 'POST',
    body: JSON.stringify(payload),
    timeoutMs: UPLOAD_REQUEST_TIMEOUT_MS,
  });
  return normalizeMapAssetUploadResponse(raw, body.role);
}

export const adoptGalleryImageAsMapAsset = adoptMapAssetFromGallery;

export async function updateMapConfig(body: MapConfigUpdatePayload): Promise<MapConfig> {
  const raw = await apiRequest<Record<string, unknown>>('/api/map/config', {
    method: 'PUT',
    body: JSON.stringify(body),
  });
  return normalizeMapConfig(raw.map_config ?? raw);
}

export async function clearPlaceCover(
  placeId: string,
): Promise<{ cleared: boolean; place_id: string; place: TownMapPlace }> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/map/places/${encodeURIComponent(placeId)}/cover`,
    { method: 'DELETE' },
  );
  return {
    cleared: raw.cleared === undefined ? true : Boolean(raw.cleared),
    place_id: typeof raw.place_id === 'string' && raw.place_id ? raw.place_id : placeId,
    place: normalizeTownMapPlace((raw.place ?? {}) as Record<string, unknown>),
  };
}

/** `?delete_custom=true` suffix — omitted by default so map bg switches stay lossless. */
function deleteCustomQuery(opts?: { deleteCustom?: boolean }): string {
  return opts?.deleteCustom === true ? '?delete_custom=true' : '';
}

/** Town-bg query string: optional `world_id` plus opt-in `delete_custom=true`. */
function buildTownBgQuery(worldId?: string, opts?: { deleteCustom?: boolean }): string {
  const qs = new URLSearchParams();
  if (worldId?.trim()) qs.set('world_id', worldId.trim());
  if (opts?.deleteCustom === true) qs.set('delete_custom', 'true');
  const str = qs.toString();
  return str ? `?${str}` : '';
}

export async function clearRoomBg(
  roomId: string,
): Promise<{ cleared: boolean; room_id: string; room: Room }> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/map/rooms/${encodeURIComponent(roomId)}/bg`,
    { method: 'DELETE' },
  );
  return {
    cleared: raw.cleared === undefined ? true : Boolean(raw.cleared),
    room_id: typeof raw.room_id === 'string' && raw.room_id ? raw.room_id : roomId,
    room: normalizeRoom((raw.room ?? {}) as Record<string, unknown>),
  };
}

export async function clearFloorplanAsset(
  placeId: string,
  floorId: string,
  opts?: { deleteCustom?: boolean },
): Promise<FloorplanAssetResponse> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/map/assets/floorplan/${encodeURIComponent(placeId)}/${encodeURIComponent(floorId)}${deleteCustomQuery(opts)}`,
    { method: 'DELETE' },
  );
  return normalizeFloorplanAssetResponse(raw, placeId, floorId);
}

export async function restorePresetFloorplan(
  placeId: string,
  floorId: string,
  opts?: { deleteCustom?: boolean },
): Promise<FloorplanAssetResponse> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/map/assets/floorplan/${encodeURIComponent(placeId)}/${encodeURIComponent(floorId)}/restore-preset${deleteCustomQuery(opts)}`,
    { method: 'POST' },
  );
  return normalizeFloorplanAssetResponse(raw, placeId, floorId);
}

export async function patchScheduleSlot(
  slotId: number,
  patch: ScheduleSlotPatchPayload,
): Promise<ScheduleSlot> {
  const raw = await apiRequest<Record<string, unknown>>(`/api/schedules/slots/${slotId}`, {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });
  return normalizeScheduleSlot((raw.slot ?? raw) as Record<string, unknown>);
}

export const updateScheduleSlot = patchScheduleSlot;

export async function inviteScheduleSlot(
  body: ScheduleInvitePayload,
): Promise<ScheduleInviteResponse> {
  const payload: Record<string, unknown> = {
    character_id: body.character_id,
    hour: body.hour,
  };
  if (body.date !== undefined) payload.date = body.date;
  if (body.slot_id !== undefined && body.slot_id !== null) payload.slot_id = body.slot_id;
  if (body.start_minute !== undefined && body.start_minute !== null) {
    payload.start_minute = body.start_minute;
  }
  if (body.duration_minutes !== undefined && body.duration_minutes !== null) {
    payload.duration_minutes = body.duration_minutes;
  }
  if (body.activity !== undefined) payload.activity = body.activity;
  if (body.room_id !== undefined) payload.room_id = body.room_id;
  if (body.detail_note !== undefined) payload.detail_note = body.detail_note;

  const raw = await apiRequest<Record<string, unknown>>('/api/schedule/invite', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  const slot = normalizeScheduleSlot((raw.slot ?? {}) as Record<string, unknown>);
  const ctxRaw = (raw.invite_context && typeof raw.invite_context === 'object'
    ? raw.invite_context
    : {}) as Record<string, unknown>;
  const suggestedOpener =
    typeof raw.suggested_opener === 'string'
      ? raw.suggested_opener
      : typeof ctxRaw.suggested_opener === 'string'
        ? ctxRaw.suggested_opener
        : '';
  const ctxStartMinute =
    asOptionalNumber(ctxRaw.start_minute) ?? slot.start_minute ?? body.start_minute ?? 0;
  const ctxDurationMinutes =
    asOptionalNumber(ctxRaw.duration_minutes) ?? slot.duration_minutes ?? body.duration_minutes ?? 60;
  const ctxHour = asOptionalNumber(ctxRaw.hour) ?? slot.hour ?? body.hour;
  const ctxTimeLabel =
    typeof ctxRaw.time_label === 'string' && ctxRaw.time_label.trim()
      ? ctxRaw.time_label.trim()
      : slot.time_label || formatScheduleTimeLabel(ctxHour, ctxStartMinute, ctxDurationMinutes);
  return {
    ok: raw.ok === undefined ? true : Boolean(raw.ok),
    slot,
    suggested_opener: suggestedOpener,
    invite_context: {
      character_id: String(ctxRaw.character_id ?? slot.character_id ?? body.character_id),
      character_name: String(ctxRaw.character_name ?? ''),
      local_date: String(ctxRaw.local_date ?? slot.local_date ?? body.date ?? ''),
      hour: ctxHour,
      slot_id: asOptionalNumber(ctxRaw.slot_id) ?? (slot.id || body.slot_id || null),
      start_minute: ctxStartMinute,
      duration_minutes: ctxDurationMinutes,
      time_label: ctxTimeLabel,
      room_id:
        typeof ctxRaw.room_id === 'string'
          ? ctxRaw.room_id
          : (slot.room_id ?? body.room_id ?? null),
      room_name: String(ctxRaw.room_name ?? slot.room_name ?? ''),
      place_name: String(ctxRaw.place_name ?? slot.place_name ?? ''),
      activity: String(ctxRaw.activity ?? slot.activity ?? ''),
      suggested_opener: suggestedOpener,
      recommended_channel: String(ctxRaw.recommended_channel ?? 'phone'),
      recommended_room_key: String(
        ctxRaw.recommended_room_key ?? `phone:dm:${body.character_id}`,
      ),
    },
  };
}

export async function splitScheduleHour(
  characterId: string,
  payload: ScheduleSplitHourPayload,
): Promise<{ slots: ScheduleSlot[] }> {
  const body: Record<string, unknown> = {
    date: payload.date,
    hour: payload.hour,
  };
  if (payload.mode !== undefined) body.mode = payload.mode;
  if (payload.split_at_minute !== undefined) body.split_at_minute = payload.split_at_minute;
  if (payload.second_room_id !== undefined) body.second_room_id = payload.second_room_id;
  if (payload.second_activity !== undefined) body.second_activity = payload.second_activity;

  const raw = await apiRequest<unknown>(
    `/api/schedules/${encodeURIComponent(characterId)}/split-hour`,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
  );
  const rawObj = (raw && typeof raw === 'object' && !Array.isArray(raw)
    ? raw
    : {}) as Record<string, unknown>;
  const slotsRaw = Array.isArray(raw)
    ? raw
    : Array.isArray(rawObj.slots)
      ? rawObj.slots
      : Array.isArray(rawObj.items)
        ? rawObj.items
        : [];
  const slots = slotsRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => normalizeScheduleSlot(item))
    .toSorted((a, b) => a.hour - b.hour || a.start_minute - b.start_minute);
  return { slots };
}

export async function mergeScheduleHour(
  characterId: string,
  payload: ScheduleMergeHourPayload,
): Promise<{ slot: ScheduleSlot }> {
  const body: Record<string, unknown> = {
    date: payload.date,
    hour: payload.hour,
  };
  if (payload.keep_slot_id !== undefined) body.keep_slot_id = payload.keep_slot_id;

  const raw = await apiRequest<Record<string, unknown>>(
    `/api/schedules/${encodeURIComponent(characterId)}/merge-hour`,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
  );
  const slotRaw =
    raw && typeof raw === 'object' && raw.slot && typeof raw.slot === 'object' && !Array.isArray(raw.slot)
      ? (raw.slot as Record<string, unknown>)
      : raw;
  return { slot: normalizeScheduleSlot(slotRaw) };
}

export async function getTownDigest(date?: string): Promise<TownDigestResponse> {
  const qs = new URLSearchParams();
  if (date && date.trim()) qs.set('date', date.trim());
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const raw = await apiRequest<Record<string, unknown>>(`/api/town/digest${suffix}`);

  const upcomingRaw = Array.isArray(raw.upcoming_dates) ? raw.upcoming_dates : [];
  const upcomingDates: UpcomingDateItem[] = upcomingRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => ({
      id: String(item.id ?? ''),
      title: String(item.title ?? item.name ?? ''),
      name: String(item.title ?? item.name ?? ''),
      month: asOptionalNumber(item.month) ?? 1,
      day: asOptionalNumber(item.day) ?? 1,
      is_lunar: Boolean(item.is_lunar),
      calendar: Boolean(item.is_lunar) ? 'lunar' : 'solar',
      note: typeof item.note === 'string' ? item.note : '',
      target_date: String(item.target_date ?? ''),
      days_until: asOptionalNumber(item.days_until) ?? 0,
      is_today: Boolean(item.is_today),
    }));

  const charsRaw = Array.isArray(raw.characters) ? raw.characters : [];
  const characters: TownDigestCharacter[] = charsRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((c) => ({
      id: String(c.id ?? ''),
      name: String(c.name ?? ''),
      avatar_url: typeof c.avatar_url === 'string' ? c.avatar_url : null,
      room_id: typeof c.room_id === 'string' ? c.room_id : null,
      room_name: typeof c.room_name === 'string' ? c.room_name : null,
      place_id: typeof c.place_id === 'string' ? c.place_id : null,
      place_name: typeof c.place_name === 'string' ? c.place_name : null,
      activity_text: typeof c.activity_text === 'string' ? c.activity_text : '',
      sleep_state: typeof c.sleep_state === 'string' ? c.sleep_state : 'awake',
      current_outfit: normalizeCurrentOutfit(c.current_outfit ?? c.current_outfit_json),
      outfit_summary: typeof c.outfit_summary === 'string' ? c.outfit_summary : '',
      mood_whisper:
        typeof c.mood_whisper === 'string' && c.mood_whisper.trim()
          ? c.mood_whisper.trim()
          : null,
      transit: normalizeCharacterTransit(c.transit),
    }));

  return {
    local_date: String(raw.local_date ?? ''),
    weekday_cn: String(raw.weekday_cn ?? ''),
    day_type: String(raw.day_type ?? 'workday'),
    lunar_text: String(raw.lunar_text ?? ''),
    solar_term: typeof raw.solar_term === 'string' && raw.solar_term ? raw.solar_term : null,
    festival: typeof raw.festival === 'string' && raw.festival ? raw.festival : null,
    season: String(raw.season ?? ''),
    brief_tag: String(raw.brief_tag ?? ''),
    important_events: asStringArray(raw.important_events),
    upcoming_dates: upcomingDates,
    weather: typeof raw.weather === 'string' ? raw.weather : '',
    weather_code: asOptionalNumber(raw.weather_code) ?? null,
    weather_is_day: asOptionalNullableBoolean(raw.weather_is_day) ?? null,
    weather_condition: asOptionalNullableString(raw.weather_condition) ?? null,
    weather_temp_c: asOptionalNumber(raw.weather_temp_c) ?? null,
    weather_feels_like_c: asOptionalNumber(raw.weather_feels_like_c) ?? null,
    weather_mode: asWeatherMode(raw.weather_mode),
    diary_count_today: asOptionalNumber(raw.diary_count_today) ?? 0,
    latest_diary_at:
      typeof raw.latest_diary_at === 'string' && raw.latest_diary_at ? raw.latest_diary_at : null,
    backstage_count_today: asOptionalNumber(raw.backstage_count_today) ?? 0,
    backstage_message_count_today: asOptionalNumber(raw.backstage_message_count_today) ?? 0,
    latest_backstage_at:
      typeof raw.latest_backstage_at === 'string' && raw.latest_backstage_at
        ? raw.latest_backstage_at
        : null,
    characters,
  };
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return val && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function asWeatherMode(val: unknown): WeatherMode | null {
  return val === 'real' || val === 'override' || val === 'virtual' ? val : null;
}

function normalizeWeatherLocation(raw: unknown): WeatherLocation | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const latitude = asOptionalNumber(obj.latitude);
  const longitude = asOptionalNumber(obj.longitude);
  const name = typeof obj.name === 'string' ? obj.name.trim() : '';
  if (!name || latitude === undefined || longitude === undefined) return null;
  const admin1 = typeof obj.admin1 === 'string' ? obj.admin1.trim() : '';
  const country = typeof obj.country === 'string' ? obj.country.trim() : '';
  const timezone = typeof obj.timezone === 'string' ? obj.timezone.trim() : '';
  const displayName =
    typeof obj.display_name === 'string' && obj.display_name.trim()
      ? obj.display_name.trim()
      : [name, admin1, country].filter(Boolean).join(' · ');
  return { name, admin1, country, latitude, longitude, timezone, display_name: displayName };
}

function normalizeWeatherOverride(raw: unknown): WeatherOverride | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const condition = typeof obj.condition === 'string' ? obj.condition.trim() : '';
  const temperatureC = asOptionalNumber(obj.temperature_c);
  // The backend represents "no override" as an empty object.
  if (!condition || temperatureC === undefined) return null;
  const weatherCode = asOptionalNumber(obj.weather_code) ?? 0;
  const feelsLikeC = asOptionalNumber(obj.feels_like_c) ?? temperatureC;
  return {
    condition,
    weather_code: weatherCode,
    temperature_c: temperatureC,
    feels_like_c: feelsLikeC,
    label: typeof obj.label === 'string' ? obj.label.trim() : condition,
    expires_at: typeof obj.expires_at === 'string' ? obj.expires_at : '',
    preset: typeof obj.preset === 'string' ? obj.preset : '',
  };
}

function normalizeLocalWeatherConfig(raw: unknown): LocalWeatherConfig {
  const obj = asRecord(raw) ?? {};
  return {
    enabled: Boolean(obj.enabled),
    provider: typeof obj.provider === 'string' && obj.provider.trim() ? obj.provider.trim() : 'open_meteo',
    location: normalizeWeatherLocation(obj.location),
    override: normalizeWeatherOverride(obj.override),
  };
}

function normalizeWeatherTodayCurve(raw: unknown): WeatherTodayCurve | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const minC = asOptionalNumber(obj.min_c);
  const maxC = asOptionalNumber(obj.max_c);
  if (minC === undefined || maxC === undefined) return null;
  const pick = (key: keyof WeatherTodayCurve, fallback: number): number =>
    asOptionalNumber(obj[key]) ?? fallback;
  return {
    min_c: minC,
    max_c: maxC,
    range_c: pick('range_c', Math.max(0, maxC - minC)),
    morning_feels_c: pick('morning_feels_c', minC),
    noon_feels_c: pick('noon_feels_c', maxC),
    evening_feels_c: pick('evening_feels_c', minC),
    night_feels_c: pick('night_feels_c', minC),
    peak_rain_probability_pct: pick('peak_rain_probability_pct', 0),
    next_2h_rain_probability_pct: pick('next_2h_rain_probability_pct', 0),
  };
}

// The provider can omit daylight information; unknown is distinct from night.
export type WeatherEffectiveView = Omit<BaseWeatherEffectiveView, 'is_day'> & {
  is_day: boolean | null;
};

export type LocalWeatherResponse = Omit<BaseLocalWeatherResponse, 'effective' | 'snapshot'> & {
  effective: WeatherEffectiveView | null;
  snapshot: WeatherEffectiveView | null;
};

function normalizeWeatherEffectiveView(raw: unknown): WeatherEffectiveView | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const text = typeof obj.text === 'string' ? obj.text.trim() : '';
  const condition = typeof obj.condition === 'string' ? obj.condition.trim() : '';
  const temperatureC = asOptionalNumber(obj.temperature_c);
  if (!text && !condition && temperatureC === undefined) return null;
  return {
    mode: asWeatherMode(obj.mode) ?? 'real',
    text,
    weather_code: asOptionalNumber(obj.weather_code) ?? null,
    is_day: typeof obj.is_day === 'boolean' ? obj.is_day : null,
    condition,
    temperature_c: temperatureC ?? null,
    feels_like_c: asOptionalNumber(obj.feels_like_c) ?? temperatureC ?? null,
    today: normalizeWeatherTodayCurve(obj.today),
    is_fresh: Boolean(obj.is_fresh),
    override: normalizeWeatherOverride(obj.override),
    fetched_at: asOptionalNullableString(obj.fetched_at) ?? null,
    observed_at: asOptionalNullableString(obj.observed_at) ?? null,
    location: normalizeWeatherLocation(obj.location),
    last_error: asOptionalNullableString(obj.last_error) ?? null,
  };
}

function normalizeLocalWeatherResponse(raw: unknown): LocalWeatherResponse {
  const obj = asRecord(raw) ?? {};
  const view = normalizeWeatherEffectiveView(obj.view) ?? normalizeWeatherEffectiveView(obj.effective);
  return {
    config: normalizeLocalWeatherConfig(obj.config),
    effective: view,
    snapshot: normalizeWeatherEffectiveView(obj.snapshot) ?? view,
  };
}

/** Search cities for the town-wide local weather provider (Open-Meteo geocoding, key-free). */
export async function searchWeatherCities(
  q: string,
): Promise<{ results: WeatherLocation[]; query: string }> {
  const query = q.trim();
  if (!query) return { results: [], query: '' };
  const raw = await apiRequest<unknown>(
    `/api/weather/cities?q=${encodeURIComponent(query)}`,
  );
  const obj = asRecord(raw);
  const listRaw = Array.isArray(raw)
    ? raw
    : Array.isArray(obj?.cities)
      ? (obj?.cities as unknown[])
      : Array.isArray(obj?.results)
        ? (obj?.results as unknown[])
        : [];
  const results = listRaw
    .map((item) => normalizeWeatherLocation(item))
    .filter((item): item is WeatherLocation => item !== null);
  return { results, query };
}

export async function getLocalWeather(): Promise<LocalWeatherResponse> {
  const raw = await apiRequest<unknown>('/api/weather');
  return normalizeLocalWeatherResponse(raw);
}

export async function updateLocalWeatherConfig(
  body: LocalWeatherConfigUpdatePayload,
): Promise<LocalWeatherResponse> {
  const raw = await apiRequest<unknown>('/api/weather/config', {
    method: 'PUT',
    body: JSON.stringify(body),
  });
  return normalizeLocalWeatherResponse(raw);
}

export async function refreshLocalWeather(): Promise<LocalWeatherResponse> {
  const raw = await apiRequest<unknown>('/api/weather/refresh', { method: 'POST' });
  return normalizeLocalWeatherResponse(raw);
}

/** Map the UI duration choice onto the backend's `ttl_minutes` field. */
function overrideTtlMinutes(duration: LocalWeatherOverridePayload['duration']): number {
  if (duration === '1h') return 60;
  if (duration === '3h') return 180;
  if (duration === 'end_of_day') {
    const now = new Date();
    const endOfDay = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1, 0, 0, 0, 0);
    return Math.min(1440, Math.max(1, Math.round((endOfDay.getTime() - now.getTime()) / 60000)));
  }
  return 180;
}

export async function setLocalWeatherOverride(
  body: LocalWeatherOverridePayload,
): Promise<LocalWeatherResponse> {
  const raw = await apiRequest<unknown>('/api/weather/override', {
    method: 'PUT',
    body: JSON.stringify({
      condition: body.condition,
      weather_code: body.weather_code,
      temperature_c: body.temperature_c,
      label: body.label,
      preset: body.preset,
      ttl_minutes: overrideTtlMinutes(body.duration),
    }),
  });
  return normalizeLocalWeatherResponse(raw);
}

export async function clearLocalWeatherOverride(): Promise<LocalWeatherResponse> {
  const raw = await apiRequest<unknown>('/api/weather/override', { method: 'DELETE' });
  return normalizeLocalWeatherResponse(raw);
}

function normalizeChatSearchResultItem(raw: Record<string, unknown>): ChatSearchResultItem {
  return {
    id: asOptionalNumber(raw.id) ?? 0,
    seq: asOptionalNumber(raw.seq) ?? 0,
    room_key: String(raw.room_key ?? ''),
    room_id: typeof raw.room_id === 'string' ? raw.room_id : null,
    room_name: typeof raw.room_name === 'string' ? raw.room_name : null,
    place_name: typeof raw.place_name === 'string' ? raw.place_name : null,
    channel: String(raw.channel ?? 'in_person'),
    sender_type: String(raw.sender_type ?? 'user'),
    sender_id: String(raw.sender_id ?? ''),
    sender_name: String(raw.sender_name ?? ''),
    content: typeof raw.content === 'string' ? raw.content : '',
    created_at: String(raw.created_at ?? ''),
    bookmarked: Boolean(raw.bookmarked),
  };
}

export async function wakeInPersonRoom(
  payload: WakeInPersonRoomPayload,
): Promise<WakeInPersonRoomResponse> {
  const body: Record<string, unknown> = {
    room_id: payload.room_id,
  };
  if (payload.room_key) body.room_key = payload.room_key;
  if (Array.isArray(payload.character_ids) && payload.character_ids.length > 0) {
    body.character_ids = payload.character_ids;
  }
  if (payload.message_id !== undefined) {
    body.message_id = payload.message_id;
  }
  const raw = await apiRequest<Record<string, unknown>>('/api/chat/wake-in-person', {
    method: 'POST',
    body: JSON.stringify(body),
  });
  const obj = raw && typeof raw === 'object' ? raw : {};
  return {
    ok: obj.ok === undefined ? true : Boolean(obj.ok),
    woken_character_ids: asStringArray(obj.woken_character_ids),
    replied: Boolean(obj.replied),
    run_id: typeof obj.run_id === 'string' && obj.run_id.trim() ? obj.run_id.trim() : null,
    message_id: asOptionalNumber(obj.message_id) ?? null,
  };
}

export async function searchChatMessages(params: {
  q: string;
  room_key?: string;
  character_id?: string;
  limit?: number;
  world_scope?: WorldScope;
}): Promise<{ items: ChatSearchResultItem[]; total: number; query?: string }> {
  const qs = new URLSearchParams();
  qs.set('q', params.q);
  if (params.room_key) qs.set('room_key', params.room_key);
  if (params.character_id) qs.set('character_id', params.character_id);
  if (params.limit !== undefined) qs.set('limit', String(params.limit));
  if (params.world_scope) qs.set('world_scope', params.world_scope);
  const raw = await apiRequest<Record<string, unknown>>(`/api/chat/search?${qs.toString()}`);
  const listRaw = Array.isArray(raw.messages)
    ? raw.messages
    : Array.isArray(raw.items)
      ? raw.items
      : [];
  const items = listRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => normalizeChatSearchResultItem(item));
  return {
    items,
    total: asOptionalNumber(raw.total) ?? items.length,
    query: typeof raw.query === 'string' ? raw.query : params.q,
  };
}

function normalizePhoneChannelSummary(raw: Record<string, unknown>): PhoneChannelSummary {
  const seq = asOptionalNumber(raw.seq ?? raw.last_seq) ?? 0;
  const unreadCount = Math.max(0, Math.floor(asOptionalNumber(raw.unread_count) ?? 0));
  const lastReadSeq = Math.max(0, Math.floor(asOptionalNumber(raw.last_read_seq) ?? 0));
  return {
    room_key: String(raw.room_key ?? ''),
    kind: String(raw.kind ?? (String(raw.room_key ?? '') === 'phone:group' ? 'group' : 'dm')),
    character_id: typeof raw.character_id === 'string' ? raw.character_id : null,
    title: String(raw.title ?? ''),
    avatar_url: typeof raw.avatar_url === 'string' ? raw.avatar_url : null,
    last_message_id: asOptionalNumber(raw.last_message_id) ?? null,
    seq,
    last_seq: asOptionalNumber(raw.last_seq) ?? seq,
    sender_type: typeof raw.sender_type === 'string' ? raw.sender_type : null,
    sender_id: typeof raw.sender_id === 'string' ? raw.sender_id : null,
    sender_name: typeof raw.sender_name === 'string' ? raw.sender_name : '',
    excerpt: typeof raw.excerpt === 'string' ? raw.excerpt : '',
    content: typeof raw.content === 'string' ? raw.content : '',
    created_at: typeof raw.created_at === 'string' && raw.created_at ? raw.created_at : null,
    has_message: Boolean(raw.has_message),
    unread_count: unreadCount,
    last_read_seq: lastReadSeq,
  };
}

export async function getPhoneSummaries(): Promise<PhoneSummariesResponse> {
  const raw = await apiRequest<Record<string, unknown>>('/api/chat/phone-summaries');
  const listRaw = Array.isArray(raw.summaries) ? raw.summaries : [];
  const summaries = listRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => normalizePhoneChannelSummary(item));
  const by_room_key: Record<string, PhoneChannelSummary> = {};
  let computedTotal = 0;
  for (const item of summaries) {
    if (item.room_key) by_room_key[item.room_key] = item;
    computedTotal += item.unread_count;
  }
  const rawTotal = asOptionalNumber(raw.total_unread);
  const total_unread =
    rawTotal !== undefined ? Math.max(0, Math.floor(rawTotal)) : computedTotal;
  return { summaries, by_room_key, total_unread };
}

export async function markPhoneRead(
  roomKey: string,
  upToSeq?: number,
): Promise<PhoneReadResponse> {
  const body: { room_key: string; up_to_seq?: number } = { room_key: roomKey };
  if (typeof upToSeq === 'number' && Number.isFinite(upToSeq) && upToSeq >= 0) {
    body.up_to_seq = Math.floor(upToSeq);
  }
  const raw = await apiRequest<Record<string, unknown>>('/api/chat/phone-read', {
    method: 'POST',
    body: JSON.stringify(body),
  });
  return {
    ok: Boolean(raw?.ok ?? true),
    room_key: typeof raw?.room_key === 'string' && raw.room_key ? raw.room_key : roomKey,
    last_read_seq: Math.max(0, Math.floor(asOptionalNumber(raw?.last_read_seq) ?? 0)),
    unread_count: Math.max(0, Math.floor(asOptionalNumber(raw?.unread_count) ?? 0)),
    total_unread: Math.max(0, Math.floor(asOptionalNumber(raw?.total_unread) ?? 0)),
  };
}

function normalizeMessageBookmarkItem(raw: Record<string, unknown>): MessageBookmarkItem {
  return {
    id: asOptionalNumber(raw.id) ?? 0,
    message_id: asOptionalNumber(raw.message_id) ?? 0,
    seq: asOptionalNumber(raw.seq) ?? 0,
    room_key: String(raw.room_key ?? ''),
    room_name: typeof raw.room_name === 'string' ? raw.room_name : null,
    place_name: typeof raw.place_name === 'string' ? raw.place_name : null,
    channel: String(raw.channel ?? 'in_person'),
    sender_type: String(raw.sender_type ?? 'character'),
    sender_id: String(raw.sender_id ?? ''),
    sender_name: String(raw.sender_name ?? ''),
    character_name: typeof raw.character_name === 'string' ? raw.character_name : null,
    content: typeof raw.content === 'string' ? raw.content : '',
    // Preserve raw note text verbatim.
    note: typeof raw.note === 'string' ? raw.note : '',
    message_created_at: String(raw.message_created_at ?? ''),
    created_at: String(raw.created_at ?? ''),
    bookmarked: raw.bookmarked === undefined ? true : Boolean(raw.bookmarked),
  };
}

export async function bookmarkMessage(
  messageId: number,
  note?: string,
): Promise<MessageBookmarkItem> {
  const body = note !== undefined ? { note } : {};
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/chat/messages/${messageId}/bookmark`,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
  );
  return normalizeMessageBookmarkItem(raw);
}

export async function unbookmarkMessage(
  messageId: number,
): Promise<{ ok: boolean; deleted?: boolean; message_id?: number; bookmarked?: boolean }> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/chat/messages/${messageId}/bookmark`,
    { method: 'DELETE' },
  );
  return {
    ok: raw?.ok === undefined ? true : Boolean(raw.ok),
    deleted: raw?.deleted === undefined ? undefined : Boolean(raw.deleted),
    message_id: asOptionalNumber(raw?.message_id) ?? messageId,
    bookmarked: false,
  };
}

export async function getBookmarks(params?: {
  character_id?: string;
  q?: string;
  limit?: number;
  offset?: number;
  world_scope?: WorldScope;
}): Promise<{ items: MessageBookmarkItem[]; total: number; has_more?: boolean }> {
  const qs = new URLSearchParams();
  if (params?.character_id) qs.set('character_id', params.character_id);
  if (params?.q) qs.set('q', params.q);
  if (params?.limit !== undefined) qs.set('limit', String(params.limit));
  if (params?.offset !== undefined) qs.set('offset', String(params.offset));
  if (params?.world_scope) qs.set('world_scope', params.world_scope);
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const raw = await apiRequest<Record<string, unknown>>(`/api/chat/bookmarks${suffix}`);
  const listRaw = Array.isArray(raw.bookmarks)
    ? raw.bookmarks
    : Array.isArray(raw.items)
      ? raw.items
      : [];
  const items = listRaw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item) => normalizeMessageBookmarkItem(item));
  return {
    items,
    total: asOptionalNumber(raw.total) ?? items.length,
    has_more: raw.has_more === undefined ? undefined : Boolean(raw.has_more),
  };
}

export async function getMemoir(params?: {
  month?: string;
  days?: number;
  limit_days?: number;
  world_scope?: WorldScope;
}): Promise<MemoirResponse> {
  const qs = new URLSearchParams();
  if (params?.month) qs.set('month', params.month);
  if (params?.days !== undefined) qs.set('days', String(params.days));
  if (params?.limit_days !== undefined) qs.set('limit_days', String(params.limit_days));
  if (params?.world_scope) qs.set('world_scope', params.world_scope);
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const raw = await apiRequest<Record<string, unknown>>(`/api/chat/memoir${suffix}`);
  const summaryRaw = (raw.summary && typeof raw.summary === 'object'
    ? raw.summary
    : {}) as Record<string, unknown>;
  const daysRaw = Array.isArray(raw.days) ? raw.days : [];

  const days: MemoirDayGroup[] = daysRaw
    .filter((d): d is Record<string, unknown> => Boolean(d && typeof d === 'object'))
    .map((d) => ({
      local_date: String(d.local_date ?? ''),
      weekday_cn: String(d.weekday_cn ?? ''),
      lunar_text: String(d.lunar_text ?? ''),
      solar_term: typeof d.solar_term === 'string' && d.solar_term ? d.solar_term : null,
      festival: typeof d.festival === 'string' && d.festival ? d.festival : null,
      weather: typeof d.weather === 'string' ? d.weather : '',
      diaries: (Array.isArray(d.diaries) ? d.diaries : []) as MemoirDiaryItem[],
      bookmarks: (Array.isArray(d.bookmarks) ? d.bookmarks : []) as MemoirBookmarkItem[],
      outfits: (Array.isArray(d.outfits) ? d.outfits : []) as MemoirOutfitItem[],
      images: (Array.isArray(d.images) ? d.images : []).map((img) => {
        if (img && typeof img === 'object' && !Array.isArray(img)) {
          const rec = img as Record<string, unknown>;
          return {
            ...(img as MemoirImageItem),
            ...extractCharReferenceFields(rec),
          };
        }
        return img as MemoirImageItem;
      }),
      backstage: (Array.isArray(d.backstage) ? d.backstage : []) as MemoirBackstageItem[],
      tv_watchlist: (Array.isArray(d.tv_watchlist) ? d.tv_watchlist : []) as MemoirTvWatchItem[],
    }));

  const worldScope: WorldScope = raw.world_scope === 'all' ? 'all' : 'active';
  return {
    month: String(raw.month ?? params?.month ?? ''),
    days_window: asOptionalNumber(raw.days_window) ?? null,
    start_date: typeof raw.start_date === 'string' ? raw.start_date : undefined,
    end_date: typeof raw.end_date === 'string' ? raw.end_date : undefined,
    range_label: typeof raw.range_label === 'string' ? raw.range_label : undefined,
    world_scope: worldScope,
    world_id: typeof raw.world_id === 'string' ? raw.world_id : undefined,
    world_name: typeof raw.world_name === 'string' ? raw.world_name : undefined,
    scope_note: typeof raw.scope_note === 'string' ? raw.scope_note : undefined,
    timezone: String(raw.timezone ?? 'Asia/Shanghai'),
    total_days: asOptionalNumber(raw.total_days) ?? days.length,
    summary: {
      diaries: asOptionalNumber(summaryRaw.diaries) ?? 0,
      bookmarks: asOptionalNumber(summaryRaw.bookmarks) ?? 0,
      outfits: asOptionalNumber(summaryRaw.outfits) ?? 0,
      images: asOptionalNumber(summaryRaw.images) ?? 0,
      backstage: asOptionalNumber(summaryRaw.backstage) ?? 0,
    },
    tv_watchlist: (Array.isArray(raw.tv_watchlist) ? raw.tv_watchlist : []) as MemoirTvWatchItem[],
    days,
  };
}

export interface MemoirExportOptions {
  month?: string;
  days?: number;
  format?: 'md' | 'html';
  embed_images?: boolean;
  world_scope?: WorldScope;
}

export function buildMemoirExportUrl(
  monthOrOptions: string | MemoirExportOptions,
  formatArg: 'md' | 'html' = 'md',
): string {
  const opts: MemoirExportOptions =
    typeof monthOrOptions === 'string'
      ? { month: monthOrOptions, format: formatArg }
      : monthOrOptions;
  const qs = new URLSearchParams();
  if (opts.days !== undefined && Number.isFinite(opts.days) && opts.days > 0) {
    qs.set('days', String(Math.floor(opts.days)));
  } else if (opts.month && opts.month.trim()) {
    qs.set('month', opts.month.trim());
  }
  qs.set('format', opts.format ?? 'md');
  if (opts.embed_images !== undefined) {
    qs.set('embed_images', opts.embed_images ? 'true' : 'false');
  }
  if (opts.world_scope) {
    qs.set('world_scope', opts.world_scope);
  }
  return buildApiUrl(`/api/chat/memoir/export?${qs.toString()}`);
}

export function parseContentDispositionFilename(headerValue: string | null): string | null {
  if (!headerValue) return null;
  const utf8Match = /filename\*\s*=\s*UTF-8''([^;\r\n]+)/i.exec(headerValue);
  if (utf8Match?.[1]) {
    try {
      const decoded = decodeURIComponent(utf8Match[1].trim().replace(/^"|"$/g, ''));
      if (decoded) return decoded;
    } catch {
      // fall through
    }
  }
  const plainMatch = /filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\r\n]+)/i.exec(headerValue);
  const candidate = (plainMatch?.[1] ?? plainMatch?.[2] ?? '').trim();
  return candidate || null;
}

export async function downloadMemoirExport(
  opts: MemoirExportOptions,
): Promise<{ blob: Blob; filename: string }> {
  const qs = new URLSearchParams();
  if (opts.days !== undefined && Number.isFinite(opts.days) && opts.days > 0) {
    qs.set('days', String(Math.floor(opts.days)));
  } else if (opts.month && opts.month.trim()) {
    qs.set('month', opts.month.trim());
  }
  const format = opts.format ?? 'md';
  qs.set('format', format);
  if (opts.embed_images !== undefined) {
    qs.set('embed_images', opts.embed_images ? 'true' : 'false');
  }
  if (opts.world_scope) {
    qs.set('world_scope', opts.world_scope);
  }
  beginFetch();
  try {
    const res = await fetch(buildRequestUrl(`/api/chat/memoir/export?${qs.toString()}`), {
      method: 'GET',
      credentials: 'include',
      headers: buildHeaders(undefined, false),
    });
    if (res.status === 401 && unauthorizedHandler) {
      unauthorizedHandler();
    }
    if (!res.ok) {
      throw await parseErrorResponse(res);
    }
    const blob = await res.blob();
    const fallbackRange =
      opts.days !== undefined ? `last${Math.floor(opts.days)}d` : opts.month || 'memoir';
    const filename =
      parseContentDispositionFilename(res.headers.get('content-disposition')) ??
      `tide-town-memoir-${fallbackRange}.${format}`;
    return { blob, filename };
  } finally {
    endFetch();
  }
}

export async function getCharacterBondBook(charId: string): Promise<CharacterBondBookResponse> {
  return apiRequest<CharacterBondBookResponse>(
    `/api/characters/${encodeURIComponent(charId)}/bond-book`,
  );
}

export async function importCharacterCard(
  file: File,
  opts?: { generateStarter?: boolean; enabled?: boolean; roomId?: string },
): Promise<CharacterImportCardResponse> {
  const form = new FormData();
  form.append('file', file);
  if (opts?.generateStarter !== undefined) {
    form.append('generate_starter', opts.generateStarter ? 'true' : 'false');
  }
  if (opts?.enabled !== undefined) {
    form.append('enabled', opts.enabled ? 'true' : 'false');
  }
  if (opts?.roomId) {
    form.append('room_id', opts.roomId);
  }
  const raw = await apiRequest<Record<string, unknown>>('/api/characters/import-card', {
    method: 'POST',
    body: form,
    isFormData: true,
    timeoutMs: UPLOAD_REQUEST_TIMEOUT_MS,
  });
  const wardrobeItems = Array.isArray(raw.wardrobe_items)
    ? (raw.wardrobe_items as WardrobeItem[])
    : [];
  return {
    character: normalizeCharacter((raw.character ?? raw) as Record<string, unknown>),
    source_format: String(raw.source_format ?? 'tide_town_json'),
    wardrobe_items: wardrobeItems,
    imported_wardrobe_count:
      asOptionalNumber(raw.imported_wardrobe_count) ?? wardrobeItems.length,
    imported_core_cards_count: asOptionalNumber(raw.imported_core_cards_count) ?? 0,
    tags: asStringArray(raw.tags),
    starter_generated: Boolean(raw.starter_generated),
    starter_error: typeof raw.starter_error === 'string' ? raw.starter_error : null,
  };
}

export function buildCharacterExportPackUrl(
  charId: string,
  includeCoreCard = false,
): string {
  const qs = new URLSearchParams();
  if (includeCoreCard) qs.set('include_core_card', 'true');
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return buildApiUrl(`/api/characters/${encodeURIComponent(charId)}/export-pack${suffix}`);
}

export async function downloadCharacterExportPack(
  charId: string,
  includeCoreCard = false,
): Promise<{ blob: Blob; filename: string }> {
  const qs = new URLSearchParams();
  if (includeCoreCard) qs.set('include_core_card', 'true');
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  beginFetch();
  try {
    const res = await fetch(
      buildRequestUrl(`/api/characters/${encodeURIComponent(charId)}/export-pack${suffix}`),
      {
        method: 'GET',
        credentials: 'include',
        headers: buildHeaders(undefined, false),
      },
    );
    if (res.status === 401 && unauthorizedHandler) {
      unauthorizedHandler();
    }
    if (!res.ok) {
      throw await parseErrorResponse(res);
    }
    const blob = await res.blob();
    const filename =
      parseContentDispositionFilename(res.headers.get('content-disposition')) ??
      `${charId}-character-pack.zip`;
    return { blob, filename };
  } finally {
    endFetch();
  }
}

export async function exportCharacterBundle(charId: string): Promise<CharacterExportBundle> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/characters/${encodeURIComponent(charId)}/export`,
  );
  const charRaw = (raw.character && typeof raw.character === 'object'
    ? raw.character
    : {}) as Record<string, unknown>;
  const wardrobeRaw = Array.isArray(raw.wardrobe) ? raw.wardrobe : [];
  return {
    format: typeof raw.format === 'string' ? raw.format : 'tide-town-character-card',
    schema_version: asOptionalNumber(raw.schema_version) ?? 1,
    exported_at: typeof raw.exported_at === 'string' ? raw.exported_at : undefined,
    character: {
      name: String(charRaw.name ?? ''),
      aliases: asStringArray(charRaw.aliases),
      short_bio: typeof charRaw.short_bio === 'string' ? charRaw.short_bio : '',
      appearance_tags:
        typeof charRaw.appearance_tags === 'string' ? charRaw.appearance_tags : '',
      // Preserve persona_text verbatim!
      persona_text: typeof charRaw.persona_text === 'string' ? charRaw.persona_text : '',
      default_routine: normalizeCharacterDefaultRoutine(charRaw.default_routine),
      tts_provider:
        typeof charRaw.tts_provider === 'string' ? charRaw.tts_provider : 'fish_audio',
      tts_voice_id: typeof charRaw.tts_voice_id === 'string' ? charRaw.tts_voice_id : null,
      tts_config: normalizeCharacterTtsConfig(charRaw.tts_config) ?? {},
    },
    wardrobe: wardrobeRaw
      .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
      .map((item) => ({
        name: String(item.name ?? ''),
        category: String(item.category ?? 'outdoor'),
        description: typeof item.description === 'string' ? item.description : '',
        visual_tags: typeof item.visual_tags === 'string' ? item.visual_tags : '',
        seasons: asStringArray(item.seasons),
        weather_tags: asStringArray(item.weather_tags),
        is_favorite: Boolean(item.is_favorite),
      })),
  };
}

export async function importCharacterBundle(
  bundle: CharacterExportBundle,
): Promise<{ character: Character; wardrobe_count: number; wardrobe_items?: WardrobeItem[] }> {
  const raw = await apiRequest<Record<string, unknown>>('/api/characters/import', {
    method: 'POST',
    body: JSON.stringify(bundle),
  });
  const wardrobeItems = Array.isArray(raw.wardrobe_items)
    ? (raw.wardrobe_items as WardrobeItem[])
    : undefined;
  return {
    character: normalizeCharacter((raw.character ?? raw) as Record<string, unknown>),
    wardrobe_count:
      asOptionalNumber(raw.wardrobe_count ?? raw.imported_wardrobe_count) ??
      wardrobeItems?.length ??
      0,
    wardrobe_items: wardrobeItems,
  };
}

export async function createCharacter(payload: CharacterUpsertPayload): Promise<Character> {
  const raw = await apiRequest<Record<string, unknown>>('/api/characters', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return normalizeCharacter((raw.character ?? raw) as Record<string, unknown>);
}

export async function updateCharacter(
  id: string,
  payload: Partial<CharacterUpsertPayload>,
): Promise<Character> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/characters/${encodeURIComponent(id)}`,
    {
      method: 'PUT',
      body: JSON.stringify(payload),
    },
  );
  return normalizeCharacter((raw.character ?? raw) as Record<string, unknown>);
}

export async function setCharacterEnabled(
  charId: string,
  enabled: boolean,
): Promise<Character> {
  const raw = await apiRequest<Record<string, unknown>>(
    `/api/characters/${encodeURIComponent(charId)}/enabled`,
    {
      method: 'PATCH',
      body: JSON.stringify({ enabled }),
    },
  );
  return normalizeCharacter((raw.character ?? raw) as Record<string, unknown>);
}

// --- API Functions ---

export const api = {
  // Auth & System
  health: () => apiRequest<Record<string, unknown>>('/api/health', { skipAuthCallback: true }),

  authMe: async (): Promise<AuthMeResponse> => {
    const res = await apiRequest<AuthMeResponse>('/api/auth/me', {
      skipAuthCallback: true,
    });
    if (!res || typeof res !== 'object' || Array.isArray(res) || res.authenticated !== true) {
      throw new ApiError(0, 'INVALID_SERVER_RESPONSE', INVALID_SERVER_RESPONSE_MESSAGE);
    }
    return res;
  },

  login,

  logout: async (): Promise<void> => {
    try {
      await apiRequest('/api/auth/logout', { method: 'POST', skipAuthCallback: true });
    } finally {
      setStoredToken(null);
    }
  },

  changePassword: (payload: ChangePasswordPayload) =>
    apiRequest<ChangePasswordResponse>('/api/auth/change-password', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listAuthSessions: async (): Promise<AuthSessionsResponse> => {
    const raw = await apiRequest<Record<string, unknown>>('/api/auth/sessions');
    const listRaw = Array.isArray(raw.sessions) ? raw.sessions : [];
    const sessions: AuthSessionItem[] = listRaw
      .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
      .map((s) => ({
        id: String(s.id ?? ''),
        device_name: String(s.device_name ?? 'unknown'),
        device_type: String(s.device_type ?? 'web'),
        created_at: String(s.created_at ?? ''),
        last_seen_at: String(s.last_seen_at ?? ''),
        expires_at: String(s.expires_at ?? ''),
        is_current: Boolean(s.is_current),
      }));
    return {
      sessions,
      total: asOptionalNumber(raw.total) ?? sessions.length,
    };
  },

  revokeAuthSession: (sessionId: string) =>
    apiRequest<{ ok: boolean; revoked: boolean; session_id: string }>(
      `/api/auth/sessions/${encodeURIComponent(sessionId)}`,
      { method: 'DELETE' },
    ),

  getSystemReadiness: () => apiRequest<SystemReadinessResponse>('/api/system/readiness'),

  getStorageStatus: () => apiRequest<StorageStatusResponse>('/api/system/storage-status'),

  getLlmStats: (hours = 24) =>
    apiRequest<LlmStatsResponse>(`/api/system/llm-stats?hours=${encodeURIComponent(String(hours))}`),

  getFridgeNotes: () => apiRequest<FridgeNotesResponse>('/api/system/fridge-notes'),

  createFridgeNote: (payload: { text: string; ttl_hours?: 24 | 48 }) =>
    apiRequest<FridgeNoteCreateResponse>('/api/system/fridge-notes', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  deleteFridgeNote: (noteId: string) =>
    apiRequest<FridgeNoteDeleteResponse>(
      `/api/system/fridge-notes/${encodeURIComponent(noteId)}`,
      { method: 'DELETE' },
    ),

  getSystemConfig: async (): Promise<SystemConfig> => {
    const raw = await apiRequest<Record<string, unknown>>('/api/system/config');
    return normalizeSystemConfig(raw);
  },

  updateSystemConfig: async (patch: SystemConfigPatch): Promise<SystemConfig> => {
    const body: Record<string, unknown> = { ...patch };
    if (patch.user_persona && typeof patch.user_persona === 'object') {
      // Only send editable fields; never send ref_image_* (preserved by backend).
      const sanitizedPersona: Record<string, unknown> = {
        name: patch.user_persona.name,
        description: patch.user_persona.description,
      };
      if (patch.user_persona.appearance_tags !== undefined) {
        sanitizedPersona.appearance_tags = patch.user_persona.appearance_tags;
      }
      body.user_persona = sanitizedPersona;
    }
    const raw = await apiRequest<Record<string, unknown>>('/api/system/config', {
      method: 'PUT',
      body: JSON.stringify(body),
    });
    const cfg = (raw?.config ?? raw) as Record<string, unknown>;
    if (cfg && typeof cfg === 'object' && ('system_timezone' in cfg || 'user_persona' in cfg)) {
      return normalizeSystemConfig(cfg);
    }
    return api.getSystemConfig();
  },

  uploadUserReferenceImage,
  extractUserAppearanceTags,
  deleteUserReferenceImage,

  getTownDigest,

  // Local weather (town-wide, Open-Meteo, no API key required)
  getLocalWeather,
  updateLocalWeatherConfig,
  searchWeatherCities,
  refreshLocalWeather,
  setLocalWeatherOverride,
  clearLocalWeatherOverride,

  getPlaces: async (opts?: {
    include_disabled?: boolean;
    world_id?: string;
  }): Promise<PlacesResponse> => {
    const qs = new URLSearchParams();
    if (opts?.include_disabled) qs.set('include_disabled', 'true');
    if (opts?.world_id) qs.set('world_id', opts.world_id);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    const raw = await apiRequest<unknown>(`/api/places${suffix}`);
    if (Array.isArray(raw)) {
      return {
        user_room_id: null,
        places: raw
          .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
          .map((item) => normalizeTownPlace(item)),
      };
    }
    const obj = raw as Record<string, unknown>;
    const listRaw = Array.isArray(obj.places)
      ? obj.places
      : Array.isArray(obj.items)
        ? obj.items
        : [];
    return {
      world_id: typeof obj.world_id === 'string' && obj.world_id ? obj.world_id : undefined,
      user_room_id: typeof obj.user_room_id === 'string' ? obj.user_room_id : null,
      places: listRaw
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => normalizeTownPlace(item)),
    };
  },

  createPlace,
  updatePlaceFloors,
  deletePlace,
  createRoom,
  updateRoom,
  deleteRoom,

  moveUser: (roomId: string) =>
    apiRequest<{ user_room_id: string }>('/api/map/move-user', {
      method: 'POST',
      body: JSON.stringify({ room_id: roomId }),
    }),

  // Providers & Model Routes
  getProviders: async (): Promise<Provider[]> => {
    const raw = await apiRequest<unknown>('/api/providers');
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.providers)
        ? ((raw as Record<string, unknown>).providers as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.items)
          ? ((raw as Record<string, unknown>).items as unknown[])
          : [];
    return list.map((item) => normalizeProvider(item as Record<string, unknown>));
  },

  createProvider: async (payload: ProviderUpsertPayload): Promise<Provider> => {
    const raw = await apiRequest<Record<string, unknown>>('/api/providers', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    return normalizeProvider((raw.provider ?? raw) as Record<string, unknown>);
  },

  updateProvider: async (id: string, payload: Partial<ProviderUpsertPayload>): Promise<Provider> => {
    const raw = await apiRequest<Record<string, unknown>>(`/api/providers/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
    return normalizeProvider((raw.provider ?? raw) as Record<string, unknown>);
  },

  deleteProvider: (id: string) =>
    apiRequest<void>(`/api/providers/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  probeProvider: (id: string) =>
    apiRequest<ProviderProbeResponse>(`/api/providers/${encodeURIComponent(id)}/probe`, {
      method: 'POST',
      timeoutMs: 45_000,
    }),

  createProviderKey: async (
    providerId: string,
    payload: ProviderKeyGroupCreatePayload,
  ): Promise<ProviderKeyGroupMutationResponse> => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/providers/${encodeURIComponent(providerId)}/keys`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    );
    const keyGroup = normalizeProviderKeyGroup(
      ((raw.key_group ?? raw) as Record<string, unknown>) || {},
      providerId,
    );
    const provider =
      raw.provider && typeof raw.provider === 'object'
        ? normalizeProvider(raw.provider as Record<string, unknown>)
        : await api.getProviders().then((list) => {
            const found = list.find((p) => p.id === providerId);
            if (!found) {
              throw new ApiError(404, 'ERR_PROVIDER_NOT_FOUND', '未找到对应供应商');
            }
            return found;
          });
    return { key_group: keyGroup, provider };
  },

  updateProviderKey: async (
    providerId: string,
    keyId: string,
    payload: ProviderKeyGroupUpdatePayload,
  ): Promise<ProviderKeyGroupMutationResponse> => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/providers/${encodeURIComponent(providerId)}/keys/${encodeURIComponent(keyId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    );
    const keyGroup = normalizeProviderKeyGroup(
      ((raw.key_group ?? raw) as Record<string, unknown>) || {},
      providerId,
    );
    const provider =
      raw.provider && typeof raw.provider === 'object'
        ? normalizeProvider(raw.provider as Record<string, unknown>)
        : await api.getProviders().then((list) => {
            const found = list.find((p) => p.id === providerId);
            if (!found) {
              throw new ApiError(404, 'ERR_PROVIDER_NOT_FOUND', '未找到对应供应商');
            }
            return found;
          });
    return { key_group: keyGroup, provider };
  },

  deleteProviderKey: async (
    providerId: string,
    keyId: string,
  ): Promise<ProviderKeyGroupDeleteResponse> => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/providers/${encodeURIComponent(providerId)}/keys/${encodeURIComponent(keyId)}`,
      {
        method: 'DELETE',
      },
    );
    const provider =
      raw.provider && typeof raw.provider === 'object'
        ? normalizeProvider(raw.provider as Record<string, unknown>)
        : await api.getProviders().then((list) => {
            const found = list.find((p) => p.id === providerId);
            if (!found) {
              throw new ApiError(404, 'ERR_PROVIDER_NOT_FOUND', '未找到对应供应商');
            }
            return found;
          });
    return {
      ok: raw.ok === undefined ? true : Boolean(raw.ok),
      deleted_id: typeof raw.deleted_id === 'string' ? raw.deleted_id : keyId,
      provider_id: typeof raw.provider_id === 'string' ? raw.provider_id : providerId,
      provider,
    };
  },

  probeProviderKey: (providerId: string, keyId: string) =>
    apiRequest<ProviderProbeResponse>(
      `/api/providers/${encodeURIComponent(providerId)}/keys/${encodeURIComponent(keyId)}/probe`,
      {
        method: 'POST',
        timeoutMs: 45_000,
      },
    ),

  getModelRoutes: async (): Promise<ModelRoute[]> => {
    const raw = await apiRequest<unknown>('/api/model-routes');
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.routes)
        ? ((raw as Record<string, unknown>).routes as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.items)
          ? ((raw as Record<string, unknown>).items as unknown[])
          : [];
    return list
      .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
      .map((item) => normalizeModelRoute(item));
  },

  updateModelRoutes: async (routes: ModelRoute[]): Promise<ModelRoute[]> => {
    const sanitized = routes.map((r) => {
      const fallbackProviderId =
        typeof r.fallback_provider_id === 'string' && r.fallback_provider_id.trim()
          ? r.fallback_provider_id.trim()
          : null;
      const fallbackKeyId =
        fallbackProviderId &&
        typeof r.fallback_provider_key_id === 'string' &&
        r.fallback_provider_key_id.trim()
          ? r.fallback_provider_key_id.trim()
          : null;
      const fallbackModelId =
        typeof r.fallback_model_id === 'string' && r.fallback_model_id.trim()
          ? r.fallback_model_id.trim()
          : null;
      const item: Record<string, unknown> = {
        purpose: r.purpose,
        provider_id: r.provider_id ?? null,
        provider_key_id: r.provider_id ? (r.provider_key_id ?? null) : null,
        model_id: r.model_id ?? null,
        params: r.params ?? {},
      };
      if (
        'fallback_provider_id' in r ||
        'fallback_provider_key_id' in r ||
        'fallback_model_id' in r
      ) {
        item.fallback_provider_id = fallbackProviderId;
        item.fallback_provider_key_id = fallbackKeyId;
        item.fallback_model_id = fallbackModelId;
      }
      return item;
    });
    const raw = await apiRequest<unknown>('/api/model-routes', {
      method: 'PUT',
      body: JSON.stringify({ routes: sanitized }),
    });
    if (Array.isArray(raw)) {
      return raw
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => normalizeModelRoute(item));
    }
    const obj = raw as Record<string, unknown>;
    if (Array.isArray(obj?.routes)) {
      return (obj.routes as unknown[])
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => normalizeModelRoute(item));
    }
    return api.getModelRoutes();
  },

  applyUtilityDefault: async (): Promise<ModelRoute[]> => {
    const raw = await apiRequest<unknown>('/api/model-routes/apply-utility-default', {
      method: 'POST',
    });
    if (Array.isArray(raw)) {
      return raw
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => normalizeModelRoute(item));
    }
    const obj = raw as Record<string, unknown>;
    if (Array.isArray(obj?.routes)) {
      return (obj.routes as unknown[])
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => normalizeModelRoute(item));
    }
    return api.getModelRoutes();
  },

  testModelRoute: async (
    purpose: ModelRouteTestPurpose,
    payload?: ModelRouteTestPayload,
  ): Promise<ModelRouteTestResult> => {
    const body: ModelRouteTestPayload = {};
    if (payload?.provider_id !== undefined) {
      body.provider_id =
        typeof payload.provider_id === 'string' && payload.provider_id.trim()
          ? payload.provider_id.trim()
          : null;
    }
    if (payload?.provider_key_id !== undefined) {
      body.provider_key_id =
        typeof payload.provider_key_id === 'string' && payload.provider_key_id.trim()
          ? payload.provider_key_id.trim()
          : null;
    }
    if (payload?.model_id !== undefined) {
      body.model_id =
        typeof payload.model_id === 'string' && payload.model_id.trim()
          ? payload.model_id.trim()
          : null;
    }
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/model-routes/${encodeURIComponent(purpose)}/test`,
      {
        method: 'POST',
        body: JSON.stringify(body),
        timeoutMs: 45_000,
      },
    );
    const obj = raw && typeof raw === 'object' ? raw : {};
    const resolvedPurpose: ModelRouteTestPurpose =
      obj.purpose === 'embedding' ||
      obj.purpose === 'rerank' ||
      obj.purpose === 'decision_default' ||
      obj.purpose === 'air_judge_a' ||
      obj.purpose === 'air_judge_b'
        ? obj.purpose
        : purpose;
    const errorText = readErrorText(obj.error);
    const providerEnabled = asOptionalNullableBoolean(obj.provider_enabled);
    const warning = asOptionalNullableString(obj.warning);
    const resolvedFromPurpose = asOptionalNullableString(obj.resolved_from_purpose);
    const inherited = asOptionalNullableBoolean(obj.inherited);
    return {
      ok: Boolean(obj.ok),
      purpose: resolvedPurpose,
      provider_id: asOptionalNullableString(obj.provider_id) ?? null,
      model_id: asOptionalNullableString(obj.model_id) ?? null,
      protocol: asOptionalNullableString(obj.protocol) ?? null,
      endpoint_url: asOptionalNullableString(obj.endpoint_url) ?? null,
      dimensions: asOptionalNumber(obj.dimensions) ?? null,
      top_score: asOptionalNumber(obj.top_score) ?? null,
      scored_count: asOptionalNumber(obj.scored_count) ?? null,
      reply_preview: asOptionalNullableString(obj.reply_preview) ?? null,
      latency_ms: asOptionalNumber(obj.latency_ms) ?? null,
      status_code: asOptionalNumber(obj.status_code) ?? null,
      message: asOptionalNullableString(obj.message) ?? null,
      error: errorText,
      ...(providerEnabled !== undefined ? { provider_enabled: providerEnabled } : {}),
      ...(warning !== undefined ? { warning } : {}),
      ...(resolvedFromPurpose !== undefined ? { resolved_from_purpose: resolvedFromPurpose } : {}),
      ...(typeof inherited === 'boolean' ? { inherited } : {}),
    };
  },

  /** Live single-model connectivity test; never persists anything server-side. */
  testProviderModel: async (
    providerId: string,
    payload: ProviderModelTestPayload,
  ): Promise<ProviderModelTestResult> => {
    const body: ProviderModelTestPayload = {
      model_id: payload.model_id.trim(),
      key_id: payload.key_id?.trim() || null,
      test_mode: payload.test_mode ?? 'auto',
    };
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/providers/${encodeURIComponent(providerId)}/test-model`,
      {
        method: 'POST',
        body: JSON.stringify(body),
        timeoutMs: 45_000,
      },
    );
    const obj = raw && typeof raw === 'object' ? raw : {};
    const mode: ProviderModelTestResult['mode'] =
      obj.mode === 'embedding' ||
      obj.mode === 'rerank' ||
      obj.mode === 'chat' ||
      obj.mode === 'decision'
        ? obj.mode
        : body.test_mode === 'embedding' ||
            body.test_mode === 'rerank' ||
            body.test_mode === 'decision'
          ? body.test_mode
          : 'chat';
    const providerEnabled = asOptionalNullableBoolean(obj.provider_enabled);
    const warning = asOptionalNullableString(obj.warning);
    return {
      ok: Boolean(obj.ok),
      mode,
      provider_id: asOptionalNullableString(obj.provider_id) ?? providerId,
      key_id: asOptionalNullableString(obj.key_id) ?? body.key_id ?? null,
      model_id: asOptionalNullableString(obj.model_id) ?? body.model_id,
      protocol: asOptionalNullableString(obj.protocol) ?? null,
      endpoint_url: asOptionalNullableString(obj.endpoint_url) ?? null,
      latency_ms: asOptionalNumber(obj.latency_ms) ?? null,
      status_code: asOptionalNumber(obj.status_code) ?? null,
      dimensions: asOptionalNumber(obj.dimensions) ?? null,
      top_score: asOptionalNumber(obj.top_score) ?? null,
      scored_count: asOptionalNumber(obj.scored_count) ?? null,
      reply_preview: asOptionalNullableString(obj.reply_preview) ?? null,
      message: asOptionalNullableString(obj.message) ?? null,
      error: readErrorText(obj.error),
      ...(providerEnabled !== undefined ? { provider_enabled: providerEnabled } : {}),
      ...(warning !== undefined ? { warning } : {}),
    };
  },

  // Characters
  getCharacters: async (): Promise<Character[]> => {
    const raw = await apiRequest<unknown>('/api/characters');
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.characters)
        ? ((raw as Record<string, unknown>).characters as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.items)
          ? ((raw as Record<string, unknown>).items as unknown[])
          : [];
    return list.map((item) => normalizeCharacter(item as Record<string, unknown>));
  },

  createCharacter,
  updateCharacter,
  setCharacterEnabled,

  deleteCharacter: (id: string) =>
    apiRequest<void>(`/api/characters/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  exportCharacterBundle,
  importCharacterBundle,
  getCharacterBondBook,
  importCharacterCard,
  buildCharacterExportPackUrl,
  downloadCharacterExportPack,
  uploadCharacterRefImage,
  adoptCharacterRefFromGallery,
  generateCharacterRefImage,
  setCharacterRefAsAvatar,
  deleteCharacterRefImage,

  // Prompt & Traces
  getLatestChatTrace: async (): Promise<LlmCallTrace | null> => {
    const raw = await apiRequest<unknown>('/api/traces/latest-chat');
    if (!raw) return null;
    if (typeof raw === 'object' && 'trace' in (raw as Record<string, unknown>)) {
      const inner = (raw as Record<string, unknown>).trace;
      return inner ? normalizeTrace(inner as Record<string, unknown>) : null;
    }
    const obj = raw as Record<string, unknown>;
    if (!obj.id) return null;
    return normalizeTrace(obj);
  },

  getTraces: async (params?: {
    purpose?: string;
    purpose_group?: string;
    mode?: string;
    character_id?: string;
    limit?: number;
    offset?: number;
  }): Promise<LlmCallTrace[]> => {
    const qs = new URLSearchParams();
    if (params?.purpose) qs.set('purpose', params.purpose);
    if (params?.purpose_group) qs.set('purpose_group', params.purpose_group);
    if (params?.mode) qs.set('mode', params.mode);
    if (params?.character_id) qs.set('character_id', params.character_id);
    if (params?.limit) qs.set('limit', String(params.limit));
    if (
      typeof params?.offset === 'number' &&
      Number.isFinite(params.offset) &&
      params.offset >= 0
    ) {
      qs.set('offset', String(Math.floor(params.offset)));
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    const raw = await apiRequest<unknown>(`/api/traces${suffix}`);
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.traces)
        ? ((raw as Record<string, unknown>).traces as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.items)
          ? ((raw as Record<string, unknown>).items as unknown[])
          : [];
    return list.map((item) => normalizeTrace(item as Record<string, unknown>));
  },

  getTraceById: async (traceId: string): Promise<LlmCallTrace> => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/traces/${encodeURIComponent(traceId)}`,
    );
    return normalizeTrace((raw.trace ?? raw) as Record<string, unknown>);
  },

  getPromptSlots: async (): Promise<PromptSlot[]> => {
    const raw = await apiRequest<unknown>('/api/prompt-slots');
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.slots)
        ? ((raw as Record<string, unknown>).slots as unknown[])
        : [];
    return (list as PromptSlot[]).toSorted((a, b) => a.sort_order - b.sort_order);
  },

  updatePromptSlots: async (
    slots: Array<{
      id: string;
      slot_key: string;
      sort_order: number;
      enabled: boolean;
      template_text?: string | null;
      max_chars?: number | null;
    }>,
  ): Promise<PromptSlot[]> => {
    const raw = await apiRequest<unknown>('/api/prompt-slots', {
      method: 'PUT',
      body: JSON.stringify({ slots }),
    });
    if (Array.isArray(raw)) return raw as PromptSlot[];
    const obj = raw as Record<string, unknown>;
    if (Array.isArray(obj?.slots)) return obj.slots as PromptSlot[];
    return api.getPromptSlots();
  },

  previewPrompt: (payload: {
    character_id: string;
    channel?: 'in_person' | 'phone';
    room_key?: string;
    room_id?: string | null;
    user_input?: string;
  }) =>
    apiRequest<{ manifest: PromptManifest; wire_request?: Record<string, unknown> }>(
      '/api/prompt/preview',
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  // Chat & Uploads
  getTimeline: async (params: {
    room_key?: string;
    channel?: string;
    character_id?: string;
    before_seq?: number;
    limit?: number;
  }): Promise<TimelineMessage[]> => {
    const qs = new URLSearchParams();
    if (params.room_key) qs.set('room_key', params.room_key);
    if (params.channel) qs.set('channel', params.channel);
    if (params.character_id) qs.set('character_id', params.character_id);
    if (params.before_seq !== undefined) qs.set('before_seq', String(params.before_seq));
    if (params.limit) qs.set('limit', String(params.limit));
    const raw = await apiRequest<unknown>(`/api/chat/timeline?${qs.toString()}`);
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.messages)
        ? ((raw as Record<string, unknown>).messages as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.items)
          ? ((raw as Record<string, unknown>).items as unknown[])
          : [];
    return list.map((item) => normalizeMessage(item as Record<string, unknown>));
  },

  uploadImage: async (file: File): Promise<ChatAttachment> => {
    const form = new FormData();
    form.append('file', file);
    const raw = await apiRequest<Record<string, unknown>>('/api/chat/uploads', {
      method: 'POST',
      body: form,
      isFormData: true,
      timeoutMs: UPLOAD_REQUEST_TIMEOUT_MS,
    });
    const id = String(raw.id ?? '');
    return {
      id,
      path: typeof raw.path === 'string' ? raw.path : undefined,
      mime: String(raw.mime ?? file.type ?? 'image/png'),
      bytes: Number(raw.bytes ?? file.size),
      sha256: typeof raw.sha256 === 'string' ? raw.sha256 : undefined,
      filename: typeof raw.filename === 'string' ? raw.filename : file.name,
      url: typeof raw.url === 'string' && raw.url ? raw.url : `/api/chat/uploads/${id}`,
    };
  },

  sendChatStream: (
    payload: {
      channel: 'in_person' | 'phone';
      room_key: string;
      room_id?: string | null;
      content: string;
      attachment_ids: string[];
      visible_char_ids: string[];
      reply_to_message_id?: number | null;
    },
    onEvent: (evt: SseEvent) => void,
    signal?: AbortSignal,
  ) => apiStreamSSE('/api/chat/send', payload, onEvent, signal),

  chatAssist: (payload: ChatAssistRequest, signal?: AbortSignal) =>
    apiRequest<ChatAssistResponse>('/api/chat/assist', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
      timeoutMs: 60_000,
    }),

  recallMessage: (messageId: number, recallPair = true) =>
    apiRequest<{ ok?: boolean; recalled_ids?: number[] }>(
      `/api/chat/messages/${messageId}/recall`,
      {
        method: 'POST',
        body: JSON.stringify({ recall_pair: recallPair }),
      },
    ),

  regenerateMessageStream: (
    messageId: number,
    onEvent: (evt: SseEvent) => void,
    signal?: AbortSignal,
  ) => apiStreamSSE(`/api/chat/messages/${messageId}/regenerate`, {}, onEvent, signal),

  generateMessageImage: async (
    messageId: number,
    mode: 'auto' | 'scene' | 'selfie' = 'auto',
  ): Promise<GenerateMessageImageResponse> => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/chat/messages/${messageId}/generate-image`,
      {
        method: 'POST',
        body: JSON.stringify({ mode }),
        timeoutMs: LONG_REQUEST_TIMEOUT_MS,
      },
    );
    const normalizedAttachment = normalizeChatAttachment(raw?.attachment);
    if (!normalizedAttachment) {
      throw new ApiError(500, 'INVALID_IMAGE_RESPONSE', '服务端未返回有效的图片附件');
    }
    const resolvedMode =
      typeof raw.mode === 'string' && raw.mode.trim()
        ? raw.mode.trim()
        : normalizedAttachment.mode || mode;
    const finalPrompt =
      typeof raw.final_prompt === 'string' && raw.final_prompt.trim()
        ? raw.final_prompt.trim()
        : normalizedAttachment.image_prompt;
    const topCharRef = extractCharReferenceFields(raw);
    const mergedCharRef = mergeCharReferenceFields(normalizedAttachment, topCharRef);
    const attachment: ChatAttachment = {
      ...normalizedAttachment,
      ...mergedCharRef,
      source: normalizedAttachment.source ?? 'generated',
      mode: normalizedAttachment.mode ?? resolvedMode,
      image_prompt: normalizedAttachment.image_prompt ?? finalPrompt,
    };
    return {
      ok: raw.ok === undefined ? true : Boolean(raw.ok),
      message_id: asOptionalNumber(raw.message_id) ?? messageId,
      mode: resolvedMode,
      attachment,
      final_prompt: finalPrompt,
      elapsed_ms: asOptionalNumber(raw.elapsed_ms),
      ...mergedCharRef,
    };
  },

  stopChatGeneration: async (roomKey: string): Promise<StopChatGenerationResponse> => {
    const raw = await apiRequest<Record<string, unknown>>('/api/chat/stop', {
      method: 'POST',
      body: JSON.stringify({ room_key: roomKey }),
    });
    const obj = raw && typeof raw === 'object' ? raw : {};
    return {
      ...obj,
      ok: obj.ok === undefined ? true : Boolean(obj.ok),
      stopped: obj.stopped === undefined ? undefined : Boolean(obj.stopped),
      room_key: typeof obj.room_key === 'string' ? obj.room_key : roomKey,
      stopped_count: asOptionalNumber(obj.stopped_count),
    };
  },

  getActiveChatGenerations: async (
    roomKey: string,
  ): Promise<ActiveChatGenerationsResponse> => {
    const qs = new URLSearchParams({ room_key: roomKey });
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/chat/active?${qs.toString()}`,
    );
    const obj = raw && typeof raw === 'object' ? raw : {};
    const draftsRaw = Array.isArray(obj.drafts) ? obj.drafts : [];
    const drafts: ActiveChatDraft[] = draftsRaw
      .filter((d): d is Record<string, unknown> => Boolean(d && typeof d === 'object'))
      .map((d) => {
        const rawDraftId = typeof d.draft_id === 'string' ? d.draft_id.trim() : '';
        const rawFollowupStyle =
          typeof d.followup_style === 'string' ? d.followup_style.trim() : '';
        return {
          draft_id: rawDraftId || undefined,
          character_id: String(d.character_id ?? ''),
          character_name: typeof d.character_name === 'string' ? d.character_name : undefined,
          content: typeof d.content === 'string' ? d.content : '',
          thought_content: typeof d.thought_content === 'string' ? d.thought_content : '',
          started_at: typeof d.started_at === 'string' ? d.started_at : null,
          status: typeof d.status === 'string' ? d.status : undefined,
          delta_seq: asOptionalNumber(d.delta_seq),
          is_followup: d.is_followup === undefined ? undefined : Boolean(d.is_followup),
          followup_style: rawFollowupStyle || undefined,
        };
      })
      .filter((d) => d.character_id !== '');
    const active = obj.active === undefined ? drafts.length > 0 : Boolean(obj.active);
    const stage =
      typeof obj.stage === 'string' && obj.stage.trim() ? obj.stage.trim() : undefined;
    const pendingTargetIds = Array.isArray(obj.pending_target_ids)
      ? Array.from(
          new Set(
            obj.pending_target_ids
              .map((id) => (typeof id === 'string' ? id.trim() : ''))
              .filter(Boolean),
          ),
        )
      : undefined;
    return {
      active,
      room_key: typeof obj.room_key === 'string' ? obj.room_key : roomKey,
      run_id: typeof obj.run_id === 'string' ? obj.run_id : null,
      ...(stage !== undefined ? { stage } : {}),
      ...(pendingTargetIds !== undefined ? { pending_target_ids: pendingTargetIds } : {}),
      drafts,
    };
  },

  searchChatMessages,
  wakeInPersonRoom,
  getPhoneSummaries,
  markPhoneRead,
  bookmarkMessage,
  unbookmarkMessage,
  getBookmarks,
  getMemoir,
  buildMemoirExportUrl,
  downloadMemoirExport,

  // M2 Map & Assets
  getTownMap: async (worldId?: string): Promise<TownMapResponse> => {
    const suffix = worldId ? `?world_id=${encodeURIComponent(worldId)}` : '';
    const raw = await apiRequest<Record<string, unknown>>(`/api/map/town${suffix}`);
    const placesRaw = Array.isArray(raw.places) ? raw.places : [];
    const worldRaw =
      raw.world && typeof raw.world === 'object' && !Array.isArray(raw.world)
        ? normalizeWorldSummary(raw.world as Record<string, unknown>)
        : undefined;
    return {
      user_room_id: typeof raw.user_room_id === 'string' ? raw.user_room_id : null,
      map_config: normalizeMapConfig(raw.map_config),
      world: worldRaw,
      places: placesRaw.map((p) => normalizeTownMapPlace(p as Record<string, unknown>)),
    };
  },

  getPlaceDetail: async (placeId: string, worldId?: string): Promise<PlaceDetailResponse> => {
    const suffix = worldId ? `?world_id=${encodeURIComponent(worldId)}` : '';
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/map/places/${encodeURIComponent(placeId)}${suffix}`,
    );
    const roomsRaw = Array.isArray(raw.rooms) ? raw.rooms : [];
    const rooms: PlaceRoomDetail[] = roomsRaw.map((item) => {
      const r = item as Record<string, unknown>;
      const chars = Array.isArray(r.characters)
        ? r.characters.map((c) => normalizeMapCharacter(c as Record<string, unknown>))
        : [];
      return {
        ...normalizeRoom(r, placeId),
        characters: chars,
      };
    });
    const place = normalizeTownMapPlace((raw.place ?? {}) as Record<string, unknown>);
    return {
      place,
      user_room_id: typeof raw.user_room_id === 'string' ? raw.user_room_id : null,
      rooms,
    };
  },

  updatePlace,
  updateMapConfig,
  clearPlaceCover,
  clearRoomBg,
  uploadMapAsset,
  adoptMapAssetFromGallery,
  adoptGalleryImageAsMapAsset,
  clearFloorplanAsset,
  restorePresetFloorplan,

  clearTownBg: async (worldId?: string, opts?: { deleteCustom?: boolean }): Promise<{
    ok?: boolean;
    cleared: boolean;
    bg_mode?: MapBgMode;
    bg_cleared?: boolean;
    has_preset_bg?: boolean;
    has_custom_bg?: boolean;
    map_config: MapConfig;
  }> => {
    const qs = buildTownBgQuery(worldId, opts);
    const raw = await apiRequest<Record<string, unknown>>(`/api/map/assets/town-bg${qs}`, {
      method: 'DELETE',
    });
    const mapConfig = normalizeMapConfig(
      raw.map_config ?? {
        bg_cleared: raw.bg_cleared ?? true,
        has_preset_bg: raw.has_preset_bg,
        bg_mode: raw.bg_mode ?? 'svg',
      },
    );
    return {
      ok: raw.ok === undefined ? true : Boolean(raw.ok),
      cleared: raw.cleared === undefined ? true : Boolean(raw.cleared),
      bg_mode: mapConfig.bg_mode,
      bg_cleared: mapConfig.bg_cleared,
      has_preset_bg: mapConfig.has_preset_bg,
      has_custom_bg: mapConfig.has_custom_bg,
      map_config: mapConfig,
    };
  },

  restorePresetTownBg: async (worldId?: string, opts?: { deleteCustom?: boolean }): Promise<{
    restored: boolean;
    bg_mode?: MapBgMode;
    bg_cleared?: boolean;
    has_preset_bg?: boolean;
    has_custom_bg?: boolean;
    map_config: MapConfig;
  }> => {
    const qs = buildTownBgQuery(worldId, opts);
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/map/assets/town-bg/restore-preset${qs}`,
      { method: 'POST' },
    );
    const mapConfig = normalizeMapConfig(raw.map_config);
    return {
      restored: raw.restored === undefined ? true : Boolean(raw.restored),
      bg_mode: mapConfig.bg_mode,
      bg_cleared: mapConfig.bg_cleared,
      has_preset_bg: mapConfig.has_preset_bg,
      has_custom_bg: mapConfig.has_custom_bg,
      map_config: mapConfig,
    };
  },

  // M2 Schedules & Revisions
  getSchedule: async (params: {
    character_id: string;
    date?: string;
  }): Promise<ScheduleResponse> => {
    const qs = new URLSearchParams();
    qs.set('character_id', params.character_id);
    if (params.date) qs.set('date', params.date);
    const raw = await apiRequest<Record<string, unknown>>(`/api/schedules?${qs.toString()}`);
    const slotsRaw = Array.isArray(raw.slots) ? raw.slots : [];
    const rawCurrentMinute = asOptionalNumber(raw.current_minute);
    const currentMinute =
      rawCurrentMinute !== undefined && rawCurrentMinute >= 0 && rawCurrentMinute <= 59
        ? Math.floor(rawCurrentMinute)
        : null;
    return {
      character_id: String(raw.character_id ?? params.character_id),
      local_date: String(raw.local_date ?? params.date ?? ''),
      town_weather: typeof raw.town_weather === 'string' ? raw.town_weather : null,
      daily_outfit: typeof raw.daily_outfit === 'string' ? raw.daily_outfit : null,
      current_hour: typeof raw.current_hour === 'number' ? raw.current_hour : null,
      current_minute: currentMinute,
      slots: slotsRaw
        .map((s) => normalizeScheduleSlot(s as Record<string, unknown>))
        .toSorted((a, b) => a.hour - b.hour || a.start_minute - b.start_minute),
    };
  },

  generateSchedule: (payload?: {
    character_id?: string;
    date?: string;
    force_unlocked?: boolean;
  }) =>
    apiRequest<Record<string, unknown>>('/api/schedules/generate', {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    }),

  patchScheduleSlot,
  updateScheduleSlot,
  inviteScheduleSlot,
  splitScheduleHour,
  mergeScheduleHour,

  getScheduleRevisions: async (params: {
    character_id: string;
    date?: string;
  }): Promise<ScheduleRevision[]> => {
    const qs = new URLSearchParams();
    qs.set('character_id', params.character_id);
    if (params.date) qs.set('date', params.date);
    const raw = await apiRequest<unknown>(`/api/schedules/revisions?${qs.toString()}`);
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.revisions)
        ? ((raw as Record<string, unknown>).revisions as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.items)
          ? ((raw as Record<string, unknown>).items as unknown[])
          : [];
    return list.map((item) => normalizeScheduleRevision(item as Record<string, unknown>));
  },

  triggerBackgroundTick: () =>
    apiRequest<BackgroundTickResult>('/api/schedules/tick', {
      method: 'POST',
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    }),

  // --- M3 Worldbook (Lorebook) ---
  getWorldbookEntries: async (params?: {
    scope_character_id?: string;
    scope_place_id?: string;
    scope_room_id?: string;
    enabled_only?: boolean;
    include_global?: boolean;
  }): Promise<WorldbookEntry[]> => {
    const qs = new URLSearchParams();
    if (params?.scope_character_id) qs.set('scope_character_id', params.scope_character_id);
    if (params?.scope_place_id) qs.set('scope_place_id', params.scope_place_id);
    if (params?.scope_room_id) qs.set('scope_room_id', params.scope_room_id);
    if (params?.enabled_only) qs.set('enabled_only', 'true');
    if (params?.include_global) qs.set('include_global', 'true');
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    const raw = await apiRequest<unknown>(`/api/worldbook${suffix}`);
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.entries)
        ? ((raw as Record<string, unknown>).entries as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.items)
          ? ((raw as Record<string, unknown>).items as unknown[])
          : [];
    return list.map((item) => normalizeWorldbookEntry(item as Record<string, unknown>));
  },

  createWorldbookEntry: async (
    payload: WorldbookEntryUpsertPayload,
  ): Promise<WorldbookEntry> => {
    // Strictly send only schema-approved fields (backend uses extra='forbid') and NEVER trim content
    const body: Record<string, unknown> = {
      name: payload.name,
      content: payload.content,
      enabled: payload.enabled,
      trigger_mode: payload.trigger_mode,
      keywords: payload.keywords,
      secondary_keys: payload.secondary_keys,
      secondary_logic: payload.secondary_logic,
      scan_depth: payload.scan_depth,
      insertion_slot: payload.insertion_slot,
      priority: payload.priority,
      scope_character_id: payload.scope_character_id,
      scope_place_id: payload.scope_place_id,
      scope_room_id: payload.scope_room_id,
    };
    if (payload.id) body.id = payload.id;
    const raw = await apiRequest<Record<string, unknown>>('/api/worldbook', {
      method: 'POST',
      body: JSON.stringify(body),
    });
    return normalizeWorldbookEntry((raw.entry ?? raw) as Record<string, unknown>);
  },

  updateWorldbookEntry: async (
    entryId: string,
    payload: Partial<WorldbookEntryUpsertPayload>,
  ): Promise<WorldbookEntry> => {
    const body: Record<string, unknown> = {};
    if (payload.name !== undefined) body.name = payload.name;
    if (payload.content !== undefined) body.content = payload.content; // NEVER .trim()
    if (payload.enabled !== undefined) body.enabled = payload.enabled;
    if (payload.trigger_mode !== undefined) body.trigger_mode = payload.trigger_mode;
    if (payload.keywords !== undefined) body.keywords = payload.keywords;
    if (payload.secondary_keys !== undefined) body.secondary_keys = payload.secondary_keys;
    if (payload.secondary_logic !== undefined) body.secondary_logic = payload.secondary_logic;
    if (payload.scan_depth !== undefined) body.scan_depth = payload.scan_depth;
    if (payload.insertion_slot !== undefined) body.insertion_slot = payload.insertion_slot;
    if (payload.priority !== undefined) body.priority = payload.priority;
    if (payload.scope_character_id !== undefined)
      body.scope_character_id = payload.scope_character_id;
    if (payload.scope_place_id !== undefined) body.scope_place_id = payload.scope_place_id;
    if (payload.scope_room_id !== undefined) body.scope_room_id = payload.scope_room_id;

    const raw = await apiRequest<Record<string, unknown>>(
      `/api/worldbook/${encodeURIComponent(entryId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(body),
      },
    );
    return normalizeWorldbookEntry((raw.entry ?? raw) as Record<string, unknown>);
  },

  deleteWorldbookEntry: (entryId: string) =>
    apiRequest<{ deleted?: boolean; id?: string }>(
      `/api/worldbook/${encodeURIComponent(entryId)}`,
      { method: 'DELETE' },
    ),

  testWorldbook: async (payload: WorldbookTestRequest): Promise<WorldbookTestResult> => {
    const body: Record<string, unknown> = {
      messages: payload.messages,
    };
    if (payload.character_id) body.character_id = payload.character_id;
    if (payload.place_id) body.place_id = payload.place_id;
    if (payload.room_id) body.room_id = payload.room_id;
    if (typeof payload.max_chars === 'number' && Number.isFinite(payload.max_chars)) {
      body.max_chars = payload.max_chars;
    }
    if (typeof payload.recursion_enabled === 'boolean') {
      body.recursion_enabled = payload.recursion_enabled;
    }
    if (typeof payload.recursion_depth === 'number' && Number.isFinite(payload.recursion_depth)) {
      body.recursion_depth = payload.recursion_depth;
    }

    const raw = await apiRequest<Record<string, unknown>>('/api/worldbook/test', {
      method: 'POST',
      body: JSON.stringify(body),
    });
    return normalizeWorldbookTestResult(raw);
  },

  exportWorldbook: async (): Promise<WorldbookExportPayload> => {
    const raw = await apiRequest<Record<string, unknown>>('/api/worldbook/export');
    const entriesRaw = Array.isArray(raw.entries) ? raw.entries : [];
    return {
      format: String(raw.format ?? 'private_rp_town_worldbook'),
      version: asOptionalNumber(raw.version) ?? 1,
      exported_at: typeof raw.exported_at === 'string' ? raw.exported_at : undefined,
      entries: entriesRaw.map((e) => normalizeWorldbookEntry(e as Record<string, unknown>)),
    };
  },

  importWorldbook: async (data: unknown, replace = false): Promise<WorldbookImportResult> => {
    const body: Record<string, unknown> = Array.isArray(data)
      ? { entries: data, replace }
      : { data, replace };
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/worldbook/import?replace=${replace ? 'true' : 'false'}`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    );
    const entriesRaw = Array.isArray(raw.entries) ? raw.entries : [];
    return {
      imported: asOptionalNumber(raw.imported) ?? entriesRaw.length,
      created: asOptionalNumber(raw.created) ?? 0,
      updated: asOptionalNumber(raw.updated) ?? 0,
      replaced: Boolean(raw.replaced ?? replace),
      source_format: typeof raw.source_format === 'string' ? raw.source_format : undefined,
      warnings: Array.isArray(raw.warnings) ? raw.warnings.map((w) => String(w)) : [],
      entries: entriesRaw.map((e) => normalizeWorldbookEntry(e as Record<string, unknown>)),
    };
  },

  // --- M3 Character-Isolated Core Cards & Long-Term Memory ---
  getCoreCards: async (characterId: string): Promise<CharacterCoreCard[]> => {
    const qs = new URLSearchParams({ character_id: characterId });
    const raw = await apiRequest<unknown>(`/api/memories/core-cards?${qs.toString()}`);
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.cards)
        ? ((raw as Record<string, unknown>).cards as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.core_cards)
          ? ((raw as Record<string, unknown>).core_cards as unknown[])
          : Array.isArray((raw as Record<string, unknown>)?.items)
            ? ((raw as Record<string, unknown>).items as unknown[])
            : [];
    return list.map((item) => normalizeCoreCard(item as Record<string, unknown>));
  },

  createCoreCard: async (payload: CoreCardUpsertPayload): Promise<CharacterCoreCard> => {
    const raw = await apiRequest<Record<string, unknown>>('/api/memories/core-cards', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    return normalizeCoreCard((raw.card ?? raw.core_card ?? raw) as Record<string, unknown>);
  },

  updateCoreCard: async (
    cardId: number,
    payload: Partial<CoreCardUpsertPayload> & { character_id: string },
  ): Promise<CharacterCoreCard> => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/memories/core-cards/${cardId}?${new URLSearchParams({ character_id: payload.character_id }).toString()}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    );
    return normalizeCoreCard((raw.card ?? raw.core_card ?? raw) as Record<string, unknown>);
  },

  deleteCoreCard: (cardId: number, characterId: string) => {
    const qs = new URLSearchParams({ character_id: characterId });
    return apiRequest<void>(`/api/memories/core-cards/${cardId}?${qs.toString()}`, {
      method: 'DELETE',
    });
  },

  getMemories: async (params: {
    character_id: string;
    tier?: string;
    status?: string;
    imprint_level?: string;
    limit?: number;
  }): Promise<MemoryItem[]> => {
    const qs = new URLSearchParams({ character_id: params.character_id });
    if (params.tier) qs.set('tier', params.tier);
    if (params.status) qs.set('status', params.status);
    if (params.imprint_level) qs.set('imprint_level', params.imprint_level);
    if (params.limit) qs.set('limit', String(params.limit));
    const raw = await apiRequest<unknown>(`/api/memories?${qs.toString()}`);
    const list = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>)?.memories)
        ? ((raw as Record<string, unknown>).memories as unknown[])
        : Array.isArray((raw as Record<string, unknown>)?.items)
          ? ((raw as Record<string, unknown>).items as unknown[])
          : [];
    return list.map((item) => normalizeMemoryItem(item as Record<string, unknown>));
  },

  createMemory: async (payload: MemoryUpsertPayload): Promise<MemoryItem> => {
    const raw = await apiRequest<Record<string, unknown>>('/api/memories', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    return normalizeMemoryItem((raw.memory ?? raw) as Record<string, unknown>);
  },

  updateMemory: async (
    memoryId: number,
    payload: Partial<MemoryUpsertPayload> & { character_id: string },
  ): Promise<MemoryItem> => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/memories/${memoryId}?${new URLSearchParams({ character_id: payload.character_id }).toString()}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    );
    return normalizeMemoryItem((raw.memory ?? raw) as Record<string, unknown>);
  },

  deleteMemory: (memoryId: number, characterId: string) => {
    const qs = new URLSearchParams({ character_id: characterId });
    return apiRequest<void>(`/api/memories/${memoryId}?${qs.toString()}`, {
      method: 'DELETE',
    });
  },

  recallTestMemory: async (payload: {
    character_id: string;
    query: string;
    max_chars?: number;
  }): Promise<MemoryRecallTestResult> => {
    const raw = await apiRequest<Record<string, unknown>>('/api/memories/recall-test', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    return normalizeRecallTestResult(raw);
  },

  undoMemoryCuration: async (mutationId: string): Promise<MemoryUndoResult> => {
    const raw = await apiRequest<Record<string, unknown>>(
      `/api/memories/curate-undo/${encodeURIComponent(mutationId)}`,
      {
        method: 'POST',
      },
    );
    return {
      ...raw,
      ok: raw.ok === undefined ? true : Boolean(raw.ok),
      undone: raw.undone === undefined ? true : Boolean(raw.undone),
      mutation_id: String(raw.mutation_id ?? mutationId),
      summary: typeof raw.summary === 'string' ? raw.summary : undefined,
    };
  },

  summarizeMemoriesNow: (payload: { character_id: string; force?: boolean }) =>
    apiRequest<MemorySummarizeResult>('/api/memories/summarize-now', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    }),

  reindexMemoryEmbeddings: (payload?: { character_id?: string }) =>
    apiRequest<MemoryReindexResult>('/api/memories/reindex-embeddings', {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
      timeoutMs: LONG_REQUEST_TIMEOUT_MS,
    }),
};
