import {
  getApiBase,
  getStoredToken,
  setApiBase,
  setStoredToken as setStoredTokenRaw,
} from './api';
import {
  buildNativeCredentialFingerprint,
  isNativeAuthError,
  isValidPushToken,
  shouldAutoSyncNativePush,
} from './nativePushSync';
import { normalizeScheduleDeepLink } from './townEventHelpers';

/**
 * Capacitor 8 Android 16 native bridge for `CompanionPush` foreground service
 * (`foregroundServiceType="remoteMessaging"` + independent OkHttp WebSocket).
 *
 * Design principles:
 * - Zero extra runtime npm dependency in `frontend/` (uses Capacitor's injected
 *   `window.Capacitor` bridge directly when inside Android WebView).
 * - Safe, zero-throw degradation in ordinary Web browsers (`isNative: false`).
 * - Honest diagnostics: never fabricates green checkmarks when the native plugin
 *   is absent or reports false/unknown states.
 * - Never logs raw authentication tokens or passwords.
 *
 * Canonical Kotlin `@CapacitorPlugin(name = "CompanionPush")` contract:
 *   Methods:
 *     - getKeepAliveStatus() -> KeepAliveStatusRaw
 *     - startService({ serverUrl: string, token: string }) -> { ok?: boolean, message?: string }
 *     - stopService() -> { ok?: boolean, message?: string }
 *     - requestNotificationPermission() -> { ok?: boolean, granted?: boolean, message?: string }
 *     - openNotificationSettings() -> { ok?: boolean, message?: string }
 *     - openBatteryOptimizationSettings() -> { ok?: boolean, message?: string }
 *     - openAppDetailsSettings() -> { ok?: boolean, message?: string }
 *     - getPendingDeepLink() -> { url?: string | null, path?: string | null, characterId?: string | null }
 *     - getLaunchDeepLink() -> { url?: string | null, path?: string | null, characterId?: string | null }
 *   Events:
 *     - "deepLink" -> { url?: string, path?: string, characterId?: string }
 *     - "statusChanged" -> KeepAliveStatusRaw
 */

export const COMPANION_PUSH_PLUGIN_NAME = 'CompanionPush';
export const DEEP_LINK_EVENT_NAME = 'rptown:deeplink';
export const DEEP_LINK_REFRESH_EVENT_NAME = 'rptown:deeplink-refresh';

export type CapacitorPlatform = 'android' | 'ios' | 'web';

export type NativeWsConnectionState =
  | 'connected'
  | 'connecting'
  | 'reconnecting'
  | 'disconnected'
  | 'unavailable';

export interface KeepAliveStatus {
  /** True only when running inside a Capacitor native container (Android/iOS). */
  isNative: boolean;
  /** Active Capacitor runtime platform. */
  platform: CapacitorPlatform;
  /** True only when native `CompanionPush` plugin is registered and responsive. */
  pluginAvailable: boolean;
  /** Android SDK API level (e.g. 36 on Android 16), or null on Web / unknown. */
  androidApiLevel: number | null;
  /** Real Android POST_NOTIFICATIONS + channel notification authorization; null on Web/unknown. */
  notificationsEnabled: boolean | null;
  /** Real PowerManager.isIgnoringBatteryOptimizations(pkg); null on Web/unknown. */
  batteryOptimizationIgnored: boolean | null;
  /** Whether CompanionPushService (remoteMessaging FGS) is currently running. */
  serviceRunning: boolean;
  /** Foreground service type reported by native layer (must be "remoteMessaging", never "dataSync"). */
  foregroundServiceType: string | null;
  /** Real native OkHttp WebSocket connection state. */
  wsState: NativeWsConnectionState;
  /** Convenience boolean strictly aligned with `wsState === 'connected'`. */
  wsConnected: boolean;
  /** Active server base URL configured for the native service (no token). */
  serverUrl: string | null;
  /** Epoch ms of last successful native WS ping/pong heartbeat, or null if never received. */
  lastHeartbeatAtMs: number | null;
  /** Seconds elapsed since last heartbeat, or null if no heartbeat recorded yet. */
  lastHeartbeatAgoSec: number | null;
  /** Last ACKed push msg_id reported by native layer, if any. */
  lastAckMsgId: string | null;
  /** Epoch ms of last ACK sent by native layer, if any. */
  lastAckAtMs: number | null;
  /** Last error reported by native FGS/WS or bridge call, or null when clean. */
  lastError: string | null;
  /** Client epoch ms when this status snapshot was captured. */
  checkedAtMs: number;
}

export interface NativeActionResult {
  ok: boolean;
  isNative: boolean;
  code?: string;
  message?: string;
  granted?: boolean;
}

export interface SyncNativePushOptions {
  serverUrl?: string;
  token?: string;
  onlyIfRunningOrError?: boolean;
  force?: boolean;
}

export interface SyncNativePushResult extends NativeActionResult {
  skipped?: boolean;
  reason?: string;
}

export interface DeepLinkTarget {
  path: string;
  charId: string | null;
  rawUrl: string;
  source: 'capacitor_app' | 'companion_push' | 'launch_url' | 'web_event';
}

export interface NativeBackButtonOptions {
  /** Route paths treated as app roots where double-back exits instead of history.back(). Defaults to ['/', '/town']. */
  rootPaths?: readonly string[];
  /** Confirmation window in ms for double-back exit at root routes. Defaults to 2000. */
  exitWindowMs?: number;
  /** Lightweight toast copy shown on first back press at root routes. */
  exitHintMessage?: string;
  /** Optional custom toast renderer; defaults to a lightweight floating pill toast. */
  onExitHint?: (message: string) => void;
  /** Optional custom exit handler; defaults to Capacitor `App.exitApp()`. */
  onExitApp?: () => void | Promise<void>;
}

export interface ServerHealthResult {
  ok: boolean;
  status?: number;
  version?: string;
  db?: string;
  latencyMs: number;
  error?: string;
}

export type DeviceTokenIssueResult =
  | { ok: true; token: string; tokenHint: string; expiresAt: string }
  | { ok: false; code: string; message: string };

interface PluginListenerHandle {
  remove: () => Promise<void> | void;
}

interface CapacitorPluginProxy {
  addListener?: (
    eventName: string,
    listenerFunc: (data: Record<string, unknown>) => void,
  ) => Promise<PluginListenerHandle> | PluginListenerHandle;
  [method: string]: unknown;
}

interface CapacitorGlobal {
  isNativePlatform?: () => boolean;
  getPlatform?: () => string;
  isPluginAvailable?: (name: string) => boolean;
  Plugins?: Record<string, CapacitorPluginProxy | undefined>;
  nativePromise?: <T = Record<string, unknown>>(
    pluginName: string,
    methodName: string,
    options?: Record<string, unknown>,
  ) => Promise<T>;
}

declare global {
  interface Window {
    Capacitor?: CapacitorGlobal;
  }
}

let lastAutoSyncedFingerprint: string | null = null;
let inflightAutoSync: { fingerprint: string; promise: Promise<SyncNativePushResult> } | null = null;

export function setStoredToken(token: string | null): void {
  setStoredTokenRaw(token);
  if (!token || !token.trim()) {
    lastAutoSyncedFingerprint = null;
  }
}

function getCapacitorGlobal(): CapacitorGlobal | null {
  if (typeof window === 'undefined') return null;
  const cap = window.Capacitor;
  return cap && typeof cap === 'object' ? cap : null;
}

export function getCapacitorPlatform(): CapacitorPlatform {
  const cap = getCapacitorGlobal();
  if (!cap) return 'web';
  try {
    const raw = typeof cap.getPlatform === 'function' ? cap.getPlatform() : 'web';
    if (raw === 'android' || raw === 'ios') return raw;
    if (typeof cap.isNativePlatform === 'function' && cap.isNativePlatform()) {
      return 'android';
    }
  } catch {
    // ignore bridge probe errors
  }
  return 'web';
}

export function isNativeCapacitor(): boolean {
  const cap = getCapacitorGlobal();
  if (!cap) return false;
  try {
    if (typeof cap.isNativePlatform === 'function') {
      return Boolean(cap.isNativePlatform());
    }
    const platform = getCapacitorPlatform();
    return platform === 'android' || platform === 'ios';
  } catch {
    return false;
  }
}

export function hasCompanionPushPlugin(): boolean {
  if (!isNativeCapacitor()) return false;
  const cap = getCapacitorGlobal();
  if (!cap) return false;
  try {
    if (
      typeof cap.isPluginAvailable === 'function' &&
      cap.isPluginAvailable(COMPANION_PUSH_PLUGIN_NAME)
    ) {
      return true;
    }
    return Boolean(cap.Plugins?.[COMPANION_PUSH_PLUGIN_NAME]);
  } catch {
    return false;
  }
}

function getCompanionPushProxy(): CapacitorPluginProxy | null {
  const proxy = getCapacitorGlobal()?.Plugins?.[COMPANION_PUSH_PLUGIN_NAME];
  return proxy && typeof proxy === 'object' ? proxy : null;
}

async function invokeCompanionPush<T extends Record<string, unknown>>(
  methodName: string,
  options?: Record<string, unknown>,
): Promise<T> {
  const cap = getCapacitorGlobal();
  if (!cap || !isNativeCapacitor()) {
    throw new Error('WEB_FALLBACK');
  }

  const proxy = getCompanionPushProxy();
  const fn = proxy?.[methodName];
  if (typeof fn === 'function') {
    const res = await (fn as (opts?: Record<string, unknown>) => Promise<T> | T).call(
      proxy,
      options ?? {},
    );
    return (res && typeof res === 'object' ? res : {}) as T;
  }

  if (typeof cap.nativePromise === 'function' && hasCompanionPushPlugin()) {
    const res = await cap.nativePromise<T>(COMPANION_PUSH_PLUGIN_NAME, methodName, options ?? {});
    return (res && typeof res === 'object' ? res : {}) as T;
  }

  throw new Error(`NATIVE_METHOD_UNAVAILABLE:${methodName}`);
}

function asOptionalBoolean(value: unknown): boolean | null {
  return typeof value === 'boolean' ? value : null;
}

function asOptionalNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const n = Number(value);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

function asOptionalString(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function normalizeWsState(rawState: unknown, wsConnected: boolean): NativeWsConnectionState {
  if (typeof rawState === 'string') {
    const normalized = rawState.trim().toLowerCase();
    if (
      normalized === 'connected' ||
      normalized === 'connecting' ||
      normalized === 'reconnecting' ||
      normalized === 'disconnected' ||
      normalized === 'unavailable'
    ) {
      return normalized;
    }
    if (normalized === 'open') return 'connected';
    if (normalized === 'closed' || normalized === 'idle') return 'disconnected';
  }
  return wsConnected ? 'connected' : 'disconnected';
}

function buildWebFallbackStatus(): KeepAliveStatus {
  const configured = getApiBase();
  return {
    isNative: false,
    platform: 'web',
    pluginAvailable: false,
    androidApiLevel: null,
    notificationsEnabled: null,
    batteryOptimizationIgnored: null,
    serviceRunning: false,
    foregroundServiceType: null,
    wsState: 'unavailable',
    wsConnected: false,
    serverUrl: configured || null,
    lastHeartbeatAtMs: null,
    lastHeartbeatAgoSec: null,
    lastAckMsgId: null,
    lastAckAtMs: null,
    lastError: null,
    checkedAtMs: Date.now(),
  };
}

function normalizeNativeStatus(
  raw: Record<string, unknown>,
  platform: CapacitorPlatform,
): KeepAliveStatus {
  const now = Date.now();
  const notificationsEnabled = asOptionalBoolean(
    raw.notificationsEnabled ?? raw.notificationPermissionGranted ?? raw.notifications_enabled,
  );
  const batteryOptimizationIgnored = asOptionalBoolean(
    raw.batteryOptimizationIgnored ??
      raw.ignoringBatteryOptimizations ??
      raw.battery_optimization_ignored,
  );
  const serviceRunning = Boolean(raw.serviceRunning ?? raw.service_running ?? false);
  const rawWsConnected = asOptionalBoolean(raw.wsConnected ?? raw.ws_connected);
  const wsState = normalizeWsState(
    raw.wsState ?? raw.ws_state ?? raw.connectionState,
    rawWsConnected === true,
  );
  const wsConnected = rawWsConnected ?? wsState === 'connected';

  const lastHeartbeatAtMs = asOptionalNumber(
    raw.lastHeartbeatAtMs ?? raw.lastHeartbeatAt ?? raw.last_heartbeat_at_ms,
  );
  const explicitAgoSec = asOptionalNumber(
    raw.lastHeartbeatAgoSec ?? raw.lastHeartbeatSecondsAgo ?? raw.last_heartbeat_ago_sec,
  );
  let lastHeartbeatAgoSec: number | null = null;
  if (explicitAgoSec !== null && explicitAgoSec >= 0) {
    lastHeartbeatAgoSec = Math.floor(explicitAgoSec);
  } else if (lastHeartbeatAtMs !== null && lastHeartbeatAtMs > 0) {
    lastHeartbeatAgoSec = Math.max(0, Math.floor((now - lastHeartbeatAtMs) / 1000));
  }

  return {
    isNative: true,
    platform,
    pluginAvailable: true,
    androidApiLevel: asOptionalNumber(raw.androidApiLevel ?? raw.sdkInt ?? raw.android_api_level),
    notificationsEnabled,
    batteryOptimizationIgnored,
    serviceRunning,
    foregroundServiceType: asOptionalString(
      raw.foregroundServiceType ?? raw.foreground_service_type,
    ),
    wsState,
    wsConnected,
    serverUrl: asOptionalString(raw.serverUrl ?? raw.server_url) ?? (getApiBase() || null),
    lastHeartbeatAtMs,
    lastHeartbeatAgoSec,
    lastAckMsgId: asOptionalString(raw.lastAckMsgId ?? raw.last_ack_msg_id),
    lastAckAtMs: asOptionalNumber(raw.lastAckAtMs ?? raw.last_ack_at_ms),
    lastError: asOptionalString(raw.lastError ?? raw.last_error ?? raw.error),
    checkedAtMs: now,
  };
}

/**
 * Fetch real-time keep-alive diagnostics from the native `CompanionPush` plugin.
 * Never throws and never fabricates healthy states when running in Web browsers
 * or when the native plugin is missing/errors.
 */
export async function getKeepAliveStatus(): Promise<KeepAliveStatus> {
  if (!isNativeCapacitor()) {
    return buildWebFallbackStatus();
  }

  const platform = getCapacitorPlatform();
  if (!hasCompanionPushPlugin()) {
    return {
      ...buildWebFallbackStatus(),
      isNative: true,
      platform,
      pluginAvailable: false,
      lastError: '原生 CompanionPush 插件尚未注册到当前 APK（需完成 Kotlin FGS 模块集成）。',
      checkedAtMs: Date.now(),
    };
  }

  try {
    const raw = await invokeCompanionPush<Record<string, unknown>>('getKeepAliveStatus');
    return normalizeNativeStatus(raw, platform);
  } catch (err) {
    return {
      ...buildWebFallbackStatus(),
      isNative: true,
      platform,
      pluginAvailable: false,
      lastError: err instanceof Error ? err.message : '读取原生保活状态失败',
      checkedAtMs: Date.now(),
    };
  }
}

export function normalizeServerUrl(
  input: string,
): { ok: true; url: string } | { ok: false; error: string } {
  const trimmed = input.trim();
  if (!trimmed) {
    return { ok: false, error: '请输入服务端地址（如 https://town.example.com 或 Tailscale 地址）' };
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return { ok: false, error: '服务端地址仅支持 http:// 或 https:// 协议' };
    }
    if (!parsed.hostname) {
      return { ok: false, error: '服务端地址缺少有效主机名' };
    }
    const cleanPath = parsed.pathname.replace(/\/+$/, '');
    return {
      ok: true,
      url: `${parsed.protocol}//${parsed.host}${cleanPath === '/' ? '' : cleanPath}`,
    };
  } catch {
    return { ok: false, error: '服务端地址格式无效，请填写完整 URL（例如 https://your-host:8411）' };
  }
}

export function maskTokenTail(token: string | null | undefined): string | null {
  if (!token) return null;
  const trimmed = token.trim();
  if (!trimmed) return null;
  return trimmed.length <= 4 ? '••••' : `••••${trimmed.slice(-4)}`;
}

export function isValidBase64UrlToken(token: string): boolean {
  return isValidPushToken(token);
}

interface NativeActionCopy {
  webFallback: string;
  pluginMissing: string;
  defaultSuccess: string;
  defaultFailure: string;
  failureCode: string;
}

async function runNativeAction(
  methodName: string,
  options: Record<string, unknown> | undefined,
  copy: NativeActionCopy,
): Promise<NativeActionResult> {
  if (!isNativeCapacitor()) {
    return { ok: false, isNative: false, code: 'WEB_FALLBACK', message: copy.webFallback };
  }
  if (!hasCompanionPushPlugin()) {
    return { ok: false, isNative: true, code: 'PLUGIN_NOT_INSTALLED', message: copy.pluginMissing };
  }
  try {
    const res = await invokeCompanionPush<Record<string, unknown>>(methodName, options);
    const granted = asOptionalBoolean(res.granted ?? res.notificationsEnabled) ?? undefined;
    if (res.ok === false) {
      return {
        ok: false,
        isNative: true,
        granted,
        code: asOptionalString(res.code) ?? copy.failureCode,
        message: asOptionalString(res.message ?? res.error) ?? copy.defaultFailure,
      };
    }
    return {
      ok: granted !== false,
      isNative: true,
      granted,
      message: asOptionalString(res.message) ?? copy.defaultSuccess,
    };
  } catch (err) {
    return {
      ok: false,
      isNative: true,
      code: 'NATIVE_ERROR',
      message: err instanceof Error ? err.message : copy.defaultFailure,
    };
  }
}

/**
 * Start Android 16 `CompanionPushService` (`foregroundServiceType="remoteMessaging"`).
 * Passes serverUrl & base64url auth token to native Kotlin OkHttp WebSocket client.
 */
export async function startService(
  serverUrl: string,
  token: string,
): Promise<NativeActionResult> {
  const urlCheck = normalizeServerUrl(serverUrl);
  if (!urlCheck.ok) {
    return {
      ok: false,
      isNative: isNativeCapacitor(),
      code: 'INVALID_SERVER_URL',
      message: urlCheck.error,
    };
  }
  const trimmedToken = token.trim();
  if (!trimmedToken) {
    return {
      ok: false,
      isNative: isNativeCapacitor(),
      code: 'MISSING_TOKEN',
      message: '缺少设备认证令牌（base64url Token），请先签发或填入设备令牌。',
    };
  }
  const res = await runNativeAction(
    'startService',
    { serverUrl: urlCheck.url, token: trimmedToken },
    {
      webFallback: '当前为 Web 浏览器环境，无法启动 Android 原生前台保活服务（请安装 Android 16 APK）。',
      pluginMissing: '原生 CompanionPush 插件未安装，无法启动后台保活服务。',
      defaultSuccess: '已请求启动原生远程消息保活服务',
      defaultFailure: '启动原生保活服务失败',
      failureCode: 'NATIVE_START_FAILED',
    },
  );
  if (res.ok) {
    const fp = buildNativeCredentialFingerprint(urlCheck.url, trimmedToken);
    if (fp) {
      lastAutoSyncedFingerprint = fp;
    }
  }
  return res;
}

/** Stop Android 16 `CompanionPushService`. */
export async function stopService(): Promise<NativeActionResult> {
  lastAutoSyncedFingerprint = null;
  return runNativeAction('stopService', undefined, {
    webFallback: '当前为 Web 浏览器环境，无正在运行的 Android 原生前台服务。',
    pluginMissing: '原生 CompanionPush 插件未安装。',
    defaultSuccess: '已停止原生保活服务',
    defaultFailure: '停止原生保活服务失败',
    failureCode: 'NATIVE_STOP_FAILED',
  });
}

/**
 * Synchronize WebView `(serverUrl, token)` into Android native `CompanionPushService`
 * (`PushConfigStore`) so OkHttp WebSocket never stays stuck on a stale/revoked token.
 *
 * - Never throws uncaught exceptions.
 * - Never logs or returns plaintext tokens.
 * - When `force: true` or `onlyIfRunningOrError: false`, always pushes via `startService`.
 * - When `onlyIfRunningOrError: true` (default), inspects `getKeepAliveStatus()` via
 *   `shouldAutoSyncNativePush` to self-heal auth errors (401/403/4401) and hot-switch
 *   running services without re-enabling explicitly stopped services or looping.
 */
export async function syncNativePushCredentials(
  opts?: SyncNativePushOptions,
): Promise<SyncNativePushResult> {
  try {
    if (!isNativeCapacitor()) {
      return {
        ok: false,
        isNative: false,
        skipped: true,
        code: 'WEB_FALLBACK',
        reason: 'not_native',
        message: '当前为 Web 浏览器环境，无需同步 Android 原生保活凭据。',
      };
    }
    if (!hasCompanionPushPlugin()) {
      return {
        ok: false,
        isNative: true,
        skipped: true,
        code: 'PLUGIN_NOT_INSTALLED',
        reason: 'plugin_unavailable',
        message: '原生 CompanionPush 插件未安装，无法同步后台保活凭据。',
      };
    }

    const rawUrl = opts?.serverUrl !== undefined ? opts.serverUrl.trim() : getApiBase().trim();
    if (!rawUrl) {
      return {
        ok: false,
        isNative: true,
        skipped: true,
        code: 'MISSING_SERVER_URL',
        reason: 'invalid_server_url',
        message: '缺少服务端地址，未同步至原生保活服务。',
      };
    }
    const urlCheck = normalizeServerUrl(rawUrl);
    if (!urlCheck.ok) {
      return {
        ok: false,
        isNative: true,
        skipped: true,
        code: 'INVALID_SERVER_URL',
        reason: 'invalid_server_url',
        message: urlCheck.error,
      };
    }

    const rawToken = (opts?.token !== undefined ? opts.token : getStoredToken() ?? '').trim();
    if (!rawToken) {
      return {
        ok: false,
        isNative: true,
        skipped: true,
        code: 'MISSING_TOKEN',
        reason: 'invalid_token',
        message: '缺少设备认证令牌，未同步至原生保活服务。',
      };
    }
    if (!isValidBase64UrlToken(rawToken)) {
      return {
        ok: false,
        isNative: true,
        skipped: true,
        code: 'INVALID_TOKEN_SHAPE',
        reason: 'invalid_token',
        message: '设备令牌格式不符合 base64url 规范，未同步至原生保活服务。',
      };
    }

    const fingerprint = buildNativeCredentialFingerprint(urlCheck.url, rawToken);
    const force = opts?.force === true;
    const onlyIfRunningOrError = !force && opts?.onlyIfRunningOrError !== false;

    if (!onlyIfRunningOrError) {
      const res = await startService(urlCheck.url, rawToken);
      if (res.ok && fingerprint) {
        lastAutoSyncedFingerprint = fingerprint;
      }
      return {
        ...res,
        skipped: false,
        reason: force ? 'forced' : 'explicit_sync',
      };
    }

    if (fingerprint && inflightAutoSync && inflightAutoSync.fingerprint === fingerprint) {
      return await inflightAutoSync.promise;
    }

    const runAutoSync = async (): Promise<SyncNativePushResult> => {
      const status = await getKeepAliveStatus();
      const decision = shouldAutoSyncNativePush(status, {
        serverUrl: urlCheck.url,
        token: rawToken,
        lastSyncedFingerprint: lastAutoSyncedFingerprint,
      });
      if (!decision.shouldSync) {
        return {
          ok: true,
          isNative: true,
          skipped: true,
          reason: decision.reason,
          message: '原生保活服务当前无需重复同步凭据',
        };
      }
      const res = await startService(urlCheck.url, rawToken);
      if (res.ok && decision.fingerprint) {
        lastAutoSyncedFingerprint = decision.fingerprint;
      }
      return {
        ...res,
        skipped: false,
        reason: decision.reason,
      };
    };

    const promise = runAutoSync().finally(() => {
      if (inflightAutoSync?.promise === promise) {
        inflightAutoSync = null;
      }
    });
    if (fingerprint) {
      inflightAutoSync = { fingerprint, promise };
    }
    return await promise;
  } catch (err) {
    return {
      ok: false,
      isNative: isNativeCapacitor(),
      skipped: false,
      code: 'NATIVE_SYNC_ERROR',
      reason: 'unexpected_error',
      message: err instanceof Error ? err.message : '同步原生保活凭据失败',
    };
  }
}

/** Prompt runtime `POST_NOTIFICATIONS` permission on Android 13–16 (API 33–36). */
export async function requestNotificationPermission(): Promise<NativeActionResult> {
  return runNativeAction('requestNotificationPermission', undefined, {
    webFallback: '当前为 Web 浏览器环境，请在 Android APK 内授权通知权限。',
    pluginMissing: '原生 CompanionPush 插件未安装。',
    defaultSuccess: '已发起通知权限授权请求',
    defaultFailure: '申请通知权限失败',
    failureCode: 'PERMISSION_DENIED',
  });
}

/** Open Android system App Notification Settings (`ACTION_APP_NOTIFICATION_SETTINGS`). */
export async function openNotificationSettings(): Promise<NativeActionResult> {
  return runNativeAction('openNotificationSettings', undefined, {
    webFallback: '当前为 Web 浏览器环境，请安装并在 Android 手机系统设置中开启应用通知权限。',
    pluginMissing: '原生 CompanionPush 插件未安装，无法跳转系统通知设置。',
    defaultSuccess: '已跳转系统通知设置',
    defaultFailure: '打开系统通知设置失败',
    failureCode: 'SETTINGS_OPEN_FAILED',
  });
}

/** Open Android Battery Optimization Exemption screen. */
export async function openBatteryOptimizationSettings(): Promise<NativeActionResult> {
  return runNativeAction('openBatteryOptimizationSettings', undefined, {
    webFallback: '当前为 Web 浏览器环境，请安装并在 Android 手机电池设置中允许后台高耗电 / 忽略电池优化。',
    pluginMissing: '原生 CompanionPush 插件未安装，无法跳转系统电池优化设置。',
    defaultSuccess: '已跳转电池优化设置',
    defaultFailure: '打开系统电池优化设置失败',
    failureCode: 'SETTINGS_OPEN_FAILED',
  });
}

/** Open Android App Info / Details page (`ACTION_APPLICATION_DETAILS_SETTINGS`). */
export async function openAppDetailsSettings(): Promise<NativeActionResult> {
  return runNativeAction('openAppDetailsSettings', undefined, {
    webFallback: '当前为 Web 浏览器环境，请在 vivo 手机「设置 → 应用与权限」中按下方指引操作。',
    pluginMissing: '原生 CompanionPush 插件未安装，无法跳转应用详情页。',
    defaultSuccess: '已跳转应用详情设置',
    defaultFailure: '打开应用详情设置失败',
    failureCode: 'SETTINGS_OPEN_FAILED',
  });
}

/**
 * Parse a Deep Link URL or path into a safe in-app route (primarily `/phone/{charId}`).
 *
 * Supported formats:
 * - `rptown://phone/{charId}` / `rptown://app/phone/{charId}`
 * - `https://<host>/phone/{charId}` / `http://<host>/phone/{charId}`
 * - `/phone/{charId}`, `/phone/group`, `/room/{roomId}`, `/keep-alive`
 * - `/schedule` and `rptown://schedule` with optional allowlisted `tab` and `char`
 */
export function parseDeepLinkPath(rawUrlOrPath: string): string | null {
  const trimmed = rawUrlOrPath.trim();
  if (!trimmed) return null;

  let pathname = '';
  let search = '';
  if (trimmed.startsWith('/')) {
    if (trimmed.startsWith('//')) return null; // reject protocol-relative URLs
    const withoutHash = trimmed.split('#', 1)[0];
    pathname = withoutHash.split('?', 1)[0];
    search = withoutHash.slice(pathname.length);
  } else {
    try {
      const parsed = new URL(trimmed);
      search = parsed.search;
      const protocol = parsed.protocol.toLowerCase();
      if (protocol === 'rptown:') {
        const host = parsed.hostname.replace(/^\/+|\/+$/g, '');
        const rest = parsed.pathname.replace(/^\/+/, '');
        if (['phone', 'room', 'keep-alive', 'town', 'schedule'].includes(host)) {
          pathname = rest ? `/${host}/${rest}` : `/${host}`;
        } else {
          pathname = rest ? `/${rest}` : '';
        }
      } else if (protocol === 'https:' || protocol === 'http:') {
        pathname = parsed.pathname;
      } else {
        return null;
      }
    } catch {
      return null;
    }
  }

  const normalized = pathname.replace(/\/{2,}/g, '/').replace(/\/+$/, '') || '/';
  const segments = normalized.split('/').filter(Boolean);
  if (segments.some((seg) => seg === '.' || seg === '..')) return null;

  if (segments[0] === 'phone') {
    if (segments.length === 1) return '/phone';
    return segments.length === 2 && segments[1].length > 0 ? `/phone/${segments[1]}` : null;
  }
  if (segments[0] === 'room' && segments.length === 2 && segments[1].length > 0) {
    return `/room/${segments[1]}`;
  }
  if (segments[0] === 'keep-alive' && segments.length === 1) {
    return '/keep-alive';
  }
  if (segments[0] === 'schedule' && segments.length === 1) {
    return normalizeScheduleDeepLink(search);
  }
  return null;
}

export function extractPhoneCharId(rawUrlOrPath: string): string | null {
  const path = parseDeepLinkPath(rawUrlOrPath);
  if (!path || !path.startsWith('/phone/')) return null;
  const segment = path.slice('/phone/'.length);
  if (!segment) return null;
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

function extractRawDeepLinkFromPayload(data: Record<string, unknown> | undefined): string | null {
  if (!data) return null;
  const direct = asOptionalString(data.url) ?? asOptionalString(data.path);
  if (direct) return direct;
  const charId = asOptionalString(data.characterId ?? data.character_id);
  return charId ? `/phone/${encodeURIComponent(charId)}` : null;
}

const DEFAULT_ROOT_PATHS: readonly string[] = ['/', '/town'];
const DEFAULT_EXIT_WINDOW_MS = 2000;
const DEFAULT_EXIT_HINT_MESSAGE = '再按一次返回退出潮汐小镇';
const BACK_EXIT_TOAST_ID = 'rptown-native-back-exit-toast';

function normalizeComparablePath(pathname: string): string {
  const raw = (pathname || '/').split(/[?#]/, 1)[0] || '/';
  let decoded = raw;
  try {
    decoded = decodeURIComponent(raw);
  } catch {
    decoded = raw;
  }
  const collapsed = decoded.replace(/\/{2,}/g, '/').replace(/\/+$/, '');
  return collapsed || '/';
}

function isSameRoutePath(currentPathname: string, targetPath: string): boolean {
  const currentNorm = normalizeComparablePath(currentPathname);
  const targetNorm = normalizeComparablePath(targetPath);
  if (currentNorm === targetNorm) return true;
  if (
    (currentNorm === '/keepalive' && targetNorm === '/keep-alive') ||
    (currentNorm === '/keep-alive' && targetNorm === '/keepalive')
  ) {
    return true;
  }
  return false;
}

function isRootRoutePath(pathname: string, rootPaths: readonly string[]): boolean {
  const currentNorm = normalizeComparablePath(pathname);
  for (const root of rootPaths) {
    if (normalizeComparablePath(root) === currentNorm) return true;
  }
  return false;
}

function safeQueryDialogs(selector: string): Element[] {
  if (typeof document === 'undefined' || typeof document.querySelectorAll !== 'function') {
    return [];
  }
  try {
    return Array.from(document.querySelectorAll(selector));
  } catch {
    return [];
  }
}

/**
 * Close the topmost open native `<dialog open>` element if any.
 * Returns true when an open dialog existed and handled/consumed the back press.
 */
function closeTopOpenDialog(): boolean {
  const modalDialogs = safeQueryDialogs('dialog:modal');
  const candidates = modalDialogs.length > 0 ? modalDialogs : safeQueryDialogs('dialog[open]');
  if (candidates.length === 0) return false;

  const top = candidates[candidates.length - 1] as HTMLDialogElement & {
    requestClose?: (returnValue?: string) => void;
  };
  // Respect non-dismissible busy modals (e.g. ConfirmDialog with closedby="none"):
  // consume the back press so the underlying route cannot navigate behind the dialog.
  if (top.getAttribute('closedby') === 'none') {
    return true;
  }
  try {
    if (typeof top.requestClose === 'function') {
      top.requestClose('');
      return true;
    }
  } catch {
    // fallback to cancel event + close()
  }
  try {
    if (typeof Event === 'function' && typeof top.dispatchEvent === 'function') {
      const cancelEvent = new Event('cancel', { cancelable: true });
      if (!top.dispatchEvent(cancelEvent)) {
        return true;
      }
    }
    if (typeof top.close === 'function') {
      top.close('');
    } else {
      top.removeAttribute('open');
    }
    return true;
  } catch {
    return false;
  }
}

let backExitToastTimer: ReturnType<typeof setTimeout> | null = null;

function dismissBackExitToast(): void {
  if (backExitToastTimer !== null) {
    clearTimeout(backExitToastTimer);
    backExitToastTimer = null;
  }
  if (typeof document === 'undefined') return;
  const existing = document.getElementById(BACK_EXIT_TOAST_ID);
  if (existing && existing.parentNode) {
    existing.parentNode.removeChild(existing);
  }
}

function showBackExitToast(message: string, durationMs: number): void {
  if (typeof document === 'undefined' || !document.body) return;
  dismissBackExitToast();

  const el = document.createElement('div');
  el.id = BACK_EXIT_TOAST_ID;
  el.setAttribute('data-testid', 'native-back-exit-toast');
  el.setAttribute('role', 'status');
  el.setAttribute('aria-live', 'polite');
  el.textContent = message;
  Object.assign(el.style, {
    position: 'fixed',
    left: '50%',
    bottom: 'calc(env(safe-area-inset-bottom, 0px) + 76px)',
    transform: 'translateX(-50%)',
    zIndex: '9999',
    padding: '10px 18px',
    borderRadius: '9999px',
    backgroundColor: 'rgba(44, 37, 32, 0.92)',
    color: '#FAF7F2',
    fontSize: '13px',
    fontWeight: '500',
    lineHeight: '1.3',
    letterSpacing: '0.01em',
    boxShadow: '0 8px 24px rgba(44, 37, 32, 0.22)',
    pointerEvents: 'none',
    whiteSpace: 'nowrap',
    maxWidth: 'calc(100vw - 32px)',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    textAlign: 'center',
  });
  document.body.appendChild(el);

  const safeDuration = Number.isFinite(durationMs) && durationMs > 0 ? durationMs : DEFAULT_EXIT_WINDOW_MS;
  backExitToastTimer = setTimeout(() => {
    backExitToastTimer = null;
    if (el.parentNode) {
      el.parentNode.removeChild(el);
    }
  }, safeDuration);
}

function exitNativeApp(): void {
  const cap = getCapacitorGlobal();
  if (!cap) return;
  const appPlugin = cap.Plugins?.App;
  try {
    if (appPlugin && typeof appPlugin.exitApp === 'function') {
      void Promise.resolve((appPlugin.exitApp as () => Promise<void> | void).call(appPlugin)).catch(
        () => {},
      );
      return;
    }
    if (typeof cap.nativePromise === 'function') {
      void cap.nativePromise('App', 'exitApp').catch(() => {});
    }
  } catch {
    // ignore exitApp invocation errors
  }
}

interface BackButtonRegistryEntry {
  id: symbol;
  options: NativeBackButtonOptions;
  lastExitPromptAt: number;
}

const backButtonRegistry: BackButtonRegistryEntry[] = [];
let nativeBackHandle: PluginListenerHandle | null = null;
let nativeBackListenerEpoch = 0;

function handleNativeBackButtonEvent(data: Record<string, unknown> | undefined): void {
  const active = backButtonRegistry[backButtonRegistry.length - 1];
  if (!active || typeof window === 'undefined') return;

  if (closeTopOpenDialog()) {
    active.lastExitPromptAt = 0;
    dismissBackExitToast();
    return;
  }

  const rootPaths =
    active.options.rootPaths && active.options.rootPaths.length > 0
      ? active.options.rootPaths
      : DEFAULT_ROOT_PATHS;
  const exitWindowMs =
    typeof active.options.exitWindowMs === 'number' &&
    Number.isFinite(active.options.exitWindowMs) &&
    active.options.exitWindowMs > 0
      ? active.options.exitWindowMs
      : DEFAULT_EXIT_WINDOW_MS;
  const exitHintMessage = active.options.exitHintMessage?.trim() || DEFAULT_EXIT_HINT_MESSAGE;

  const canGoBack =
    typeof data?.canGoBack === 'boolean' ? data.canGoBack : window.history.length > 1;
  const currentPathname = window.location?.pathname ?? '/';

  if (canGoBack && !isRootRoutePath(currentPathname, rootPaths)) {
    active.lastExitPromptAt = 0;
    dismissBackExitToast();
    window.history.back();
    return;
  }

  const now = Date.now();
  if (active.lastExitPromptAt > 0 && now - active.lastExitPromptAt <= exitWindowMs) {
    active.lastExitPromptAt = 0;
    dismissBackExitToast();
    if (active.options.onExitApp) {
      void Promise.resolve(active.options.onExitApp()).catch(() => {});
    } else {
      exitNativeApp();
    }
    return;
  }

  active.lastExitPromptAt = now;
  if (active.options.onExitHint) {
    active.options.onExitHint(exitHintMessage);
  } else {
    showBackExitToast(exitHintMessage, exitWindowMs);
  }
}

function attachSharedNativeBackListener(): void {
  const cap = getCapacitorGlobal();
  if (!cap || !isNativeCapacitor()) return;
  const appPlugin = cap.Plugins?.App;
  if (!appPlugin || typeof appPlugin.addListener !== 'function') return;

  const myEpoch = ++nativeBackListenerEpoch;
  try {
    Promise.resolve(appPlugin.addListener('backButton', handleNativeBackButtonEvent))
      .then((handle) => {
        if (!handle || typeof handle.remove !== 'function') return;
        if (myEpoch !== nativeBackListenerEpoch || backButtonRegistry.length === 0) {
          void Promise.resolve(handle.remove()).catch(() => {});
          return;
        }
        nativeBackHandle = handle;
      })
      .catch(() => {});
  } catch {
    // ignore listener attach errors
  }
}

function detachSharedNativeBackListener(): void {
  nativeBackListenerEpoch++;
  const handle = nativeBackHandle;
  nativeBackHandle = null;
  if (handle) {
    try {
      void Promise.resolve(handle.remove()).catch(() => {});
    } catch {
      // ignore remove errors
    }
  }
  dismissBackExitToast();
}

/**
 * Intercept Android 16 predictive back gesture via `@capacitor/app` `backButton`:
 * 1. If a native `<dialog open>` is visible, close the topmost dialog first.
 * 2. Else if `canGoBack` and current route is not a root (`/` or `/town`), call `window.history.back()`.
 * 3. Else require a double back press within 2 seconds (with a lightweight toast hint) before calling `App.exitApp()`.
 *
 * Uses a shared single native listener registry so mounting via both `registerDeepLinkListener`
 * and an explicit caller never triggers duplicate handlers.
 */
export function registerNativeBackButtonHandler(
  options: NativeBackButtonOptions = {},
): () => void {
  if (typeof window === 'undefined' || !isNativeCapacitor()) return () => {};
  const appPlugin = getCapacitorGlobal()?.Plugins?.App;
  if (!appPlugin || typeof appPlugin.addListener !== 'function') return () => {};

  const entry: BackButtonRegistryEntry = {
    id: Symbol('native-back-button'),
    options,
    lastExitPromptAt: 0,
  };
  const wasEmpty = backButtonRegistry.length === 0;
  backButtonRegistry.push(entry);
  if (wasEmpty) {
    attachSharedNativeBackListener();
  }

  let disposed = false;
  return () => {
    if (disposed) return;
    disposed = true;
    const idx = backButtonRegistry.findIndex((item) => item.id === entry.id);
    if (idx >= 0) {
      backButtonRegistry.splice(idx, 1);
    }
    if (backButtonRegistry.length === 0) {
      detachSharedNativeBackListener();
    }
  };
}

/**
 * Subscribe to supported Deep Link open events from:
 * 1. `@capacitor/app` (`appUrlOpen` + cold-start `getLaunchUrl`)
 * 2. Native `CompanionPush` (`deepLink` + cold-start `getPendingDeepLink` / `getLaunchDeepLink`)
 * 3. DOM custom event `rptown:deeplink` (Web / E2E verification)
 *
 * Also automatically mounts `registerNativeBackButtonHandler()` on Capacitor native platforms
 * (deduplicated via shared registry) and dispatches `rptown:deeplink-refresh` when a deep link
 * targets the route already active in the SPA.
 */
export function registerDeepLinkListener(
  onNavigate: (target: DeepLinkTarget) => void,
): () => void {
  if (typeof window === 'undefined') return () => {};

  let disposed = false;
  let lastPath = '';
  let lastTs = 0;
  const handles: PluginListenerHandle[] = [];
  const unregisterBackButton = registerNativeBackButtonHandler();

  const emitIfValid = (rawInput: string | null | undefined, source: DeepLinkTarget['source']) => {
    if (disposed || !rawInput) return;
    const path = parseDeepLinkPath(rawInput);
    if (!path) return;
    const now = Date.now();
    if (path === lastPath && now - lastTs < 800) return;
    lastPath = path;
    lastTs = now;

    const target: DeepLinkTarget = {
      path,
      charId: extractPhoneCharId(path),
      rawUrl: rawInput,
      source,
    };
    const isSamePath = isSameRoutePath(window.location?.pathname ?? '', path);
    onNavigate(target);

    if (isSamePath && typeof window.dispatchEvent === 'function') {
      try {
        if (typeof CustomEvent === 'function') {
          window.dispatchEvent(
            new CustomEvent(DEEP_LINK_REFRESH_EVENT_NAME, {
              detail: {
                path: target.path,
                charId: target.charId,
                rawUrl: target.rawUrl,
                source: target.source,
              },
            }),
          );
        }
      } catch {
        // ignore event dispatch errors
      }
    }
  };

  const trackHandle = (
    maybePromise: Promise<PluginListenerHandle> | PluginListenerHandle | undefined,
  ) => {
    if (!maybePromise) return;
    Promise.resolve(maybePromise)
      .then((handle) => {
        if (!handle || typeof handle.remove !== 'function') return;
        if (disposed) {
          void Promise.resolve(handle.remove()).catch(() => {});
        } else {
          handles.push(handle);
        }
      })
      .catch(() => {});
  };

  const cap = getCapacitorGlobal();
  if (cap && isNativeCapacitor()) {
    const appPlugin = cap.Plugins?.App;
    if (appPlugin && typeof appPlugin.addListener === 'function') {
      try {
        trackHandle(
          appPlugin.addListener('appUrlOpen', (data) =>
            emitIfValid(asOptionalString(data?.url), 'capacitor_app'),
          ),
        );
      } catch {
        // ignore
      }
      if (typeof appPlugin.getLaunchUrl === 'function') {
        void Promise.resolve(
          (appPlugin.getLaunchUrl as () => Promise<Record<string, unknown>> | Record<string, unknown>)(),
        )
          .then((res) => emitIfValid(asOptionalString(res?.url), 'launch_url'))
          .catch(() => {});
      }
    }

    const pushProxy = getCompanionPushProxy();
    if (pushProxy && typeof pushProxy.addListener === 'function') {
      try {
        trackHandle(
          pushProxy.addListener('deepLink', (data) =>
            emitIfValid(extractRawDeepLinkFromPayload(data), 'companion_push'),
          ),
        );
      } catch {
        // ignore
      }
    }
    if (hasCompanionPushPlugin()) {
      void invokeCompanionPush<Record<string, unknown>>('getPendingDeepLink')
        .catch((err) => {
          if (err instanceof Error && err.message.startsWith('NATIVE_METHOD_UNAVAILABLE:')) {
            return invokeCompanionPush<Record<string, unknown>>('getLaunchDeepLink');
          }
          throw err;
        })
        .then((res) => emitIfValid(extractRawDeepLinkFromPayload(res), 'launch_url'))
        .catch(() => {});
    }
  }

  const onDomEvent = (event: Event) => {
    const detail = (event as CustomEvent<Record<string, unknown>>).detail;
    emitIfValid(extractRawDeepLinkFromPayload(detail), 'web_event');
  };
  window.addEventListener(DEEP_LINK_EVENT_NAME, onDomEvent);

  return () => {
    disposed = true;
    unregisterBackButton();
    window.removeEventListener(DEEP_LINK_EVENT_NAME, onDomEvent);
    for (const handle of handles.splice(0)) {
      try {
        void Promise.resolve(handle.remove()).catch(() => {});
      } catch {
        // ignore
      }
    }
  };
}

/**
 * Subscribe to foreground/resume events so `KeepAliveHealthPage` auto-refreshes
 * real Android permissions when returning from System Settings.
 */
export function registerAppResumeListener(onResume: () => void): () => void {
  if (typeof window === 'undefined') return () => {};

  let disposed = false;
  const handles: PluginListenerHandle[] = [];

  const handleVisibility = () => {
    if (!disposed && typeof document !== 'undefined' && document.visibilityState === 'visible') {
      onResume();
    }
  };
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', handleVisibility);
  }

  const appPlugin = getCapacitorGlobal()?.Plugins?.App;
  if (isNativeCapacitor() && appPlugin && typeof appPlugin.addListener === 'function') {
    try {
      Promise.resolve(
        appPlugin.addListener('appStateChange', (state) => {
          if (!disposed && state?.isActive === true) onResume();
        }),
      )
        .then((handle) => {
          if (!handle || typeof handle.remove !== 'function') return;
          if (disposed) {
            void Promise.resolve(handle.remove()).catch(() => {});
          } else {
            handles.push(handle);
          }
        })
        .catch(() => {});
    } catch {
      // ignore
    }
  }

  return () => {
    disposed = true;
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', handleVisibility);
    }
    for (const handle of handles.splice(0)) {
      try {
        void Promise.resolve(handle.remove()).catch(() => {});
      } catch {
        // ignore
      }
    }
  };
}

/** Subscribe to real-time `statusChanged` events pushed by native `CompanionPush`. */
export function registerKeepAliveStatusListener(
  onStatus: (status: KeepAliveStatus) => void,
): () => void {
  if (!isNativeCapacitor()) return () => {};
  const proxy = getCompanionPushProxy();
  if (!proxy || typeof proxy.addListener !== 'function') return () => {};

  let disposed = false;
  const platform = getCapacitorPlatform();
  let activeHandle: PluginListenerHandle | null = null;

  try {
    Promise.resolve(
      proxy.addListener('statusChanged', (data) => {
        if (!disposed && data && typeof data === 'object') {
          onStatus(normalizeNativeStatus(data, platform));
        }
      }),
    )
      .then((handle) => {
        if (!handle || typeof handle.remove !== 'function') return;
        if (disposed) {
          void Promise.resolve(handle.remove()).catch(() => {});
        } else {
          activeHandle = handle;
        }
      })
      .catch(() => {});
  } catch {
    // ignore
  }

  return () => {
    disposed = true;
    if (activeHandle) {
      const h = activeHandle;
      activeHandle = null;
      try {
        void Promise.resolve(h.remove()).catch(() => {});
      } catch {
        // ignore
      }
    }
  };
}

function trackInflight(delta: 1 | -1): void {
  if (typeof window === 'undefined') return;
  if (delta === 1) {
    window.__RP_INFLIGHT_FETCHES__ = (window.__RP_INFLIGHT_FETCHES__ ?? 0) + 1;
    window.__RP_TOTAL_FETCHES__ = (window.__RP_TOTAL_FETCHES__ ?? 0) + 1;
  } else {
    window.__RP_INFLIGHT_FETCHES__ = Math.max(0, (window.__RP_INFLIGHT_FETCHES__ ?? 1) - 1);
  }
}

/** Probe `GET <serverUrl>/api/health` (public) to verify server reachability. */
export async function probeServerHealth(candidateUrl?: string): Promise<ServerHealthResult> {
  const rawBase = candidateUrl !== undefined ? candidateUrl.trim() : getApiBase();
  let targetUrl = '/api/health';
  if (rawBase) {
    const checked = normalizeServerUrl(rawBase);
    if (!checked.ok) return { ok: false, latencyMs: 0, error: checked.error };
    targetUrl = `${checked.url}/api/health`;
  } else if (isNativeCapacitor()) {
    return {
      ok: false,
      latencyMs: 0,
      error: '请先填写并保存你的服务端地址',
    };
  }

  const controller = new AbortController();
  const timer =
    typeof window !== 'undefined' ? window.setTimeout(() => controller.abort(), 6000) : null;
  const startedAt = Date.now();
  trackInflight(1);
  try {
    const res = await fetch(targetUrl, {
      method: 'GET',
      cache: 'no-store',
      signal: controller.signal,
    });
    const latencyMs = Date.now() - startedAt;
    let body: Record<string, unknown> = {};
    try {
      body = (await res.json()) as Record<string, unknown>;
    } catch {
      body = {};
    }
    if (!res.ok) {
      return { ok: false, status: res.status, latencyMs, error: `服务返回 HTTP ${res.status}` };
    }
    return {
      ok: body.status === 'ok' || res.ok,
      status: res.status,
      version: asOptionalString(body.version) ?? undefined,
      db: asOptionalString(body.db) ?? undefined,
      latencyMs,
    };
  } catch (err) {
    const latencyMs = Date.now() - startedAt;
    const isAbort = err instanceof DOMException && err.name === 'AbortError';
    return {
      ok: false,
      latencyMs,
      error: isAbort
        ? '连接超时（6 秒未响应），请核对地址、Tailscale 或端口映射'
        : err instanceof Error
          ? err.message
          : '无法连接到服务端',
    };
  } finally {
    if (timer !== null && typeof window !== 'undefined') window.clearTimeout(timer);
    trackInflight(-1);
  }
}

/**
 * Issue a dedicated `android_apk` base64url Bearer token via `POST /api/auth/login`
 * so the native Kotlin OkHttp WebSocket can authenticate independently of WebView cookies.
 */
export async function issueAndroidDeviceToken(
  password: string,
  candidateServerUrl?: string,
): Promise<DeviceTokenIssueResult> {
  if (!password) {
    return { ok: false, code: 'EMPTY_PASSWORD', message: '请输入小镇访问密码以签发设备令牌' };
  }

  const rawBase = candidateServerUrl !== undefined ? candidateServerUrl.trim() : getApiBase();
  let endpoint = '/api/auth/login';
  if (rawBase) {
    const checked = normalizeServerUrl(rawBase);
    if (!checked.ok) return { ok: false, code: 'INVALID_SERVER_URL', message: checked.error };
    endpoint = `${checked.url}/api/auth/login`;
  } else if (isNativeCapacitor()) {
    return {
      ok: false,
      code: 'MISSING_API_BASE',
      message: '请先填写并保存你的服务端地址',
    };
  }

  trackInflight(1);
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        password,
        device_name: isNativeCapacitor() ? 'Android 16 APK' : 'Android Device Token',
        device_type: 'android_apk',
        issue_token: true,
      }),
    });

    let payload: Record<string, unknown> = {};
    try {
      payload = (await res.json()) as Record<string, unknown>;
    } catch {
      payload = {};
    }

    if (!res.ok) {
      const errObj =
        payload.error && typeof payload.error === 'object'
          ? (payload.error as Record<string, unknown>)
          : null;
      return {
        ok: false,
        code: asOptionalString(errObj?.code) ?? `HTTP_${res.status}`,
        message: asOptionalString(errObj?.message) ?? `签发令牌失败（HTTP ${res.status}）`,
      };
    }

    const token = asOptionalString(payload.token);
    if (!token || !isValidBase64UrlToken(token)) {
      return {
        ok: false,
        code: 'INVALID_TOKEN_SHAPE',
        message: '服务端未返回符合 base64url 规范的设备令牌',
      };
    }

    if (rawBase) {
      const checked = normalizeServerUrl(rawBase);
      if (checked.ok) setApiBase(checked.url);
    }
    setStoredToken(token);

    return {
      ok: true,
      token,
      tokenHint: maskTokenTail(token) ?? '••••',
      expiresAt: asOptionalString(payload.expires_at) ?? '',
    };
  } catch (err) {
    return {
      ok: false,
      code: 'NETWORK_ERROR',
      message: err instanceof Error ? err.message : '网络请求失败，无法签发设备令牌',
    };
  } finally {
    trackInflight(-1);
  }
}

export {
  getApiBase,
  setApiBase,
  getStoredToken,
  isNativeAuthError,
  buildNativeCredentialFingerprint,
  shouldAutoSyncNativePush,
};
