/**
 * Pure, DOM/Capacitor-free decision helpers for synchronizing WebView credentials
 * (`serverUrl` + `android_apk` base64url Bearer token) into Android native
 * `CompanionPushService` (`PushConfigStore`).
 *
 * Kept strictly side-effect-free so `node --test` can execute full unit coverage
 * directly without browser or Capacitor mocks.
 */

export interface NativePushStatusSnapshot {
  isNative: boolean;
  pluginAvailable: boolean;
  serviceRunning: boolean;
  wsState: string;
  serverUrl: string | null;
  lastError: string | null;
}

export interface NativePushSyncContext {
  serverUrl: string;
  token: string;
  lastSyncedFingerprint: string | null;
}

export interface NativePushSyncDecision {
  shouldSync: boolean;
  reason: string;
  fingerprint: string;
}

const PURE_HEX_RE = /^[0-9a-fA-F]{32,}$/;
const BASE64URL_TOKEN_RE = /^[A-Za-z0-9_-]{16,}$/;

// Match HTTP 401/403 or WS 4401 without falsely matching port numbers (e.g. :8401) or longer IDs.
const AUTH_STATUS_CODE_RE = /(?:^|[^\d])(?:401|403|4401)(?:$|[^\d])/;
const AUTH_TEXT_RE =
  /认证失败|认证已失效|认证失效|鉴权失败|未授权|无权限|拒绝访问|\bunauthorized\b|\bforbidden\b|\bauth(?:entication|orization)?[\s_-]*(?:failed|error|invalid|expired)\b|\binvalid[\s_-]*token\b|\bexpired[\s_-]*token\b|\btoken[\s_-]*(?:invalid|expired|revoked)\b/i;
const AUTH_TOKEN_ZH_RE =
  /令牌(?:[^，。；\n]{0,8})?(?:失效|无效|过期|错误|不合法|未通过|被吊销|已吊销|拒)|(?:失效|无效|过期|错误)的?(?:[^，。；\n]{0,6})?令牌/;

/**
 * Normalize an http(s) server base URL to a canonical origin+path without trailing slashes.
 * Returns `null` when empty, malformed, or using a non-http(s) protocol.
 */
export function normalizePushServerUrl(rawUrl: string | null | undefined): string | null {
  if (typeof rawUrl !== 'string') return null;
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null;
    }
    if (!parsed.hostname) {
      return null;
    }
    const cleanPath = parsed.pathname.replace(/\/+$/, '');
    return `${parsed.protocol}//${parsed.host}${cleanPath === '/' ? '' : cleanPath}`;
  } catch {
    return null;
  }
}

/** Validate that a candidate token conforms to the server's base64url device-token shape. */
export function isValidPushToken(token: string | null | undefined): boolean {
  if (typeof token !== 'string') return false;
  const trimmed = token.trim();
  if (!trimmed || PURE_HEX_RE.test(trimmed)) return false;
  return BASE64URL_TOKEN_RE.test(trimmed);
}

/**
 * Detect whether a native `CompanionPushService` `lastError` string indicates
 * authentication/authorization failure (HTTP 401/403, WS 4401, revoked/expired token).
 * Ordinary network disconnects, timeouts, 5xx errors, or empty values return `false`.
 */
export function isNativeAuthError(lastError: string | null | undefined): boolean {
  if (typeof lastError !== 'string') return false;
  const trimmed = lastError.trim();
  if (!trimmed) return false;
  return (
    AUTH_STATUS_CODE_RE.test(trimmed) ||
    AUTH_TEXT_RE.test(trimmed) ||
    AUTH_TOKEN_ZH_RE.test(trimmed)
  );
}

function fnv1a32Hex(input: string, seed: number): string {
  let hash = seed >>> 0;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, '0');
}

/**
 * Build a deterministic, non-reversible deduplication fingerprint from the normalized
 * server URL, token length, safe tail hint, and dual 32-bit FNV-1a hashes.
 *
 * Security invariant: never embeds the full plaintext token.
 */
export function buildNativeCredentialFingerprint(serverUrl: string, token: string): string {
  const normalizedUrl =
    normalizePushServerUrl(serverUrl) ?? serverUrl.trim().replace(/\/+$/, '');
  const trimmedToken = token.trim();
  if (!normalizedUrl || !trimmedToken) return '';

  const h1 = fnv1a32Hex(`url:${normalizedUrl}\0tok:${trimmedToken}`, 0x811c9dc5);
  const h2 = fnv1a32Hex(
    `tok:${trimmedToken}\0len:${trimmedToken.length}\0url:${normalizedUrl}`,
    0x9e3779b1,
  );
  // Only expose a 4-char tail hint when the token is long enough that a tail never equals the token.
  const safeTail = trimmedToken.length >= 12 ? trimmedToken.slice(-4) : 'mask';
  return `v1|${normalizedUrl}|len:${trimmedToken.length}|tail:${safeTail}|h:${h1}${h2}`;
}

/**
 * Decide whether the WebView should automatically push its current `(serverUrl, token)`
 * into the native Android `CompanionPushService`.
 */
export function shouldAutoSyncNativePush(
  status: NativePushStatusSnapshot | null,
  ctx: NativePushSyncContext,
): NativePushSyncDecision {
  if (!status || !status.isNative) {
    return { shouldSync: false, reason: 'not_native', fingerprint: '' };
  }
  if (!status.pluginAvailable) {
    return { shouldSync: false, reason: 'plugin_unavailable', fingerprint: '' };
  }

  const normalizedUrl = normalizePushServerUrl(ctx.serverUrl);
  if (!normalizedUrl) {
    return { shouldSync: false, reason: 'invalid_server_url', fingerprint: '' };
  }

  const trimmedToken = typeof ctx.token === 'string' ? ctx.token.trim() : '';
  if (!isValidPushToken(trimmedToken)) {
    return { shouldSync: false, reason: 'invalid_token', fingerprint: '' };
  }

  const fingerprint = buildNativeCredentialFingerprint(normalizedUrl, trimmedToken);
  if (!fingerprint) {
    return { shouldSync: false, reason: 'empty_fingerprint', fingerprint: '' };
  }

  // Loop guard: once a credential pair has already been auto-synced, never re-push
  // the exact same fingerprint again (even if native is still reporting 403/reconnecting).
  if (ctx.lastSyncedFingerprint && fingerprint === ctx.lastSyncedFingerprint) {
    return { shouldSync: false, reason: 'already_synced', fingerprint };
  }

  // 1. Native is actively reporting an auth failure (403/401/WS 4401): self-heal immediately.
  if (isNativeAuthError(status.lastError)) {
    return { shouldSync: true, reason: 'native_auth_error', fingerprint };
  }

  // Respect an explicitly stopped foreground service when there is no auth error.
  if (!status.serviceRunning) {
    return { shouldSync: false, reason: 'service_stopped', fingerprint };
  }

  // 2. Service is running against a different server URL: hot-switch to the latest URL.
  const statusUrl =
    normalizePushServerUrl(status.serverUrl) ??
    (typeof status.serverUrl === 'string' ? status.serverUrl.trim().replace(/\/+$/, '') : '');
  if (statusUrl && statusUrl !== normalizedUrl) {
    return { shouldSync: true, reason: 'server_url_changed', fingerprint };
  }

  // 3. Service is running but WS is not connected: push latest credentials to recover.
  const normalizedWsState = typeof status.wsState === 'string' ? status.wsState.trim().toLowerCase() : '';
  if (normalizedWsState !== 'connected') {
    return { shouldSync: true, reason: 'ws_not_connected', fingerprint };
  }

  return { shouldSync: false, reason: 'already_healthy', fingerprint };
}
