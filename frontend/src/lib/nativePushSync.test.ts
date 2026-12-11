import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildNativeCredentialFingerprint,
  isNativeAuthError,
  isValidPushToken,
  normalizePushServerUrl,
  shouldAutoSyncNativePush,
  type NativePushStatusSnapshot,
} from './nativePushSync.ts';

const VALID_URL_A = 'https://town.example.com:8411';
const VALID_URL_B = 'http://198.51.100.20:8411';
const VALID_TOKEN_A = 'k7Xm9PqR2sT4vW6yZ8aB0cD1eF3gH5jK7lM9nP9ZZ9';
const VALID_TOKEN_B = 'r9Qp3LmN5tV7wX1yZ2bC4dE6fG8hJ0kL2mN4pQ9XY9';
// Same length and same trailing 4 chars as VALID_TOKEN_A, differing only in the middle.
const VALID_TOKEN_SAME_TAIL = 'k7Xm9PqR2sT4vW6yZ8aB9cD1eF3gH5jK7lM9nP9ZZ9';

function makeStatus(overrides: Partial<NativePushStatusSnapshot> = {}): NativePushStatusSnapshot {
  return {
    isNative: true,
    pluginAvailable: true,
    serviceRunning: true,
    wsState: 'connected',
    serverUrl: VALID_URL_A,
    lastError: null,
    ...overrides,
  };
}

test('isNativeAuthError recognizes 401/403/4401, Chinese auth errors, Unauthorized, and invalid/expired token errors', () => {
  const positiveCases = [
    '认证失败（HTTP 403），请重新签发设备令牌',
    '认证失败（HTTP 401），请重新签发设备令牌',
    '认证已失效（WS 4401），请重新签发设备令牌',
    'HTTP 403 Forbidden',
    '401 Unauthorized',
    'Unauthorized',
    'Forbidden',
    'status=403',
    '403',
    'authentication failed',
    'Invalid token provided',
    'token_expired',
    '设备令牌已失效，请重新登录',
    '令牌无效',
    '令牌已过期',
    '无效的设备令牌',
    '鉴权失败',
    '未授权访问',
  ];

  for (const msg of positiveCases) {
    assert.equal(isNativeAuthError(msg), true, `Expected auth error to match: ${msg}`);
  }
});

test('isNativeAuthError returns false for empty values, ordinary network disconnects, 5xx errors, and port numbers containing 401/403', () => {
  const negativeCases: Array<string | null | undefined> = [
    null,
    undefined,
    '',
    '   ',
    '网络已断开，等待网络恢复',
    '心跳超时未收到服务端 pong，正在重连',
    '心跳响应超时（15s），正在重连',
    '连接失败（HTTP 502）',
    '连接失败（HTTP 500）',
    '连接异常（SocketTimeoutException: timeout）',
    '连接异常（ConnectException: Failed to connect to /10.0.0.1:8401）',
    '连接异常（ConnectException: Failed to connect to /10.0.0.1:14032）',
    '启动前台服务失败（ForegroundServiceStartNotAllowedException）',
    '缺少有效服务端地址或设备令牌，请重新配置并启动',
    '连接已关闭（code=1006）',
  ];

  for (const msg of negativeCases) {
    assert.equal(
      isNativeAuthError(msg),
      false,
      `Expected non-auth error to be false: ${String(msg)}`,
    );
  }
});

test('buildNativeCredentialFingerprint normalizes URLs, distinguishes credentials, and never contains plaintext tokens', () => {
  const fpA1 = buildNativeCredentialFingerprint(VALID_URL_A, VALID_TOKEN_A);
  const fpA2 = buildNativeCredentialFingerprint(
    '  HTTPS://TOWN.EXAMPLE.COM:8411///  ',
    `  ${VALID_TOKEN_A}  `,
  );
  const fpSameTailDiffMiddle = buildNativeCredentialFingerprint(
    VALID_URL_A,
    VALID_TOKEN_SAME_TAIL,
  );
  const fpDifferentToken = buildNativeCredentialFingerprint(VALID_URL_A, VALID_TOKEN_B);
  const fpDifferentUrl = buildNativeCredentialFingerprint(VALID_URL_B, VALID_TOKEN_A);

  assert.ok(fpA1.length > 0);
  assert.equal(fpA1, fpA2, 'Equivalent URLs/whitespace must yield identical fingerprint');
  assert.notEqual(
    fpA1,
    fpSameTailDiffMiddle,
    'Tokens with identical length and tail must still produce distinct fingerprints',
  );
  assert.notEqual(fpA1, fpDifferentToken);
  assert.notEqual(fpA1, fpDifferentUrl);

  // Strict anti-leak invariant: never include full plaintext token (for long and short inputs alike)
  for (const sampleToken of [
    VALID_TOKEN_A,
    VALID_TOKEN_B,
    'ShortToken123456',
    'tiny1234',
    'abcd',
  ]) {
    const fp = buildNativeCredentialFingerprint(VALID_URL_A, sampleToken);
    assert.ok(fp.length > 0);
    assert.equal(
      fp.includes(sampleToken),
      false,
      `Fingerprint must never leak plaintext token (${sampleToken}): ${fp}`,
    );
  }

  // Empty inputs yield empty fingerprint
  assert.equal(buildNativeCredentialFingerprint('', VALID_TOKEN_A), '');
  assert.equal(buildNativeCredentialFingerprint(VALID_URL_A, ''), '');
  assert.equal(buildNativeCredentialFingerprint('   ', '   '), '');
});

test('normalizePushServerUrl and isValidPushToken enforce safe URL and base64url token shapes', () => {
  assert.equal(normalizePushServerUrl('https://town.example.com:8411///'), VALID_URL_A);
  assert.equal(normalizePushServerUrl('ftp://town.example.com'), null);
  assert.equal(normalizePushServerUrl('ws://town.example.com'), null);
  assert.equal(normalizePushServerUrl('not-a-url'), null);
  assert.equal(normalizePushServerUrl(''), null);

  assert.equal(isValidPushToken(VALID_TOKEN_A), true);
  assert.equal(isValidPushToken('short'), false);
  assert.equal(isValidPushToken('a'.repeat(64)), false, 'Pure hex strings must be rejected');
  assert.equal(isValidPushToken('invalid token with spaces 123456'), false);
});

test('shouldAutoSyncNativePush skips when non-native, plugin unavailable, null status, or invalid credentials', () => {
  const ctx = {
    serverUrl: VALID_URL_A,
    token: VALID_TOKEN_A,
    lastSyncedFingerprint: null,
  };

  assert.equal(shouldAutoSyncNativePush(null, ctx).shouldSync, false);
  assert.equal(
    shouldAutoSyncNativePush(makeStatus({ isNative: false }), ctx).shouldSync,
    false,
  );
  assert.equal(
    shouldAutoSyncNativePush(makeStatus({ pluginAvailable: false }), ctx).shouldSync,
    false,
  );
  assert.equal(
    shouldAutoSyncNativePush(
      makeStatus({ lastError: '认证失败（HTTP 403）' }),
      { ...ctx, serverUrl: 'ftp://bad.example.com' },
    ).shouldSync,
    false,
  );
  assert.equal(
    shouldAutoSyncNativePush(
      makeStatus({ lastError: '认证失败（HTTP 403）' }),
      { ...ctx, token: '' },
    ).shouldSync,
    false,
  );
  assert.equal(
    shouldAutoSyncNativePush(
      makeStatus({ lastError: '认证失败（HTTP 403）' }),
      { ...ctx, token: '0123456789abcdef0123456789abcdef' },
    ).shouldSync,
    false,
  );
});

test('shouldAutoSyncNativePush self-heals on HTTP 403 / 401 / WS 4401 auth errors', () => {
  const expectedFp = buildNativeCredentialFingerprint(VALID_URL_A, VALID_TOKEN_A);

  const runningAuthErr = shouldAutoSyncNativePush(
    makeStatus({
      serviceRunning: true,
      wsState: 'reconnecting',
      lastError: '认证失败（HTTP 403），请重新签发设备令牌',
    }),
    {
      serverUrl: VALID_URL_A,
      token: VALID_TOKEN_A,
      lastSyncedFingerprint: null,
    },
  );
  assert.equal(runningAuthErr.shouldSync, true);
  assert.equal(runningAuthErr.reason, 'native_auth_error');
  assert.equal(runningAuthErr.fingerprint, expectedFp);

  const stoppedWith403 = shouldAutoSyncNativePush(
    makeStatus({
      serviceRunning: false,
      wsState: 'disconnected',
      lastError: '认证已失效（WS 4401），请重新签发设备令牌',
    }),
    {
      serverUrl: VALID_URL_A,
      token: VALID_TOKEN_A,
      lastSyncedFingerprint: null,
    },
  );
  assert.equal(stoppedWith403.shouldSync, true);
  assert.equal(stoppedWith403.reason, 'native_auth_error');
});

test('shouldAutoSyncNativePush prevents infinite loops for an already-synced fingerprint (even when 403 persists) and allows sync again after token rotation', () => {
  const fpA = buildNativeCredentialFingerprint(VALID_URL_A, VALID_TOKEN_A);
  const fpB = buildNativeCredentialFingerprint(VALID_URL_A, VALID_TOKEN_B);
  assert.notEqual(fpA, fpB);

  // Already connected & clean with same fingerprint -> skip
  const connectedSameFp = shouldAutoSyncNativePush(makeStatus(), {
    serverUrl: VALID_URL_A,
    token: VALID_TOKEN_A,
    lastSyncedFingerprint: fpA,
  });
  assert.equal(connectedSameFp.shouldSync, false);
  assert.equal(connectedSameFp.reason, 'already_synced');

  // Still reporting HTTP 403 after syncing the exact same fingerprint -> MUST NOT loop!
  const persistent403SameFp = shouldAutoSyncNativePush(
    makeStatus({
      serviceRunning: true,
      wsState: 'reconnecting',
      lastError: '认证失败（HTTP 403），请重新签发设备令牌',
    }),
    {
      serverUrl: VALID_URL_A,
      token: VALID_TOKEN_A,
      lastSyncedFingerprint: fpA,
    },
  );
  assert.equal(persistent403SameFp.shouldSync, false);
  assert.equal(persistent403SameFp.reason, 'already_synced');
  assert.equal(persistent403SameFp.fingerprint, fpA);

  // Rotating to a fresh token changes fingerprint -> immediately allowed to self-heal!
  const rotatedToken = shouldAutoSyncNativePush(
    makeStatus({
      serviceRunning: true,
      wsState: 'reconnecting',
      lastError: '认证失败（HTTP 403），请重新签发设备令牌',
    }),
    {
      serverUrl: VALID_URL_A,
      token: VALID_TOKEN_B,
      lastSyncedFingerprint: fpA,
    },
  );
  assert.equal(rotatedToken.shouldSync, true);
  assert.equal(rotatedToken.reason, 'native_auth_error');
  assert.equal(rotatedToken.fingerprint, fpB);
});

test('shouldAutoSyncNativePush hot-switches when serverUrl changes on a running service, ignoring trailing slash differences', () => {
  const fpA = buildNativeCredentialFingerprint(VALID_URL_A, VALID_TOKEN_A);
  const fpB = buildNativeCredentialFingerprint(VALID_URL_B, VALID_TOKEN_A);

  const urlChanged = shouldAutoSyncNativePush(
    makeStatus({
      serviceRunning: true,
      wsState: 'connected',
      serverUrl: VALID_URL_A,
      lastError: null,
    }),
    {
      serverUrl: VALID_URL_B,
      token: VALID_TOKEN_A,
      lastSyncedFingerprint: fpA,
    },
  );
  assert.equal(urlChanged.shouldSync, true);
  assert.equal(urlChanged.reason, 'server_url_changed');
  assert.equal(urlChanged.fingerprint, fpB);

  // Same URL ignoring trailing slashes while healthy -> do not disrupt connection
  const sameUrlTrailingSlash = shouldAutoSyncNativePush(
    makeStatus({
      serviceRunning: true,
      wsState: 'connected',
      serverUrl: `${VALID_URL_A}/`,
      lastError: null,
    }),
    {
      serverUrl: VALID_URL_A,
      token: VALID_TOKEN_A,
      lastSyncedFingerprint: null,
    },
  );
  assert.equal(sameUrlTrailingSlash.shouldSync, false);
  assert.equal(sameUrlTrailingSlash.reason, 'already_healthy');
});

test('shouldAutoSyncNativePush syncs running service when WS is not connected, and does not force-start explicitly stopped services', () => {
  for (const wsState of ['disconnected', 'connecting', 'reconnecting']) {
    const decision = shouldAutoSyncNativePush(
      makeStatus({
        serviceRunning: true,
        wsState,
        lastError: '网络已断开，等待网络恢复',
      }),
      {
        serverUrl: VALID_URL_A,
        token: VALID_TOKEN_A,
        lastSyncedFingerprint: null,
      },
    );
    assert.equal(decision.shouldSync, true, `Expected sync for running service in state ${wsState}`);
    assert.equal(decision.reason, 'ws_not_connected');
  }

  // Explicitly stopped service without auth error -> MUST NOT force-start
  const stoppedClean = shouldAutoSyncNativePush(
    makeStatus({
      serviceRunning: false,
      wsState: 'disconnected',
      lastError: null,
    }),
    {
      serverUrl: VALID_URL_A,
      token: VALID_TOKEN_A,
      lastSyncedFingerprint: null,
    },
  );
  assert.equal(stoppedClean.shouldSync, false);
  assert.equal(stoppedClean.reason, 'service_stopped');

  // Stopped service with non-auth network error -> still do not force-start
  const stoppedNetworkErr = shouldAutoSyncNativePush(
    makeStatus({
      serviceRunning: false,
      wsState: 'disconnected',
      lastError: '网络已断开，等待网络恢复',
    }),
    {
      serverUrl: VALID_URL_A,
      token: VALID_TOKEN_A,
      lastSyncedFingerprint: null,
    },
  );
  assert.equal(stoppedNetworkErr.shouldSync, false);
  assert.equal(stoppedNetworkErr.reason, 'service_stopped');
});
