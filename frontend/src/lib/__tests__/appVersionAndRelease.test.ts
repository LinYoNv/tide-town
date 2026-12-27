import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { APP_WEB_VERSION, formatAppVersion } from '../appVersion.ts';
import type { WebBundleReleaseInfo } from '../appUpdater';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');
const REPO_ROOT = path.resolve(FRONTEND_ROOT, '..');

test('all version declarations across frontend, backend, mobile, README, and CHANGELOG are strictly synchronized', () => {
  const semverRe = /^\d+\.\d+\.\d+$/;
  assert.match(APP_WEB_VERSION, semverRe, 'APP_WEB_VERSION must be a clean semver string');

  // 1) frontend/package.json
  const frontendPkg = JSON.parse(
    fs.readFileSync(path.join(REPO_ROOT, 'frontend', 'package.json'), 'utf8'),
  ) as { version?: string };

  // 2) mobile/package.json
  const mobilePkg = JSON.parse(
    fs.readFileSync(path.join(REPO_ROOT, 'mobile', 'package.json'), 'utf8'),
  ) as { version?: string };

  // 3) backend/app/config.py
  const configPy = fs.readFileSync(
    path.join(REPO_ROOT, 'backend', 'app', 'config.py'),
    'utf8',
  );
  const configMatch = configPy.match(/^\s*APP_VERSION\s*=\s*["']([^"'\r\n]+)["']/m);
  assert.ok(configMatch, 'backend/app/config.py must define APP_VERSION');
  const backendConfigVersion = configMatch[1];

  // 4) backend/pyproject.toml
  const pyprojectToml = fs.readFileSync(
    path.join(REPO_ROOT, 'backend', 'pyproject.toml'),
    'utf8',
  );
  const pyprojectMatch = pyprojectToml.match(/^\s*version\s*=\s*["']([^"'\r\n]+)["']/m);
  assert.ok(pyprojectMatch, 'backend/pyproject.toml must define version');
  const pyprojectVersion = pyprojectMatch[1];

  // 5) README.md Release badge & capability table header
  const readmeMd = fs.readFileSync(path.join(REPO_ROOT, 'README.md'), 'utf8');
  const badgeMatch = readmeMd.match(/Release-v(\d+\.\d+\.\d+)/);
  assert.ok(badgeMatch, 'README.md must contain a Release-vX.Y.Z badge');
  const readmeBadgeVersion = badgeMatch[1];
  assert.ok(
    readmeMd.includes(`核心特性一览（v${APP_WEB_VERSION}）`),
    `README.md capability header must reference 核心特性一览（v${APP_WEB_VERSION}）`,
  );

  // 6) CHANGELOG.md latest formal release heading (first non-Unreleased `## [X.Y.Z]`)
  const changelogMd = fs.readFileSync(path.join(REPO_ROOT, 'CHANGELOG.md'), 'utf8');
  const releaseHeadings = Array.from(
    changelogMd.matchAll(/^##\s+\[([^\]]+)\](?:\s*-\s*(\d{4}-\d{2}-\d{2}))?/gm),
  ).filter((m) => m[1].trim().toLowerCase() !== 'unreleased');
  assert.ok(releaseHeadings.length > 0, 'CHANGELOG.md must contain at least one formal release section');
  const changelogLatestVersion = releaseHeadings[0][1].trim();

  const observed: Record<string, string | undefined> = {
    'frontend/src/lib/appVersion.ts': APP_WEB_VERSION,
    'frontend/package.json': frontendPkg.version,
    'mobile/package.json': mobilePkg.version,
    'backend/app/config.py': backendConfigVersion,
    'backend/pyproject.toml': pyprojectVersion,
    'README.md (Release-v badge)': readmeBadgeVersion,
    'CHANGELOG.md (latest release heading)': changelogLatestVersion,
  };

  for (const [source, version] of Object.entries(observed)) {
    assert.equal(
      version,
      APP_WEB_VERSION,
      `Version drift detected in ${source}: expected ${APP_WEB_VERSION}, got ${String(version)}`,
    );
  }
});

test('formatAppVersion normalizes prefixes and falls back cleanly', () => {
  assert.equal(formatAppVersion('1.2.0'), 'v1.2.0');
  assert.equal(formatAppVersion('v1.2.0'), 'v1.2.0');
  assert.equal(formatAppVersion(' V1.2.3-rc1 '), 'v1.2.3-rc1');
  assert.equal(formatAppVersion('vv2.0.0'), 'v2.0.0');
  assert.equal(formatAppVersion(undefined), `v${APP_WEB_VERSION}`);
  assert.equal(formatAppVersion(null), `v${APP_WEB_VERSION}`);
  assert.equal(formatAppVersion('   '), `v${APP_WEB_VERSION}`);
  assert.equal(formatAppVersion('v'), `v${APP_WEB_VERSION}`);
  assert.equal(formatAppVersion('', '0.9.5'), 'v0.9.5');
  assert.equal(formatAppVersion('', ''), '');
});

test('normalizeWebBundleInfo preserves valid app_version, supports legacy payloads without app_version, and ignores unsafe values', async () => {
  const server = await createServer({
    root: FRONTEND_ROOT,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { middlewareMode: true, hmr: false },
  });

  try {
    const { normalizeWebBundleInfo } = (await server.ssrLoadModule('/src/lib/appUpdater.ts')) as {
      normalizeWebBundleInfo: (raw: unknown) => WebBundleReleaseInfo | null;
    };

    const basePayload = {
      platform: 'web',
      bundle_id: 'web-20261227-abcdef123456',
      entry_script: 'index-AbCd1234.js',
      file_name: 'tide-town-web-20261227-abcdef123456.zip',
      size_bytes: 512000,
      sha256: 'a'.repeat(64),
      min_native_version_code: 14,
      built_at: '2026-12-27T14:00:00Z',
      changelog: 'v1.2.0（2026-12-27）\n【新增】\n· 角色一键停用封存',
      download_url: '/api/app/web/download',
    };

    // 1) Explicit app_version is trimmed and preserved
    const withVersion = normalizeWebBundleInfo({
      ...basePayload,
      app_version: ' 1.2.0 ',
    });
    assert.ok(withVersion);
    assert.equal(withVersion.app_version, '1.2.0');
    assert.equal(formatAppVersion(withVersion.app_version, APP_WEB_VERSION), 'v1.2.0');
    assert.equal(withVersion.changelog, basePayload.changelog);

    // 2) Legacy payload omitting app_version stays 100% compatible
    const legacy = normalizeWebBundleInfo(basePayload);
    assert.ok(legacy);
    assert.equal(legacy.app_version, undefined);
    assert.equal(formatAppVersion(legacy.app_version, APP_WEB_VERSION), `v${APP_WEB_VERSION}`);

    // 3) Unsafe / non-string / control-char app_version is safely ignored without discarding valid OTA metadata
    for (const badAppVersion of ['1.2.0\r\nX-Injected: 1', '1.2.0\x00', '   ', 'x'.repeat(65), 120, null]) {
      const parsed = normalizeWebBundleInfo({
        ...basePayload,
        app_version: badAppVersion,
      });
      assert.ok(parsed, `Valid bundle with unsafe app_version=${String(badAppVersion)} should degrade gracefully`);
      assert.equal(parsed.app_version, undefined);
    }

    // 4) Malformed required fields still return null
    assert.equal(normalizeWebBundleInfo({ ...basePayload, sha256: 'not-a-sha256' }), null);
    assert.equal(normalizeWebBundleInfo({ ...basePayload, entry_script: '../evil.js' }), null);
    assert.equal(normalizeWebBundleInfo({ ...basePayload, min_native_version_code: 0 }), null);
    assert.equal(normalizeWebBundleInfo({ ...basePayload, platform: 'android' }), null);
    assert.equal(normalizeWebBundleInfo(null), null);
  } finally {
    await server.close();
  }
});

test('resolveNativeUpdateDisplayState prioritizes native APK updates and guards incompatible old shells', async () => {
  const server = await createServer({
    root: FRONTEND_ROOT,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { middlewareMode: true, hmr: false },
  });

  try {
    const { resolveNativeUpdateDisplayState } = (await server.ssrLoadModule(
      '/src/components/AppUpdateCard.tsx',
    )) as {
      resolveNativeUpdateDisplayState: typeof import('../../components/AppUpdateCard').resolveNativeUpdateDisplayState;
    };

    const nativeShell14 = {
      applicationId: 'com.rptown.app',
      versionCode: 14,
      versionName: '0.6.14',
      canRequestPackageInstalls: true,
      sdkInt: 36,
      hasPendingApk: false,
      activeWebBundleId: 'web-20261227-abcdef123456',
      usingWebBundle: true,
      lastRollbackBundleId: null,
    };
    const apk14 = {
      platform: 'android',
      application_id: 'com.rptown.app',
      version_code: 14,
      version_name: '0.6.14',
      file_name: 'tide-town-v0.6.14-b14.apk',
      size_bytes: 5_400_000,
      sha256: 'b'.repeat(64),
      built_at: '2026-12-12T10:00:00Z',
      changelog: '旧原生安装包日志',
      download_url: '/api/app/android/download',
    };
    const apk15 = {
      ...apk14,
      version_code: 15,
      version_name: '1.3.0',
      file_name: 'tide-town-v1.3.0-b15.apk',
      changelog: '新版原生壳升级说明',
    };
    const web120 = {
      platform: 'web',
      app_version: '1.2.0',
      bundle_id: 'web-20261227-abcdef123456',
      entry_script: 'index-AbCd1234.js',
      file_name: 'tide-town-web-20261227-abcdef123456.zip',
      size_bytes: 512_000,
      sha256: 'a'.repeat(64),
      min_native_version_code: 14,
      built_at: '2026-12-27T14:00:00Z',
      changelog: 'v1.2.0（2026-12-27）',
      download_url: '/api/app/web/download',
    };

    // 1) Up-to-date compatible shell running Web OTA -> shows v1.2.0 + up-to-date + current web changelog
    const upToDate = resolveNativeUpdateDisplayState({
      checking: false,
      checkError: null,
      latest: apk14,
      latestWeb: web120,
      nativeInfo: nativeShell14,
      hasNativeUpdate: false,
      hasWebUpdate: false,
      webOtaSupported: true,
    });
    assert.equal(upToDate.webCompatibleWithShell, true);
    assert.equal(upToDate.webIncompatibleWithShell, false);
    assert.equal(upToDate.showUpToDateBadge, true);
    assert.equal(upToDate.showWebCurrentPanel, true);
    assert.equal(upToDate.latestCardPrimaryText, 'v1.2.0');

    // 2) Newer native APK available (v1.3.0 b15) while latestWeb is still v1.2.0 -> native APK wins primary slot, NO current-web panel conflict
    const nativeUpdate = resolveNativeUpdateDisplayState({
      checking: false,
      checkError: null,
      latest: apk15,
      latestWeb: web120,
      nativeInfo: nativeShell14,
      hasNativeUpdate: true,
      hasWebUpdate: false,
      webOtaSupported: true,
    });
    assert.equal(nativeUpdate.showUpToDateBadge, false);
    assert.equal(nativeUpdate.showWebCurrentPanel, false);
    assert.equal(nativeUpdate.webIncompatibleWithShell, false);
    assert.equal(nativeUpdate.latestCardPrimaryText, 'v1.3.0 (build 15)');
    assert.equal(nativeUpdate.latestCardBadgeText, '原生新版本');

    // 3) Old native shell (build 12 < min_native_version_code 14) with no newer APK -> NEVER mislabeled up-to-date or current web version
    const oldShell = resolveNativeUpdateDisplayState({
      checking: false,
      checkError: null,
      latest: { ...apk14, version_code: 12, version_name: '0.6.12' },
      latestWeb: web120,
      nativeInfo: { ...nativeShell14, versionCode: 12, versionName: '0.6.12', usingWebBundle: false },
      hasNativeUpdate: false,
      hasWebUpdate: false,
      webOtaSupported: true,
    });
    assert.equal(oldShell.webCompatibleWithShell, false);
    assert.equal(oldShell.webIncompatibleWithShell, true);
    assert.equal(oldShell.showUpToDateBadge, false);
    assert.equal(oldShell.showWebCurrentPanel, false);
    assert.equal(oldShell.latestCardPrimaryText, 'v0.6.12 (build 12)');
    assert.equal(oldShell.latestCardBadgeText, '需升级原生壳');
    assert.match(oldShell.latestCardSecondaryText ?? '', /build 14\+/);

    // 4) Legacy shell lacking Web OTA plugin support -> also flagged incompatible, NOT up-to-date
    const unsupportedShell = resolveNativeUpdateDisplayState({
      checking: false,
      checkError: null,
      latest: apk14,
      latestWeb: web120,
      nativeInfo: { ...nativeShell14, usingWebBundle: false },
      hasNativeUpdate: false,
      hasWebUpdate: false,
      webOtaSupported: false,
    });
    assert.equal(unsupportedShell.webCompatibleWithShell, false);
    assert.equal(unsupportedShell.webIncompatibleWithShell, true);
    assert.equal(unsupportedShell.showUpToDateBadge, false);
    assert.equal(unsupportedShell.showWebCurrentPanel, false);

    // 5) Pending Web OTA update on compatible shell -> primary shows new web version, current-web panel hidden
    const pendingWeb = resolveNativeUpdateDisplayState({
      checking: false,
      checkError: null,
      latest: apk14,
      latestWeb: { ...web120, app_version: '1.2.1' },
      nativeInfo: nativeShell14,
      hasNativeUpdate: false,
      hasWebUpdate: true,
      webOtaSupported: true,
    });
    assert.equal(pendingWeb.showUpToDateBadge, false);
    assert.equal(pendingWeb.showWebCurrentPanel, false);
    assert.equal(pendingWeb.latestCardPrimaryText, 'v1.2.1');
    assert.equal(pendingWeb.latestCardBadgeTone, 'accent');
  } finally {
    await server.close();
  }
});

