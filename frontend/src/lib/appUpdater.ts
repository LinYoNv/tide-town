import { ApiError, apiRequest, buildApiUrl, getApiBase, getStoredToken } from './api';

const PLUGIN_NAME = 'AppUpdater';
const LATEST_ENDPOINT = '/api/app/android/latest';
const DEFAULT_DOWNLOAD_PATH = '/api/app/android/download';
const WEB_LATEST_ENDPOINT = '/api/app/web/latest';
const DEFAULT_WEB_DOWNLOAD_PATH = '/api/app/web/download';
const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;
const BUNDLE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{2,64}$/;
const ENTRY_SCRIPT_RE = /^index-[A-Za-z0-9_-]{1,64}\.js$/;
const SAFE_APP_VERSION_RE = /^[\x20-\x7e]{1,64}$/;

export interface AndroidReleaseInfo {
  platform: string;
  application_id: string;
  version_code: number;
  version_name: string;
  file_name: string;
  size_bytes: number;
  sha256: string;
  built_at: string;
  changelog: string;
  download_url: string;
}

export interface WebBundleReleaseInfo {
  platform: string;
  app_version?: string;
  bundle_id: string;
  entry_script: string;
  file_name: string;
  size_bytes: number;
  sha256: string;
  min_native_version_code: number;
  built_at: string;
  changelog: string;
  download_url: string;
}

export interface NativeAppInfo {
  applicationId: string;
  versionCode: number;
  versionName: string;
  canRequestPackageInstalls: boolean;
  sdkInt: number;
  hasPendingApk: boolean;
  activeWebBundleId?: string | null;
  usingWebBundle?: boolean;
  lastRollbackBundleId?: string | null;
}

export type UpdateProgressPhase =
  | 'downloading'
  | 'verifying'
  | 'extracting'
  | 'reloading'
  | 'done'
  | 'installing'
  | 'permission_required'
  | 'cancelled'
  | 'error';

export type AppUpdateKind = 'native_apk' | 'web_hot' | 'none';

export interface UpdateProgressEvent {
  phase: UpdateProgressPhase;
  downloadedBytes?: number;
  totalBytes?: number;
  percent?: number;
  message?: string;
}

export interface AppUpdateCheckResult {
  isNative: boolean;
  available: boolean;
  hasUpdate: boolean;
  latest: AndroidReleaseInfo | null;
  nativeInfo: NativeAppInfo | null;
  checkedAtMs: number;
  webAvailable: boolean;
  latestWeb: WebBundleReleaseInfo | null;
  currentEntryScript: string | null;
  hasNativeUpdate: boolean;
  hasWebUpdate: boolean;
  checkWarning?: string;
  updateKind: AppUpdateKind;
}

export interface UpdaterActionResult {
  ok: boolean;
  code?: string;
  message?: string;
  installing?: boolean;
  pendingInstall?: boolean;
  bundleId?: string;
  reloading?: boolean;
  activeWebBundleId?: string | null;
  usingWebBundle?: boolean;
}

interface ListenerHandle { remove: () => Promise<void> | void }
interface UpdaterPluginProxy {
  addListener?: (event: string, cb: (data: Record<string, unknown>) => void) => Promise<ListenerHandle> | ListenerHandle;
  [method: string]: unknown;
}
interface CapacitorPluginHeader {
  name?: string;
  methods?: Array<{ name?: string }>;
}
interface CapacitorBridge {
  isNativePlatform?: () => boolean;
  getPlatform?: () => string;
  isPluginAvailable?: (name: string) => boolean;
  Plugins?: Record<string, UpdaterPluginProxy | undefined>;
  PluginHeaders?: CapacitorPluginHeader[];
  nativePromise?: <T = Record<string, unknown>>(plugin: string, method: string, opts?: Record<string, unknown>) => Promise<T>;
}

const VALID_PHASES: ReadonlySet<string> = new Set<UpdateProgressPhase>([
  'downloading', 'verifying', 'extracting', 'reloading', 'done',
  'installing', 'permission_required', 'cancelled', 'error',
]);

const getCapacitor = (): CapacitorBridge | null => {
  if (typeof window === 'undefined') return null;
  const cap = (window as { Capacitor?: CapacitorBridge }).Capacitor;
  return cap && typeof cap === 'object' ? cap : null;
};

const asNum = (val: unknown): number | undefined => {
  const n = typeof val === 'number' ? val : typeof val === 'string' && val.trim() ? Number(val) : NaN;
  return Number.isFinite(n) ? n : undefined;
};
const asStr = (val: unknown): string | undefined =>
  typeof val === 'string' && val.trim() ? val.trim() : undefined;

export function isAndroidNativeUpdaterAvailable(): boolean {
  const cap = getCapacitor();
  if (!cap) return false;
  try {
    const platform = typeof cap.getPlatform === 'function' ? cap.getPlatform() : null;
    const isNative = typeof cap.isNativePlatform === 'function' ? Boolean(cap.isNativePlatform()) : platform === 'android';
    if (!isNative || (platform && platform !== 'android')) return false;
    return Boolean((typeof cap.isPluginAvailable === 'function' && cap.isPluginAvailable(PLUGIN_NAME)) || cap.Plugins?.[PLUGIN_NAME]);
  } catch { return false; }
}

function hasPluginMethod(methodName: string): boolean {
  if (!isAndroidNativeUpdaterAvailable()) return false;
  const cap = getCapacitor();
  if (!cap) return false;
  try {
    if (Array.isArray(cap.PluginHeaders)) {
      const header = cap.PluginHeaders.find((h) => h && h.name === PLUGIN_NAME);
      if (header && Array.isArray(header.methods)) {
        return header.methods.some((m) => m && m.name === methodName);
      }
    }
    const proxy = cap.Plugins?.[PLUGIN_NAME];
    return Boolean(proxy && typeof proxy[methodName] === 'function');
  } catch {
    return false;
  }
}

export function isWebBundleOtaSupported(): boolean {
  return hasPluginMethod('downloadAndApplyWebBundle');
}

export function getCurrentEntryScript(): string | null {
  if (typeof document === 'undefined' || typeof document.querySelector !== 'function') return null;
  try {
    const script = document.querySelector('script[type="module"][src*="/assets/index-"]');
    if (!script) return null;
    const rawSrc =
      (typeof script.getAttribute === 'function' ? script.getAttribute('src') : null) ||
      (script as { src?: unknown }).src;
    if (typeof rawSrc !== 'string') return null;
    const cleanPath = rawSrc.trim().split(/[?#]/, 1)[0];
    const slashIdx = cleanPath.lastIndexOf('/');
    const fileName = slashIdx >= 0 ? cleanPath.slice(slashIdx + 1) : cleanPath;
    return ENTRY_SCRIPT_RE.test(fileName) ? fileName : null;
  } catch {
    return null;
  }
}

async function invokeUpdater(methodName: string, options?: Record<string, unknown>): Promise<Record<string, unknown>> {
  const cap = getCapacitor();
  if (!cap || !isAndroidNativeUpdaterAvailable()) throw new Error('NATIVE_UNAVAILABLE');
  const proxy = cap.Plugins?.[PLUGIN_NAME];
  const fn = proxy?.[methodName];
  const res = typeof fn === 'function'
    ? await (fn as (opts?: Record<string, unknown>) => Promise<unknown> | unknown).call(proxy, options ?? {})
    : typeof cap.nativePromise === 'function'
      ? await cap.nativePromise(PLUGIN_NAME, methodName, options ?? {})
      : (() => { throw new Error(`NATIVE_METHOD_UNAVAILABLE:${methodName}`); })();
  return (res && typeof res === 'object' ? res : {}) as Record<string, unknown>;
}

async function runUpdaterAction(
  methodName: string,
  options: Record<string, unknown> | undefined,
  unavailableMsg: string,
  fallbackError: string,
): Promise<UpdaterActionResult> {
  if (!isAndroidNativeUpdaterAvailable()) return { ok: false, code: 'NATIVE_UNAVAILABLE', message: unavailableMsg };
  try {
    const raw = await invokeUpdater(methodName, options);
    const ok = Boolean(raw.ok);
    return {
      ok,
      code: asStr(raw.code),
      message: asStr(raw.message) ?? (ok ? undefined : fallbackError),
      installing: typeof raw.installing === 'boolean' ? raw.installing : undefined,
      pendingInstall: typeof raw.pendingInstall === 'boolean' ? raw.pendingInstall : undefined,
      bundleId: asStr(raw.bundleId),
      reloading: typeof raw.reloading === 'boolean' ? raw.reloading : undefined,
      activeWebBundleId: raw.activeWebBundleId === null ? null : asStr(raw.activeWebBundleId),
      usingWebBundle: typeof raw.usingWebBundle === 'boolean' ? raw.usingWebBundle : undefined,
    };
  } catch (err) {
    if (err instanceof ApiError) return { ok: false, code: err.code, message: err.message };
    const obj = err && typeof err === 'object' ? (err as { code?: unknown; message?: unknown }) : null;
    return { ok: false, code: asStr(obj?.code) ?? 'NATIVE_ERROR', message: asStr(obj?.message) ?? fallbackError };
  }
}

function normalizeReleaseInfo(raw: unknown): AndroidReleaseInfo | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const o = raw as Record<string, unknown>;
  const code = asNum(o.version_code);
  const name = asStr(o.version_name);
  const sha = asStr(o.sha256)?.toLowerCase();
  if (code === undefined || !Number.isInteger(code) || code < 1 || !name || !sha || !SHA256_HEX_RE.test(sha)) {
    console.warn('[AppUpdater] Ignored malformed android release payload');
    return null;
  }
  return {
    platform: asStr(o.platform) ?? 'android',
    application_id: asStr(o.application_id) ?? 'com.rptown.app',
    version_code: code,
    version_name: name,
    file_name: asStr(o.file_name) ?? `tide-town-v${name}-b${code}.apk`,
    size_bytes: Math.max(0, Math.trunc(asNum(o.size_bytes) ?? 0)),
    sha256: sha,
    built_at: asStr(o.built_at) ?? '',
    changelog: typeof o.changelog === 'string' ? o.changelog.trim() : '',
    download_url: asStr(o.download_url) ?? DEFAULT_DOWNLOAD_PATH,
  };
}

export function normalizeWebBundleInfo(raw: unknown): WebBundleReleaseInfo | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const o = raw as Record<string, unknown>;
  const platform = asStr(o.platform) ?? 'web';
  const bundleId = asStr(o.bundle_id);
  const entryScript = asStr(o.entry_script);
  const sha = asStr(o.sha256)?.toLowerCase();
  const minNative = asNum(o.min_native_version_code);
  if (
    platform !== 'web' ||
    !bundleId || !BUNDLE_ID_RE.test(bundleId) ||
    !entryScript || !ENTRY_SCRIPT_RE.test(entryScript) ||
    !sha || !SHA256_HEX_RE.test(sha) ||
    minNative === undefined || !Number.isInteger(minNative) || minNative < 1
  ) {
    console.warn('[AppUpdater] Ignored malformed web bundle release payload');
    return null;
  }
  const rawAppVersion = asStr(o.app_version);
  const appVersion = rawAppVersion && SAFE_APP_VERSION_RE.test(rawAppVersion) ? rawAppVersion : undefined;
  return {
    platform: 'web',
    ...(appVersion ? { app_version: appVersion } : {}),
    bundle_id: bundleId,
    entry_script: entryScript,
    file_name: asStr(o.file_name) ?? `tide-town-${bundleId}.zip`,
    size_bytes: Math.max(0, Math.trunc(asNum(o.size_bytes) ?? 0)),
    sha256: sha,
    min_native_version_code: minNative,
    built_at: asStr(o.built_at) ?? '',
    changelog: typeof o.changelog === 'string' ? o.changelog.trim() : '',
    download_url: asStr(o.download_url) ?? DEFAULT_WEB_DOWNLOAD_PATH,
  };
}

export function buildApkDownloadUrl(latest?: AndroidReleaseInfo | null): string {
  return buildApiUrl(latest?.download_url?.trim() || DEFAULT_DOWNLOAD_PATH);
}

function buildNativeDownloadUrl(rawUrl: string | undefined, defaultPath: string): string {
  const raw = rawUrl?.trim() || defaultPath;
  if (/^https?:\/\//i.test(raw)) return raw;
  const path = raw.startsWith('/') ? raw : `/${raw}`;
  const base = getApiBase();
  if (base) return `${base}${path}`;
  return typeof window !== 'undefined' && /^https?:/i.test(window.location?.origin ?? '') ? `${window.location.origin}${path}` : path;
}

export async function getNativeAppInfo(): Promise<NativeAppInfo | null> {
  if (!isAndroidNativeUpdaterAvailable()) return null;
  try {
    const raw = await invokeUpdater('getAppInfo');
    const activeWebBundleId = asStr(raw.activeWebBundleId) ?? null;
    const usingWebBundle =
      typeof raw.usingWebBundle === 'boolean' ? raw.usingWebBundle : Boolean(activeWebBundleId);
    const lastRollbackBundleId = asStr(raw.lastRollbackBundleId) ?? null;
    return {
      applicationId: asStr(raw.applicationId) ?? 'com.rptown.app',
      versionCode: Math.trunc(asNum(raw.versionCode) ?? 0),
      versionName: asStr(raw.versionName) ?? '0.0.0',
      canRequestPackageInstalls: Boolean(raw.canRequestPackageInstalls),
      sdkInt: Math.trunc(asNum(raw.sdkInt) ?? 0),
      hasPendingApk: Boolean(raw.hasPendingApk),
      activeWebBundleId,
      usingWebBundle,
      lastRollbackBundleId,
    };
  } catch (err) {
    console.warn('[AppUpdater] getAppInfo failed', err);
    return null;
  }
}

export async function fetchLatestAndroidRelease(): Promise<{ available: boolean; latest: AndroidReleaseInfo | null }> {
  const data = await apiRequest<Record<string, unknown>>(LATEST_ENDPOINT, { method: 'GET', cache: 'no-store' });
  if (!data || typeof data.available !== 'boolean') throw new Error('安装包检查响应无效：available 必须为布尔值');
  if (!data.available) return { available: false, latest: null };
  const latest = normalizeReleaseInfo(data.latest);
  if (!latest) throw new Error('安装包清单无效');
  return { available: true, latest };
}

export async function fetchLatestWebBundle(): Promise<{ available: boolean; latest: WebBundleReleaseInfo | null }> {
  const data = await apiRequest<Record<string, unknown>>(WEB_LATEST_ENDPOINT, { method: 'GET', cache: 'no-store' });
  if (!data || typeof data.available !== 'boolean') throw new Error('界面热更新检查响应无效：available 必须为布尔值');
  if (!data.available) return { available: false, latest: null };
  const latest = normalizeWebBundleInfo(data.latest);
  if (!latest) throw new Error('界面热更新清单无效');
  return { available: true, latest };
}

export async function checkForAppUpdate(): Promise<AppUpdateCheckResult> {
  const isNative = isAndroidNativeUpdaterAvailable();
  const currentEntryScript = getCurrentEntryScript();
  const [nativeInfo, [androidSettled, webSettled]] = await Promise.all([
    isNative ? getNativeAppInfo() : Promise.resolve(null),
    Promise.allSettled([fetchLatestAndroidRelease(), fetchLatestWebBundle()]),
  ]);

  if (androidSettled.status === 'rejected' && webSettled.status === 'rejected') {
    throw androidSettled.reason;
  }
  if (androidSettled.status === 'rejected') {
    console.warn('[AppUpdater] fetchLatestAndroidRelease failed', androidSettled.reason);
  }
  if (webSettled.status === 'rejected') {
    console.warn('[AppUpdater] fetchLatestWebBundle failed', webSettled.reason);
  }

  const { available, latest } =
    androidSettled.status === 'fulfilled'
      ? androidSettled.value
      : { available: false, latest: null };
  const { available: webAvailable, latest: latestWeb } =
    webSettled.status === 'fulfilled'
      ? webSettled.value
      : { available: false, latest: null };

  const hasNativeUpdate = Boolean(
    isNative && available && latest && nativeInfo && latest.version_code > nativeInfo.versionCode,
  );
  const hasWebUpdate = Boolean(
    isNative &&
      isWebBundleOtaSupported() &&
      !hasNativeUpdate &&
      webAvailable &&
      latestWeb &&
      nativeInfo &&
      nativeInfo.versionCode >= latestWeb.min_native_version_code &&
      (nativeInfo.activeWebBundleId
        ? latestWeb.bundle_id !== nativeInfo.activeWebBundleId
        : latestWeb.entry_script !== currentEntryScript),
  );
  const updateKind: AppUpdateKind = hasNativeUpdate
    ? 'native_apk'
    : hasWebUpdate
      ? 'web_hot'
      : 'none';
  const hasUpdate = hasNativeUpdate || hasWebUpdate;

  return {
    isNative,
    available,
    hasUpdate,
    latest,
    nativeInfo,
    checkWarning: [
      androidSettled.status === 'rejected' && '安装包检查失败',
      webSettled.status === 'rejected' && '界面热更新检查失败',
      isNative && !nativeInfo && '无法读取客户端版本',
    ].filter(Boolean).join('；') || undefined,
    checkedAtMs: Date.now(),
    webAvailable,
    latestWeb,
    currentEntryScript,
    hasNativeUpdate,
    hasWebUpdate,
    updateKind,
  };
}

export async function downloadAndInstallApk(latest: AndroidReleaseInfo): Promise<UpdaterActionResult> {
  if (!SHA256_HEX_RE.test(latest.sha256?.trim() ?? '')) return { ok: false, code: 'INVALID_RELEASE', message: '安装包校验摘要无效，无法启动更新。' };
  const downloadUrl = buildNativeDownloadUrl(latest.download_url, DEFAULT_DOWNLOAD_PATH);
  if (!/^https?:\/\//i.test(downloadUrl)) return { ok: false, code: 'INVALID_DOWNLOAD_URL', message: '无法解析下载地址，请检查服务器地址配置。' };
  return runUpdaterAction(
    'downloadAndInstall',
    { downloadUrl, token: getStoredToken()?.trim() ?? '', expectedSha256: latest.sha256.trim().toLowerCase(), versionName: latest.version_name, versionCode: latest.version_code },
    '当前为浏览器环境，请直接点击下载 APK 安装包。',
    '安装包下载或校验失败，请检查网络后重试',
  );
}

export async function downloadAndApplyWebBundle(latestWeb: WebBundleReleaseInfo): Promise<UpdaterActionResult> {
  if (!isWebBundleOtaSupported()) {
    return { ok: false, code: 'WEB_OTA_UNSUPPORTED', message: '当前客户端版本不支持界面热更新，请先更新 Android 安装包。' };
  }
  const bundleId = latestWeb.bundle_id?.trim() ?? '';
  const entryScript = latestWeb.entry_script?.trim() ?? '';
  const sha = latestWeb.sha256?.trim().toLowerCase() ?? '';
  if (!BUNDLE_ID_RE.test(bundleId) || !ENTRY_SCRIPT_RE.test(entryScript) || !SHA256_HEX_RE.test(sha)) {
    return { ok: false, code: 'INVALID_WEB_BUNDLE', message: '热更新包元数据或校验摘要无效，无法启动更新。' };
  }
  const downloadUrl = buildNativeDownloadUrl(latestWeb.download_url, DEFAULT_WEB_DOWNLOAD_PATH);
  if (!/^https?:\/\//i.test(downloadUrl)) {
    return { ok: false, code: 'INVALID_DOWNLOAD_URL', message: '无法解析热更新下载地址，请检查服务器地址配置。' };
  }
  return runUpdaterAction(
    'downloadAndApplyWebBundle',
    { downloadUrl, token: getStoredToken()?.trim() ?? '', expectedSha256: sha, bundleId, entryScript },
    '当前为浏览器环境，无需使用原生界面热更新。',
    '界面热更新下载或应用失败，请检查网络后重试',
  );
}

export async function confirmWebBundleReady(): Promise<UpdaterActionResult> {
  if (!hasPluginMethod('confirmWebBundleReady')) {
    return { ok: false, code: 'WEB_OTA_UNSUPPORTED', message: '当前客户端版本不支持热更新健康确认。' };
  }
  return runUpdaterAction(
    'confirmWebBundleReady',
    undefined,
    '仅 Android 客户端支持热更新健康确认。',
    '确认热更新健康状态失败',
  );
}

export async function resetWebBundle(): Promise<UpdaterActionResult> {
  if (!hasPluginMethod('resetWebBundle')) {
    return { ok: false, code: 'WEB_OTA_UNSUPPORTED', message: '当前客户端版本不支持恢复内置界面。' };
  }
  return runUpdaterAction(
    'resetWebBundle',
    undefined,
    '仅 Android 客户端支持恢复内置界面。',
    '恢复内置界面失败，请重试',
  );
}

export const installDownloadedApk = (): Promise<UpdaterActionResult> =>
  runUpdaterAction('installDownloadedApk', undefined, '仅 Android 客户端支持直接调起安装程序。', '调起系统安装程序失败，请重试');
export const openInstallPermissionSettings = (): Promise<UpdaterActionResult> =>
  runUpdaterAction('openInstallPermissionSettings', undefined, '仅 Android 客户端支持跳转安装权限设置。', '无法打开安装权限设置，请在系统设置中手动开启');
export const cancelApkDownload = (): Promise<UpdaterActionResult> =>
  runUpdaterAction('cancelDownload', undefined, '当前无正在进行的原生下载任务。', '取消下载失败');

export function registerUpdateProgressListener(cb: (event: UpdateProgressEvent) => void): () => void {
  const proxy = isAndroidNativeUpdaterAvailable() ? getCapacitor()?.Plugins?.[PLUGIN_NAME] : null;
  if (!proxy || typeof proxy.addListener !== 'function') return () => {};
  let disposed = false;
  let activeHandle: ListenerHandle | null = null;
  try {
    Promise.resolve(proxy.addListener('updateProgress', (d) => {
      if (disposed || !d || typeof d !== 'object') return;
      const phase = asStr(d.phase);
      if (!phase || !VALID_PHASES.has(phase)) return console.warn('[AppUpdater] Ignored unknown updateProgress phase:', d.phase);
      cb({ phase: phase as UpdateProgressPhase, downloadedBytes: asNum(d.downloadedBytes), totalBytes: asNum(d.totalBytes), percent: asNum(d.percent), message: asStr(d.message) });
    })).then((h) => {
      if (!h || typeof h.remove !== 'function') return;
      if (disposed) void Promise.resolve(h.remove()).catch(() => {});
      else activeHandle = h;
    }).catch(() => {});
  } catch { /* ignore */ }
  return () => {
    disposed = true;
    const h = activeHandle;
    activeHandle = null;
    if (h) void Promise.resolve(h.remove()).catch(() => {});
  };
}
