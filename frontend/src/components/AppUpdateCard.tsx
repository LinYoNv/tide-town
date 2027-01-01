import { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  AlertCircle, CheckCircle2, ChevronDown, Download, ExternalLink, Loader2, RefreshCw,
  RotateCcw, ShieldAlert, Smartphone, Sparkles, X, Zap,
} from 'lucide-react';
import {
  buildApkDownloadUrl, cancelApkDownload, checkForAppUpdate, downloadAndApplyWebBundle,
  downloadAndInstallApk, getNativeAppInfo, installDownloadedApk, isAndroidNativeUpdaterAvailable,
  isWebBundleOtaSupported, openInstallPermissionSettings, registerUpdateProgressListener, resetWebBundle,
  type AndroidReleaseInfo, type AppUpdateCheckResult, type NativeAppInfo,
  type UpdateProgressEvent, type WebBundleReleaseInfo,
} from '../lib/appUpdater';
import { APP_WEB_VERSION, formatAppVersion } from '../lib/appVersion';

export interface AppUpdateCardProps { compact?: boolean; className?: string }

type UpdateMode = 'web' | 'apk' | null;

interface UpdateUiState {
  downloading: boolean;
  activeMode: UpdateMode;
  progress: UpdateProgressEvent | null;
  permissionRequired: boolean;
  busyPermission: boolean;
  resettingWeb: boolean;
  actionError: string | null;
  lastFailedMode: UpdateMode;
  statusMessage: string | null;
}

const IDLE: Pick<UpdateUiState, 'downloading' | 'activeMode' | 'progress'> = {
  downloading: false,
  activeMode: null,
  progress: null,
};
const INITIAL_UI: UpdateUiState = {
  ...IDLE,
  permissionRequired: false,
  busyPermission: false,
  resettingWeb: false,
  actionError: null,
  lastFailedMode: null,
  statusMessage: null,
};
const FOCUS_RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const BTN_BASE = `inline-flex items-center gap-1.5 min-h-[36px] rounded-xl text-xs transition-colors cursor-pointer disabled:opacity-60 ${FOCUS_RING}`;
const BTN_PRIMARY = `${BTN_BASE} px-4 py-2 bg-[#B35B3D] hover:bg-[#9C4427] text-white font-semibold shadow-xs`;
const BTN_SECONDARY = `${BTN_BASE} px-3 py-1.5 bg-[#FAF7F2] hover:bg-[#F3ECE1] border border-[#E8E0D5] text-[#2C2520] font-medium hover:border-[#C86D4E]`;

const fmtVer = (name: string, code: number) => `v${name.trim().replace(/^v/i, '')} (build ${code})`;
const fmtSize = (bytes?: number) => {
  if (bytes === undefined || !Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1048576) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / 1048576).toFixed(1)} MB`;
};
const fmtTime = (iso?: string) => {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  try { return d.toLocaleString('zh-CN', { year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false }); }
  catch { return iso; }
};

export interface NativeUpdateDisplayState {
  webCompatibleWithShell: boolean;
  webIncompatibleWithShell: boolean;
  showUpToDateBadge: boolean;
  showWebCurrentPanel: boolean;
  latestCardPrimaryText: string;
  latestCardSecondaryText: string | null;
  latestCardSecondaryTone: 'accent' | 'muted';
  latestCardBadgeText: string | null;
  latestCardBadgeTone: 'accent' | 'muted';
}

export function resolveNativeUpdateDisplayState(params: {
  checking: boolean;
  checkError: string | null;
  latest: AndroidReleaseInfo | null;
  latestWeb: WebBundleReleaseInfo | null;
  nativeInfo: NativeAppInfo | null;
  hasNativeUpdate: boolean;
  hasWebUpdate: boolean;
  webOtaSupported: boolean;
  currentWebVersion?: string;
}): NativeUpdateDisplayState {
  const {
    checking,
    checkError,
    latest,
    latestWeb,
    nativeInfo,
    hasNativeUpdate,
    hasWebUpdate,
    webOtaSupported,
    currentWebVersion = APP_WEB_VERSION,
  } = params;

  const latestWebVer = latestWeb ? formatAppVersion(latestWeb.app_version, currentWebVersion) : null;
  const latestNativeVer = latest ? fmtVer(latest.version_name, latest.version_code) : null;
  const webCompatibleWithShell = Boolean(
    nativeInfo &&
      latestWeb &&
      webOtaSupported &&
      nativeInfo.versionCode >= latestWeb.min_native_version_code,
  );
  const webIncompatibleWithShell = Boolean(
    !hasNativeUpdate &&
      !hasWebUpdate &&
      latestWeb &&
      nativeInfo &&
      (!webOtaSupported || nativeInfo.versionCode < latestWeb.min_native_version_code),
  );
  const showUpToDateBadge = Boolean(
    !checking &&
      !checkError &&
      nativeInfo &&
      (latest || latestWeb) &&
      !hasNativeUpdate &&
      !hasWebUpdate &&
      !webIncompatibleWithShell,
  );
  const showWebCurrentPanel = Boolean(
    !checkError && !hasNativeUpdate && !hasWebUpdate && latestWeb && webCompatibleWithShell,
  );

  if (hasNativeUpdate && latest && latestNativeVer) {
    return {
      webCompatibleWithShell,
      webIncompatibleWithShell,
      showUpToDateBadge,
      showWebCurrentPanel,
      latestCardPrimaryText: latestNativeVer,
      latestCardBadgeText: '原生新版本',
      latestCardBadgeTone: 'accent',
      latestCardSecondaryText: latestWeb && latestWebVer
        ? `界面热更包 ${latestWebVer} · ${fmtSize(latestWeb.size_bytes)}`
        : latest.built_at
          ? `构建于 ${fmtTime(latest.built_at)}`
          : null,
      latestCardSecondaryTone: 'muted',
    };
  }

  if (latestWeb && latestWebVer && webCompatibleWithShell) {
    return {
      webCompatibleWithShell,
      webIncompatibleWithShell,
      showUpToDateBadge,
      showWebCurrentPanel,
      latestCardPrimaryText: latestWebVer,
      latestCardBadgeText: `${hasWebUpdate ? '界面热更' : '界面热更新'} · ${fmtSize(latestWeb.size_bytes)}`,
      latestCardBadgeTone: hasWebUpdate ? 'accent' : 'muted',
      latestCardSecondaryText: latestNativeVer
        ? `原生壳最新 ${latestNativeVer}`
        : latestWeb.built_at
          ? `更新于 ${fmtTime(latestWeb.built_at)}`
          : null,
      latestCardSecondaryTone: 'muted',
    };
  }

  if (webIncompatibleWithShell && latestWeb && latestWebVer) {
    return {
      webCompatibleWithShell,
      webIncompatibleWithShell,
      showUpToDateBadge,
      showWebCurrentPanel,
      latestCardPrimaryText: latestNativeVer ?? latestWebVer,
      latestCardBadgeText: '需升级原生壳',
      latestCardBadgeTone: 'accent',
      latestCardSecondaryText: !webOtaSupported
        ? `界面 ${latestWebVer} 需支持热更的原生安装包`
        : `界面 ${latestWebVer} 需原生 build ${latestWeb.min_native_version_code}+`,
      latestCardSecondaryTone: 'accent',
    };
  }

  return {
    webCompatibleWithShell,
    webIncompatibleWithShell,
    showUpToDateBadge,
    showWebCurrentPanel,
    latestCardPrimaryText: latestNativeVer ?? (checking ? '查询中…' : '暂未发布'),
    latestCardBadgeText: null,
    latestCardBadgeTone: 'muted',
    latestCardSecondaryText: latest?.built_at ? `构建于 ${fmtTime(latest.built_at)}` : null,
    latestCardSecondaryTone: 'muted',
  };
}

export function AppUpdateCard({ compact = false, className = '' }: AppUpdateCardProps) {
  const progressId = useId();
  const isNative = isAndroidNativeUpdaterAvailable();
  const [checking, setChecking] = useState(true);
  const [result, setResult] = useState<AppUpdateCheckResult | null>(null);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [ui, setUi] = useState<UpdateUiState>(INITIAL_UI);
  const patchUi = useCallback((patch: Partial<UpdateUiState>) => setUi((prev) => ({ ...prev, ...patch })), []);
  const cancelledRef = useRef(false);
  const checkSeqRef = useRef(0);
  const mountedRef = useRef(true);

  const runCheck = useCallback(async (manual = false) => {
    const seq = ++checkSeqRef.current;
    setChecking(true);
    setCheckError(null);
    if (manual) patchUi({ statusMessage: null });
    try {
      const next = await checkForAppUpdate();
      if (!mountedRef.current || seq !== checkSeqRef.current) return;
      setResult(next);
      setCheckError(next.checkWarning ?? null);
      if (manual && (!next.checkWarning || next.hasUpdate)) {
        const nextWebIncompatible = Boolean(
          next.isNative &&
            !next.hasNativeUpdate &&
            !next.hasWebUpdate &&
            next.latestWeb &&
            next.nativeInfo &&
            (!isWebBundleOtaSupported() || next.nativeInfo.versionCode < next.latestWeb.min_native_version_code),
        );
        patchUi({
          statusMessage: next.isNative
            ? next.updateKind === 'web_hot' && next.latestWeb
              ? `发现界面热更新 ${formatAppVersion(next.latestWeb.app_version, APP_WEB_VERSION)}（${fmtSize(next.latestWeb.size_bytes)}），可 2 秒免重装生效。`
              : next.updateKind === 'native_apk' && next.latest
                ? `发现原生新版本 ${fmtVer(next.latest.version_name, next.latest.version_code)}。`
                : nextWebIncompatible && next.latestWeb
                  ? `最新界面热更新（${formatAppVersion(next.latestWeb.app_version, APP_WEB_VERSION)}）需升级原生客户端后启用。`
                  : !next.available && !next.webAvailable
                    ? '服务端暂未发布可检查的更新包。'
                    : `当前界面 ${formatAppVersion(APP_WEB_VERSION)} 与客户端均已是最新版本。`
            : next.latestWeb && next.latest
              ? `服务端最新界面 ${formatAppVersion(next.latestWeb.app_version, APP_WEB_VERSION)}，Android 安装包 ${fmtVer(next.latest.version_name, next.latest.version_code)}。`
              : next.latestWeb
                ? `已获取到服务端最新界面 ${formatAppVersion(next.latestWeb.app_version, APP_WEB_VERSION)}。`
                : next.available && next.latest
                  ? `已获取到服务端最新版 ${fmtVer(next.latest.version_name, next.latest.version_code)}。`
                  : '服务端暂未发布可检查的更新包。',
        });
      }
    } catch (err) {
      if (mountedRef.current && seq === checkSeqRef.current) {
        setCheckError(err instanceof Error && err.message ? err.message : '检查更新失败，请检查网络后重试');
      }
    } finally {
      if (mountedRef.current && seq === checkSeqRef.current) setChecking(false);
    }
  }, [patchUi]);

  useEffect(() => { mountedRef.current = true; void runCheck(false); return () => { mountedRef.current = false; }; }, [runCheck]);

  useEffect(() => {
    if (!isNative) return;
    return registerUpdateProgressListener((evt) => {
      if (!mountedRef.current) return;
      if (evt.phase === 'downloading') {
        return patchUi({ downloading: true, progress: evt });
      }
      if (evt.phase === 'verifying') {
        return patchUi({ downloading: true, progress: evt, statusMessage: evt.message || '下载完成，正在校验 SHA-256 完整性…' });
      }
      if (evt.phase === 'extracting') {
        return patchUi({ downloading: true, progress: evt, statusMessage: evt.message || '校验通过，正在解压界面资源…' });
      }
      if (evt.phase === 'reloading') {
        return patchUi({ downloading: true, progress: evt, actionError: null, statusMessage: evt.message || '热更新已就绪，正在重载最新界面…' });
      }
      if (evt.phase === 'done') {
        return patchUi({ ...IDLE, actionError: null, statusMessage: evt.message || '界面热更新已完成。' });
      }
      if (evt.phase === 'installing') {
        patchUi({ ...IDLE, permissionRequired: false, actionError: null, statusMessage: evt.message || '校验通过，已调起系统安装程序，请在弹窗中确认安装。' });
      } else if (evt.phase === 'permission_required') {
        patchUi({ ...IDLE, permissionRequired: true, actionError: null, statusMessage: evt.message || '请先开启「允许安装未知来源应用」权限，返回后将自动继续安装。' });
      } else if (evt.phase === 'cancelled') {
        cancelledRef.current = true;
        patchUi({ ...IDLE, statusMessage: evt.message || '已取消更新下载。' });
      } else if (evt.phase === 'error') {
        setUi((prev) => ({
          ...prev,
          ...IDLE,
          lastFailedMode: prev.activeMode ?? prev.lastFailedMode,
          actionError: evt.message || '更新包下载或校验失败，请重试。',
        }));
      }
    });
  }, [isNative, patchUi]);

  useEffect(() => {
    if (!isNative || !ui.permissionRequired || typeof document === 'undefined') return;
    const onVisible = () => {
      if (document.visibilityState !== 'visible') return;
      void getNativeAppInfo().then((info) => {
        if (!mountedRef.current || !info) return;
        setResult((prev) => (prev ? { ...prev, nativeInfo: info } : prev));
        if (info.canRequestPackageInstalls && !info.hasPendingApk) patchUi({ permissionRequired: false });
      });
    };
    document.addEventListener('visibilitychange', onVisible);
    return () => document.removeEventListener('visibilitychange', onVisible);
  }, [isNative, ui.permissionRequired, patchUi]);

  const latest = result?.latest ?? null;
  const latestWeb = result?.latestWeb ?? null;
  const nativeInfo = result?.nativeInfo ?? null;
  const updateKind = result?.updateKind ?? 'none';
  const hasNativeUpdate = Boolean(result?.hasNativeUpdate && latest);
  const hasWebUpdate = Boolean(result?.hasWebUpdate && latestWeb);
  const usingWebBundle = Boolean(nativeInfo?.usingWebBundle);
  const lastRollbackBundleId = nativeInfo?.lastRollbackBundleId ?? null;
  const anyBusy = ui.downloading || ui.resettingWeb;
  const currentWebVer = formatAppVersion(APP_WEB_VERSION);
  const latestWebVer = latestWeb ? formatAppVersion(latestWeb.app_version, APP_WEB_VERSION) : null;
  const currentNativeVer = nativeInfo ? fmtVer(nativeInfo.versionName, nativeInfo.versionCode) : null;
  const latestNativeVer = latest ? fmtVer(latest.version_name, latest.version_code) : null;
  const latestNativeShortVer = latest ? formatAppVersion(latest.version_name, '') : '';
  const webOtaSupported = isNative ? isWebBundleOtaSupported() : false;
  const nativeDisplay = resolveNativeUpdateDisplayState({
    checking,
    checkError,
    latest,
    latestWeb,
    nativeInfo,
    hasNativeUpdate,
    hasWebUpdate,
    webOtaSupported,
  });
  const changelogScrollClass = compact ? 'max-h-44 overflow-y-auto' : '';

  const handleApplyWebHotUpdate = async () => {
    if (!latestWeb || anyBusy) return;
    cancelledRef.current = false;
    patchUi({
      actionError: null,
      lastFailedMode: null,
      permissionRequired: false,
      downloading: true,
      activeMode: 'web',
      progress: { phase: 'downloading', downloadedBytes: 0, totalBytes: latestWeb.size_bytes, percent: 0 },
      statusMessage: '正在下载界面热更新包…',
    });
    const res = await downloadAndApplyWebBundle(latestWeb);
    if (!mountedRef.current) return;
    if (res.code === 'DOWNLOAD_IN_PROGRESS') {
      return patchUi({ statusMessage: res.message || '更新包正在下载中，请稍候。' });
    }
    if (res.ok && res.reloading) {
      return patchUi({
        downloading: true,
        activeMode: 'web',
        progress: { phase: 'reloading', percent: 100 },
        actionError: null,
        statusMessage: res.message || '校验与解压完成，正在无缝重载最新界面…',
      });
    }
    if (res.ok) {
      return patchUi({ ...IDLE, statusMessage: res.message || '界面热更新已完成。' });
    }
    if (cancelledRef.current || res.code === 'CANCELLED' || res.code === 'DOWNLOAD_CANCELLED') {
      return patchUi({ ...IDLE, statusMessage: '已取消热更新下载。' });
    }
    patchUi({
      ...IDLE,
      lastFailedMode: 'web',
      actionError: res.message || '界面热更新失败，请检查网络后重试。',
    });
  };

  const handleDownloadAndInstall = async () => {
    if (!latest || anyBusy) return;
    cancelledRef.current = false;
    patchUi({
      actionError: null,
      lastFailedMode: null,
      permissionRequired: false,
      downloading: true,
      activeMode: 'apk',
      progress: { phase: 'downloading', downloadedBytes: 0, totalBytes: latest.size_bytes, percent: 0 },
      statusMessage: '正在下载安装包…',
    });
    const res = await downloadAndInstallApk(latest);
    if (!mountedRef.current) return;
    if (res.code === 'DOWNLOAD_IN_PROGRESS') return patchUi({ statusMessage: res.message || '更新包正在下载中，请稍候。' });
    if (res.ok) patchUi({ ...IDLE, statusMessage: res.message || '校验通过，已调起系统安装程序，请在弹窗中确认安装。' });
    else if (res.code === 'INSTALL_PERMISSION_REQUIRED' || res.pendingInstall) patchUi({ ...IDLE, permissionRequired: true, statusMessage: res.message || '请先开启「允许安装未知来源应用」权限，返回后将自动继续安装。' });
    else if (cancelledRef.current || res.code === 'CANCELLED' || res.code === 'DOWNLOAD_CANCELLED') patchUi({ ...IDLE, statusMessage: '已取消更新下载。' });
    else patchUi({ ...IDLE, lastFailedMode: 'apk', actionError: res.message || '安装包下载或校验失败，请检查网络后重试。' });
  };

  const handleCancelDownload = async () => {
    cancelledRef.current = true;
    await cancelApkDownload();
    if (mountedRef.current) patchUi({ ...IDLE, statusMessage: '已取消更新下载。' });
  };

  const handleResetWebBundle = async () => {
    if (anyBusy) return;
    patchUi({
      resettingWeb: true,
      actionError: null,
      lastFailedMode: null,
      statusMessage: '正在恢复内置界面…',
    });
    const res = await resetWebBundle();
    if (!mountedRef.current) return;
    if (res.ok && res.reloading) {
      patchUi({ resettingWeb: true, statusMessage: res.message || '已切回内置界面，正在重新加载…' });
      return;
    }
    if (res.ok) {
      patchUi({ resettingWeb: false, statusMessage: res.message || '已恢复内置界面。' });
      void runCheck(false);
      return;
    }
    patchUi({ resettingWeb: false, actionError: res.message || '恢复内置界面失败，请重试。' });
  };

  const handlePermissionAction = async (mode: 'open' | 'install') => {
    patchUi({ busyPermission: true, actionError: null });
    const res = mode === 'open' ? await openInstallPermissionSettings() : await installDownloadedApk();
    if (!mountedRef.current) return;
    if (mode === 'open') {
      patchUi({ busyPermission: false, ...(res.ok ? { statusMessage: '已跳转系统授权页，开启权限后返回本应用即可自动继续安装。' } : { actionError: res.message || '无法打开安装权限设置，请在系统设置中手动开启。' }) });
    } else if (res.ok) patchUi({ busyPermission: false, permissionRequired: false, statusMessage: res.message || '已调起系统安装程序，请在弹窗中确认安装。' });
    else if (res.code === 'INSTALL_PERMISSION_REQUIRED') patchUi({ busyPermission: false, permissionRequired: true, actionError: res.message || '尚未授予「允许安装未知来源应用」权限，请先开启后再试。' });
    else patchUi({ busyPermission: false, actionError: res.message || '调起系统安装程序失败，请重新下载安装包。' });
  };

  const handleRetryAction = () => {
    if (ui.lastFailedMode === 'web' && latestWeb) {
      void handleApplyWebHotUpdate();
      return;
    }
    if (ui.lastFailedMode === 'apk' && latest) {
      void handleDownloadAndInstall();
      return;
    }
    if (hasWebUpdate && latestWeb) void handleApplyWebHotUpdate();
    else if (latest) void handleDownloadAndInstall();
  };

  const phase = ui.progress?.phase;
  const isIndeterminatePhase = phase === 'verifying' || phase === 'extracting' || phase === 'reloading';
  const clampedPercent = !isIndeterminatePhase && typeof ui.progress?.percent === 'number' && ui.progress.percent >= 0
    ? Math.min(100, Math.max(0, Math.round(ui.progress.percent)))
    : undefined;
  const fallbackTotalBytes = ui.activeMode === 'web' ? latestWeb?.size_bytes : latest?.size_bytes;
  const totalBytes = ui.progress?.totalBytes && ui.progress.totalBytes > 0 ? ui.progress.totalBytes : fallbackTotalBytes;
  const progressLabel = phase === 'verifying' ? '正在校验 SHA-256 完整性…'
    : phase === 'extracting' ? '校验通过，正在解压界面资源…'
    : phase === 'reloading' ? '正在无缝重载最新界面…'
    : ui.activeMode === 'web' ? '正在下载界面热更新包…'
    : '正在下载更新包…';
  const progressMeta = phase === 'verifying' ? '校验中'
    : phase === 'extracting' ? '解压中'
    : phase === 'reloading' ? '重载中'
    : totalBytes && ui.progress?.downloadedBytes !== undefined ? `${fmtSize(ui.progress.downloadedBytes)} / ${fmtSize(totalBytes)}${clampedPercent !== undefined ? ` · ${clampedPercent}%` : ''}`
    : clampedPercent !== undefined ? `${clampedPercent}%` : fmtSize(ui.progress?.downloadedBytes);
  const canCancelProgress = phase !== 'extracting' && phase !== 'reloading';
  const canRetryError = Boolean(
    ui.actionError && isNative && !anyBusy &&
      ((ui.lastFailedMode === 'web' && latestWeb) || (ui.lastFailedMode === 'apk' && latest) || (!ui.lastFailedMode && (hasWebUpdate || latest))),
  );
  const showActionsBar = isNative
    ? !ui.downloading && (hasWebUpdate || Boolean(latest) || usingWebBundle)
    : Boolean(latest);

  return (
    <section data-testid="app-update-card" className={`rounded-2xl border border-[#E8E0D5] min-w-0 ${compact ? 'bg-[#FFFDFA] p-4 space-y-3' : 'bg-white p-4 sm:p-5 space-y-4'} ${className}`.trim()}>
      <div className="flex flex-wrap items-start justify-between gap-2.5">
        <div className="flex items-start gap-2.5 min-w-0 flex-1">
          <div className="w-9 h-9 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] flex items-center justify-center text-[#C86D4E] shrink-0">
            <Smartphone className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm sm:text-[15px] font-semibold text-[#2C2520]">{isNative ? '应用版本与在线更新' : '应用版本与 Android 客户端'}</h2>
              {isNative && hasWebUpdate && (
                <span data-testid="app-update-web-hot-badge" className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BBAE] text-[11px] font-semibold text-[#9C4427]">
                  <Zap className="w-3 h-3 shrink-0" aria-hidden="true" /><span>发现界面热更新 · 免重装</span>
                </span>
              )}
              {isNative && hasNativeUpdate && (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F3D8CC] text-[11px] font-semibold text-[#9C4427]">
                  <Sparkles className="w-3 h-3 shrink-0" aria-hidden="true" /><span>发现原生新版本</span>
                </span>
              )}
              {isNative && nativeDisplay.webIncompatibleWithShell && (
                <span data-testid="app-update-shell-upgrade-badge" className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FEF6E7] border border-[#F4DBB0] text-[11px] font-medium text-[#8A5110]">
                  <AlertCircle className="w-3 h-3 shrink-0" aria-hidden="true" /><span>需升级原生壳</span>
                </span>
              )}
              {isNative && nativeDisplay.showUpToDateBadge && (
                <span data-testid="app-update-up-to-date-badge" className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#EBF4EE] border border-[#C7E2D0] text-[11px] font-medium text-[#2F6A44]">
                  <CheckCircle2 className="w-3 h-3 shrink-0" aria-hidden="true" /><span>已是最新</span>
                </span>
              )}
            </div>
            <p className="text-xs text-[#6B5F55] mt-0.5 break-words">
              {isNative
                ? hasWebUpdate
                  ? '仅下载约几百 KB 界面包，2 秒免重装生效，不会重置电池优化与保活权限'
                  : '支持 2 秒免重装界面热更新（不重置电池优化），原生更新直达系统安装器'
                : '查看当前界面版本与最新更新说明，或直接下载潮汐小镇 Android 安装包'}
            </p>
          </div>
        </div>
        <button type="button" data-testid="app-update-check-btn" onClick={() => void runCheck(true)} disabled={checking || anyBusy} className={`${BTN_SECONDARY} hover:text-[#B35B3D] shrink-0`}>
          <RefreshCw className={`w-3.5 h-3.5 shrink-0 ${checking ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
          <span>{checking ? '检查中…' : isNative ? '重新检查' : '检查更新'}</span>
        </button>
      </div>

      {isNative ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          <div className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D9] px-3 py-2.5 min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="text-[11px] text-[#6B5F55]">当前版本</span>
              {usingWebBundle && (
                <span data-testid="app-update-using-web-badge" className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#EBF4EE] border border-[#C7E2D0] text-[10px] font-medium text-[#2F6A44] shrink-0">
                  <Zap className="w-2.5 h-2.5 shrink-0" aria-hidden="true" /><span>热更新运行中</span>
                </span>
              )}
            </div>
            <div data-testid="app-update-current-version" className="text-xs sm:text-sm font-semibold text-[#2C2520] mt-0.5 break-words">
              {currentWebVer}
            </div>
            <div data-testid="app-update-current-native-shell" className="text-[11px] text-[#6B5F55] mt-0.5 break-words">
              {currentNativeVer ? `原生壳 ${currentNativeVer}` : checking ? '原生壳读取中…' : '原生壳版本未知'}
            </div>
          </div>
          <div className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D9] px-3 py-2.5 min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="text-[11px] text-[#6B5F55]">服务端最新</span>
              {nativeDisplay.latestCardBadgeText && (
                <span className={`text-[10px] shrink-0 ${nativeDisplay.latestCardBadgeTone === 'accent' ? 'font-semibold text-[#9C4427]' : 'font-medium text-[#5C5148]'}`}>
                  {nativeDisplay.latestCardBadgeText}
                </span>
              )}
            </div>
            <div data-testid="app-update-latest-version" className="text-xs sm:text-sm font-semibold text-[#2C2520] mt-0.5 break-words">
              {nativeDisplay.latestCardPrimaryText}
            </div>
            {nativeDisplay.latestCardSecondaryText && (
              <div className={`text-[11px] mt-0.5 break-words ${nativeDisplay.latestCardSecondaryTone === 'accent' ? 'font-medium text-[#9C4427]' : 'text-[#6B5F55]'}`}>
                {nativeDisplay.latestCardSecondaryText}
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="space-y-2.5">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            <div className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D9] px-3 py-2.5 min-w-0">
              <div className="text-[11px] text-[#6B5F55]">当前版本</div>
              <div data-testid="app-update-current-version" className="text-xs sm:text-sm font-semibold text-[#2C2520] mt-0.5 break-words">
                {currentWebVer}
              </div>
              <div className="text-[11px] text-[#6B5F55] mt-0.5">网页端实时运行</div>
            </div>
            <div className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D9] px-3 py-2.5 min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="text-[11px] text-[#6B5F55]">服务端最新</span>
                {latestWeb && (
                  <span className="text-[10px] font-medium text-[#5C5148] shrink-0">界面热更 · {fmtSize(latestWeb.size_bytes)}</span>
                )}
              </div>
              <div data-testid="app-update-latest-version" className="text-xs sm:text-sm font-semibold text-[#2C2520] mt-0.5 break-words">
                {latestWebVer ?? (checking ? '查询中…' : currentWebVer)}
              </div>
              <div className="text-[11px] text-[#6B5F55] mt-0.5 break-words">
                {latestWeb ? `更新于 ${fmtTime(latestWeb.built_at)}` : checking ? '查询发布状态中…' : '与当前服务端版本一致'}
              </div>
            </div>
          </div>

          {latestWeb && (
            <div data-testid="app-update-web-current-panel" className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D9] px-3.5 py-3 space-y-1.5 min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[#2C2520]">当前最新界面版本 · {latestWebVer}</span>
                <span className="text-[11px] font-mono text-[#6B5F55]">{fmtSize(latestWeb.size_bytes)} · {fmtTime(latestWeb.built_at)}</span>
              </div>
              {latestWeb.changelog ? (
                <p className={`rounded-lg bg-white border border-[#EFE8DE] px-3 py-2 text-xs text-[#4A4038] leading-relaxed whitespace-pre-line break-words ${changelogScrollClass}`}>
                  {latestWeb.changelog}
                </p>
              ) : (
                <p className="text-xs text-[#6B5F55]">服务端已同步最新界面热更新包。</p>
              )}
            </div>
          )}

          {latest ? (
            <div className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D9] px-3.5 py-2.5 space-y-2 min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="text-[11px] text-[#6B5F55]">Android 原生安装包</div>
                  <div className="text-sm font-semibold text-[#2C2520] mt-0.5 break-words">{latestNativeVer}</div>
                </div>
                <div className="text-xs text-[#5C5148] flex flex-wrap items-center gap-x-3 gap-y-1">
                  <span>大小：{fmtSize(latest.size_bytes)}</span><span>构建：{fmtTime(latest.built_at)}</span>
                </div>
              </div>
              {latest.changelog && (
                latestWeb ? (
                  <details
                    data-testid="app-update-native-apk-details"
                    className="group rounded-lg border border-[#E8E0D5] bg-white/80 text-xs text-[#5C5148] min-w-0"
                  >
                    <summary className={`flex items-center justify-between gap-2 px-2.5 py-1.5 cursor-pointer select-none list-none [&::-webkit-details-marker]:hidden text-[#5C5148] hover:text-[#2C2520] font-medium rounded-lg ${FOCUS_RING}`}>
                      <span className="truncate">查看原生安装包说明 · {latestNativeShortVer}</span>
                      <ChevronDown className="w-3.5 h-3.5 shrink-0 text-[#6B5F55] transition-transform group-open:rotate-180" aria-hidden="true" />
                    </summary>
                    <div className="px-2.5 pb-2.5 pt-1.5 border-t border-[#EFE8DE]">
                      <p className="text-xs text-[#4A4038] leading-relaxed whitespace-pre-line break-words">{latest.changelog}</p>
                    </div>
                  </details>
                ) : (
                  <p className={`rounded-lg bg-white border border-[#EFE8DE] px-3 py-2 text-xs text-[#4A4038] leading-relaxed whitespace-pre-line break-words ${changelogScrollClass}`}>
                    {latest.changelog}
                  </p>
                )
              )}
            </div>
          ) : !checking && !checkError ? (
            <div className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D9] px-3.5 py-3 text-xs text-[#6B5F55]">服务端暂未发布 Android 安装包</div>
          ) : null}
        </div>
      )}

      {isNative && lastRollbackBundleId && (
        <div data-testid="app-update-rollback-notice" className="rounded-xl bg-[#FEF6E7] border border-[#F4DBB0] px-3 py-2.5 flex items-start gap-2 text-xs text-[#8A5110] min-w-0">
          <RotateCcw className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
          <p className="leading-relaxed break-words">上次热更新启动异常，已自动回退到安全版本（无需手动处理，可稍后重试更新）。</p>
        </div>
      )}

      {isNative && hasNativeUpdate && latest && (
        <div data-testid="app-update-native-apk-update-panel" className="rounded-xl bg-[#FCEEE8]/60 border border-[#F0CFC1] px-3.5 py-3 space-y-1.5 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#8F4329]">
              <Sparkles className="w-3.5 h-3.5 shrink-0 text-[#C86D4E]" aria-hidden="true" />
              <span>发现原生安装包新版本 · {latestNativeVer}</span>
            </span>
            <span className="text-[11px] font-mono text-[#7D5445]">{fmtSize(latest.size_bytes)} · {fmtTime(latest.built_at)}</span>
          </div>
          {latest.changelog && (
            <p className={`rounded-lg bg-white/90 border border-[#F0D8CD] px-3 py-2 text-xs text-[#4A4038] leading-relaxed whitespace-pre-line break-words ${changelogScrollClass}`}>
              {latest.changelog}
            </p>
          )}
        </div>
      )}

      {isNative && hasWebUpdate && latestWeb && (
        <div data-testid="app-update-web-hot-panel" className="rounded-xl bg-[#FCEEE8]/70 border border-[#F0CFC1] px-3.5 py-3 space-y-1.5 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#8F4329]">
              <Zap className="w-3.5 h-3.5 shrink-0 text-[#C86D4E]" aria-hidden="true" />
              <span>发现界面热更新 · {latestWebVer}</span>
            </span>
            <span className="text-[11px] font-mono text-[#7D5445]">{fmtSize(latestWeb.size_bytes)} · {fmtTime(latestWeb.built_at)}</span>
          </div>
          <p className="text-xs text-[#6E4435] leading-relaxed break-words">
            约几百 KB、2 秒生效，<strong className="font-semibold text-[#5C3122]">不会重置电池优化与保活权限</strong>。
          </p>
          {latestWeb.changelog && (
            <p className={`rounded-lg bg-white/90 border border-[#F0D8CD] px-2.5 py-2 text-xs text-[#4A4038] leading-relaxed whitespace-pre-line break-words ${changelogScrollClass}`}>
              {latestWeb.changelog}
            </p>
          )}
        </div>
      )}

      {isNative && nativeDisplay.webIncompatibleWithShell && latestWeb && (
        <div data-testid="app-update-shell-incompatible-notice" className="rounded-xl bg-[#FEF6E7] border border-[#F4DBB0] px-3.5 py-3 flex items-start gap-2 text-xs text-[#8A5110] min-w-0">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <div className="min-w-0 space-y-0.5 break-words">
            <div className="font-semibold">需升级原生安装包以支持最新界面热更新（{latestWebVer}）</div>
            <p className="leading-relaxed">
              {!webOtaSupported
                ? '当前原生客户端暂不支持 2 秒免重装界面热更新，请升级至最新 Android 安装包后启用。'
                : `最新界面热更新要求原生客户端达到 build ${latestWeb.min_native_version_code} 及以上（当前为 build ${nativeInfo?.versionCode ?? 0}），升级原生安装包后即可自动启用热更新。`}
            </p>
          </div>
        </div>
      )}

      {isNative && nativeDisplay.showWebCurrentPanel && latestWeb && (
        <div data-testid="app-update-web-current-panel" className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D9] px-3.5 py-3 space-y-2 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-[#2C2520]">当前最新界面版本 · {latestWebVer}</span>
            <span className="text-[11px] font-mono text-[#6B5F55]">{fmtSize(latestWeb.size_bytes)} · 更新于 {fmtTime(latestWeb.built_at)}</span>
          </div>
          {latestWeb.changelog ? (
            <div className="space-y-1">
              <div className="text-[11px] font-medium text-[#6B5F55]">本次改动一览</div>
              <p className={`rounded-lg bg-white border border-[#EFE8DE] px-3 py-2 text-xs text-[#4A4038] leading-relaxed whitespace-pre-line break-words ${changelogScrollClass}`}>
                {latestWeb.changelog}
              </p>
            </div>
          ) : (
            <p className="text-xs text-[#6B5F55]">当前界面热更新包已是最新版本。</p>
          )}
        </div>
      )}

      {isNative && !hasNativeUpdate && latest && (
        latestWeb && nativeDisplay.webCompatibleWithShell ? (
          <details
            data-testid="app-update-native-apk-details"
            className="group rounded-xl border border-[#ECE4D9] bg-[#FAF7F2]/70 text-xs text-[#5C5148] min-w-0"
          >
            <summary className={`flex items-center justify-between gap-2 px-3 py-2 cursor-pointer select-none list-none [&::-webkit-details-marker]:hidden text-[#5C5148] hover:text-[#2C2520] font-medium rounded-xl ${FOCUS_RING}`}>
              <span className="truncate">查看原生安装包信息 · {latestNativeShortVer}</span>
              <ChevronDown className="w-3.5 h-3.5 shrink-0 text-[#6B5F55] transition-transform group-open:rotate-180" aria-hidden="true" />
            </summary>
            <div className="px-3 pb-3 pt-2 border-t border-[#EFE8DE] space-y-1.5">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[#6B5F55]">
                <span>版本：{latestNativeVer}</span>
                <span>安装包大小：{fmtSize(latest.size_bytes)}</span>
                <span>构建时间：{fmtTime(latest.built_at)}</span>
              </div>
              {latest.changelog && (
                <p className="rounded-lg bg-white border border-[#EFE8DE] px-2.5 py-2 text-xs text-[#4A4038] leading-relaxed whitespace-pre-line break-words">
                  {latest.changelog}
                </p>
              )}
            </div>
          </details>
        ) : (
          <div className="space-y-1.5 text-xs text-[#5C5148] min-w-0">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[#6B5F55]">
              <span>安装包大小：{fmtSize(latest.size_bytes)}</span><span>构建时间：{fmtTime(latest.built_at)}</span>
            </div>
            {latest.changelog && <p className={`rounded-xl bg-[#FAF7F2]/80 border border-[#EFE8DE] px-3 py-2 leading-relaxed whitespace-pre-line break-words ${changelogScrollClass}`}>{latest.changelog}</p>}
          </div>
        )
      )}

      {isNative && ui.downloading && (
        <div className="rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] p-3 space-y-2 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <label htmlFor={progressId} className="font-medium text-[#2C2520] inline-flex items-center gap-1.5">
              <Loader2 className="w-3.5 h-3.5 text-[#C86D4E] motion-safe:animate-spin shrink-0" aria-hidden="true" />
              <span>{progressLabel}</span>
            </label>
            <span className="text-[11px] font-mono text-[#6E6259]">{progressMeta}</span>
          </div>
          <progress id={progressId} data-testid="app-update-progress" max={100} value={clampedPercent} className="w-full h-2.5 accent-[#B35B3D]" />
          {canCancelProgress && (
            <div className="flex justify-end">
              <button type="button" onClick={() => void handleCancelDownload()} className={`inline-flex items-center gap-1 min-h-[32px] px-2.5 py-1 rounded-lg bg-white border border-[#E8E0D5] text-xs font-medium text-[#6E6259] hover:border-[#C86D4E] hover:text-[#2C2520] transition-colors cursor-pointer ${FOCUS_RING}`}>
                <X className="w-3.5 h-3.5" aria-hidden="true" /><span>取消</span>
              </button>
            </div>
          )}
        </div>
      )}

      {isNative && ui.permissionRequired && (
        <div className="rounded-xl bg-[#FEF6E7] border border-[#F4DBB0] p-3 space-y-2.5 min-w-0">
          <div className="flex items-start gap-2 text-xs text-[#9A5B13]">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
            <div className="min-w-0 space-y-0.5 break-words">
              <div className="font-semibold">需要开启「允许安装未知来源应用」权限</div>
              <p className="leading-relaxed">更新包已通过 SHA-256 校验，请开启安装权限后返回（将自动继续，也可手动点击立即安装）。</p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" disabled={ui.busyPermission} onClick={() => void handlePermissionAction('open')} className={BTN_PRIMARY}><ExternalLink className="w-3.5 h-3.5 shrink-0" aria-hidden="true" /><span>去开启安装未知应用权限</span></button>
            <button type="button" disabled={ui.busyPermission} onClick={() => void handlePermissionAction('install')} className={`${BTN_SECONDARY} bg-white`}><span>已授权，立即安装</span></button>
          </div>
        </div>
      )}

      {(checkError || ui.actionError) && (
        <div role="alert" className="rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] px-3 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-[#A63530]">
          <div className="flex items-start gap-2 min-w-0 flex-1"><AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" /><span role="alert" className="break-words">{[ui.actionError, checkError].filter(Boolean).join('；')}</span></div>
          {canRetryError && (
            <button type="button" onClick={handleRetryAction} className={`inline-flex items-center gap-1 min-h-[30px] px-2.5 py-1 rounded-lg bg-white border border-[#F3C4C1] text-xs font-medium text-[#A63530] hover:bg-[#FCE8E6] transition-colors cursor-pointer shrink-0 ${FOCUS_RING}`}><span>重试下载</span></button>
          )}
        </div>
      )}

      <div role="status" aria-live="polite" aria-atomic="true" className={ui.statusMessage ? 'text-xs text-[#5C5148] break-words' : 'visually-hidden'}>{ui.statusMessage ?? ''}</div>

      {showActionsBar && (
        <div className="flex flex-wrap items-center gap-2">
          {isNative ? (
            <>
              {updateKind === 'web_hot' && latestWeb && (
                <button type="button" data-testid="app-update-web-hot-btn" onClick={() => void handleApplyWebHotUpdate()} disabled={checking || ui.resettingWeb} className={BTN_PRIMARY}>
                  <Zap className="w-3.5 h-3.5 shrink-0" aria-hidden="true" /><span>2 秒免重装热更新</span>
                </button>
              )}
              {updateKind !== 'web_hot' && latest && (
                <button type="button" data-testid="app-update-install-btn" onClick={() => void handleDownloadAndInstall()} disabled={checking || ui.resettingWeb} className={hasNativeUpdate ? BTN_PRIMARY : BTN_SECONDARY}>
                  <Download className="w-3.5 h-3.5 shrink-0" aria-hidden="true" /><span>{hasNativeUpdate ? '一键下载并安装' : '重新安装当前版'}</span>
                </button>
              )}
              {usingWebBundle && (
                <button type="button" data-testid="app-update-reset-web-btn" onClick={() => void handleResetWebBundle()} disabled={checking || ui.resettingWeb} className={BTN_SECONDARY}>
                  <RotateCcw className={`w-3.5 h-3.5 shrink-0 ${ui.resettingWeb ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
                  <span>{ui.resettingWeb ? '正在恢复…' : '恢复内置界面'}</span>
                </button>
              )}
            </>
          ) : latest ? (
            <a data-testid="app-update-download-link" href={buildApkDownloadUrl(latest)} download={latest.file_name || ''} className={BTN_PRIMARY}><Download className="w-3.5 h-3.5 shrink-0" aria-hidden="true" /><span>下载 Android APK</span></a>
          ) : null}
        </div>
      )}
    </section>
  );
}

export default AppUpdateCard;
