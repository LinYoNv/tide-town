import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { useLocation } from 'react-router-dom';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  BatteryCharging,
  Bell,
  CheckCircle2,
  ExternalLink,
  Info,
  KeyRound,
  Loader2,
  Play,
  RefreshCw,
  Server,
  ShieldCheck,
  Smartphone,
  Square,
  Wifi,
  WifiOff,
  XCircle,
} from 'lucide-react';
import {
  getApiBase,
  getKeepAliveStatus,
  getStoredToken,
  isNativeAuthError,
  isNativeCapacitor,
  isValidBase64UrlToken,
  issueAndroidDeviceToken,
  maskTokenTail,
  normalizeServerUrl,
  openAppDetailsSettings,
  openBatteryOptimizationSettings,
  openNotificationSettings,
  probeServerHealth,
  registerAppResumeListener,
  registerKeepAliveStatusListener,
  requestNotificationPermission,
  setApiBase,
  setStoredToken,
  startService,
  stopService,
  syncNativePushCredentials,
  type KeepAliveStatus,
  type NativeActionResult,
  type ServerHealthResult,
} from '../lib/nativePush';
import { SERVER_PRESETS } from '../lib/serverPresets';
import { AppUpdateCard } from '../components/AppUpdateCard';
import { useAppStore } from '../stores/appStore';

export interface KeepAliveHealthPageProps {
  /** When embedded inside Settings tabs, omit outer full-page top/bottom padding. */
  embedded?: boolean;
}

type BadgeTone = 'ok' | 'warn' | 'error' | 'muted';

interface StatusFeedback {
  tone: 'ok' | 'error' | 'info';
  code?: string;
  message: string;
}

type BrandGuideId = 'xiaomi' | 'huawei' | 'oppo' | 'vivo' | 'generic';

interface BrandGuideStep {
  step: string;
  title: string;
  path: string;
  detail: string;
}

interface AndroidBrandGuide {
  id: BrandGuideId;
  label: string;
  system: string;
  summary: string;
  steps: readonly BrandGuideStep[];
}

const ANDROID_BRAND_GUIDES: readonly AndroidBrandGuide[] = [
  {
    id: 'xiaomi',
    label: '小米 / 红米',
    system: 'HyperOS / MIUI',
    summary: '开启自启动并关闭「神隐模式 / 省电策略」限制，可稳定维持息屏长连接。',
    steps: [
      {
        step: '01',
        title: '允许应用自启动',
        path: '设置 → 应用设置 → 授权管理 → 自启动管理 → 开启「潮汐小镇」',
        detail: '配合原生 BootReceiver，手机重启解锁后无需手动打开 App 即可恢复长连接。',
      },
      {
        step: '02',
        title: '省电策略设为「无限制」',
        path: '设置 → 应用设置 → 应用管理 → 潮汐小镇 → 省电策略 → 选择「无限制」',
        detail: '防止 HyperOS 在息屏 10 分钟后冻结后台网络与定时心跳；也可点击上方「电池优化设置」快速前往。',
      },
      {
        step: '03',
        title: '关闭「暂停未使用应用的活动」',
        path: '应用信息 → 权限管理 / 省电与权限 → 关闭「暂停未使用应用的活动」',
        detail: '避免连续多日未切前台时被系统自动回收通知权限与后台配额。',
      },
      {
        step: '04',
        title: '多任务卡片加锁 + 双通知频道',
        path: '最近任务长按本应用卡片点「锁定」；通知管理保持保活频道静音折叠、聊天频道高优响铃',
        detail: '锁定卡片可避免一键清理误杀；极端情况下 ACK 超时也会自动降级至 ntfy 兜底。',
      },
    ],
  },
  {
    id: 'huawei',
    label: '华为 / 荣耀',
    system: 'HarmonyOS / MagicOS',
    summary: '将应用启动管理改为「手动管理」并勾选三项允许，即可稳定接收主动消息。',
    steps: [
      {
        step: '01',
        title: '应用启动改为「手动管理」',
        path: '设置 → 应用和服务 → 应用启动管理 → 关闭「潮汐小镇」自动管理 → 勾选允许自启动、允许后台活动',
        detail: '这是 HarmonyOS / MagicOS 后台保活最关键的一步，可避免息屏后被强行休眠。',
      },
      {
        step: '02',
        title: '忽略电池优化',
        path: '设置 → 应用和服务 → 权限管理 / 电池优化 → 选择「所有应用」→ 潮汐小镇 → 不允许优化',
        detail: '保证原生 remoteMessaging 前台服务在锁屏与低电量区间不断流。',
      },
      {
        step: '03',
        title: '休眠时始终保持网络连接',
        path: '设置 → 电池 → 更多电池设置 → 开启「休眠时始终保持网络连接」',
        detail: '确保息屏状态下 Wi-Fi 与蜂窝数据不断开，35 秒心跳能够正常收发。',
      },
      {
        step: '04',
        title: '最近任务下拉加锁 + 确认通知横幅',
        path: '多任务界面下拉「潮汐小镇」卡片加锁；通知管理中开启聊天频道横幅与锁屏显示',
        detail: '保活常驻通知可静默折叠，聊天消息频道保持高优先级提醒。',
      },
    ],
  },
  {
    id: 'oppo',
    label: 'OPPO / 一加 / 真我',
    system: 'ColorOS',
    summary: '开启自启动与完全允许后台行为，配合多任务加锁避免一键清理。',
    steps: [
      {
        step: '01',
        title: '允许自启动与关联启动',
        path: '设置 → 应用 → 自启动 → 开启「潮汐小镇」',
        detail: '手机重启后自动拉起原生保活前台服务，不遗漏角色早安问候。',
      },
      {
        step: '02',
        title: '允许完全后台行为',
        path: '设置 → 电池 → 应用耗电管理 → 潮汐小镇 → 开启「允许完全后台行为」与「允许后台活动」',
        detail: '关闭 ColorOS 智能耗电冻结，防止息屏后 WebSocket 心跳中断。',
      },
      {
        step: '03',
        title: '关闭睡眠待机优化（如影响夜间消息）',
        path: '设置 → 电池 → 更多设置 → 视需要关闭「睡眠待机优化」',
        detail: '如希望深夜也能及时收到主动消息，建议关闭对后台网络的深度休眠限制。',
      },
      {
        step: '04',
        title: '多任务卡片锁定 + 通知频道检查',
        path: '最近任务点击应用卡片右上角菜单选择「锁定」；保持聊天频道允许横幅与铃声',
        detail: '防止一键清理终止长连接；若仍离线，服务端将在 20 秒 ACK 超时后自动走 ntfy 补发。',
      },
    ],
  },
  {
    id: 'vivo',
    label: 'vivo / iQOO',
    system: 'OriginOS',
    summary: '一次性配置以下 4 项即可确保息屏、划掉界面与切网后稳定接收主动消息。',
    steps: [
      {
        step: '01',
        title: '允许自启动（重启后自动拉起推送）',
        path: 'i管家 → 应用管理 → 权限管理 → 自启动 → 开启「潮汐小镇」',
        detail: '配合原生 BootReceiver（RECEIVE_BOOT_COMPLETED），手机重启解锁后无需手动打开 App 即可恢复长连接。',
      },
      {
        step: '02',
        title: '允许后台高耗电（关闭电池优化限制）',
        path: '设置 → 电池 → 后台耗电管理 → 潮汐小镇 → 允许后台高耗电',
        detail: '防止 OriginOS 息屏 5 分钟后冻结网络或强杀后台进程；可点上方「电池优化设置」一键直达。',
      },
      {
        step: '03',
        title: '关闭「暂停未使用应用的活动」',
        path: '设置 → 应用与权限 → 应用管理 → 潮汐小镇 → 关闭「暂停未使用应用的活动」',
        detail: '避免系统在数天未打开前台界面时自动回收通知权限与后台服务配额。',
      },
      {
        step: '04',
        title: '多任务卡片加锁 + 确认双通知频道',
        path: '最近任务下拉本应用卡片点击「锁定」；通知管理保持保活频道静音折叠、聊天频道高优响铃',
        detail: '原生服务拆分为 channel_keepalive（静音折叠）与 channel_chat（响铃横幅 + 点击直达 /phone/{charId}）。',
      },
    ],
  },
  {
    id: 'generic',
    label: '原生及其他 Android',
    system: 'Pixel / 三星 One UI / 通用',
    summary: '适用于原生 Android、Pixel、三星 One UI 及其他品牌的通用保活配置步骤。',
    steps: [
      {
        step: '01',
        title: '应用电池用量设为「不受限制」',
        path: '设置 → 应用 → 潮汐小镇 → 应用电池用量 → 选择「不受限制 (Unrestricted)」',
        detail: '豁免 Doze 休眠与自适应电池限制，保证 remoteMessaging 前台服务持续保活。',
      },
      {
        step: '02',
        title: '允许后台数据与不受流量节省限制',
        path: '设置 → 应用 → 潮汐小镇 → 移动数据与 WLAN → 开启「后台数据」和「不受流量节省程序限制」',
        detail: '防止在开启省流量或切网瞬间被系统阻断 WebSocket 重连。',
      },
      {
        step: '03',
        title: '关闭「未使用时暂停应用活动」',
        path: '设置 → 应用 → 潮汐小镇 → 关闭「暂停未使用应用的活动」',
        detail: '防止系统自动撤销通知权限或限制后台启动。',
      },
      {
        step: '04',
        title: '三星 One UI 额外检查「永不休眠应用」',
        path: '设置 → 电池 → 后台使用限制 → 永不自动休眠的应用 → 添加「潮汐小镇」',
        detail: '其他厂商 ROM 同理可在电池白名单中添加本应用；即使极端被杀也有 ntfy 兜底。',
      },
    ],
  },
];

const KEEP_ALIVE_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

function StatusBadge({
  tone,
  label,
  testId,
}: {
  tone: BadgeTone;
  label: string;
  testId?: string;
}) {
  const styles: Record<BadgeTone, string> = {
    ok: 'bg-[#EBF4EE] text-[#2F6A44] border-[#C7E2D0]',
    warn: 'bg-[#FEF6E7] text-[#9A5B13] border-[#F4DBB0]',
    error: 'bg-[#FDF0EF] text-[#A63530] border-[#F3C4C1]',
    muted: 'bg-[#F3EFE8] text-[#6E6259] border-[#E4DDD2]',
  };
  const Icon =
    tone === 'ok'
      ? CheckCircle2
      : tone === 'warn'
        ? AlertTriangle
        : tone === 'error'
          ? XCircle
          : Info;

  return (
    <span
      data-testid={testId}
      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-medium shrink-0 ${styles[tone]}`}
    >
      <Icon className="w-3.5 h-3.5 shrink-0" />
      <span>{label}</span>
    </span>
  );
}

function formatClockTime(epochMs: number | null): string {
  if (!epochMs || !Number.isFinite(epochMs)) return '—';
  try {
    return new Date(epochMs).toLocaleTimeString('zh-CN', { hour12: false });
  } catch {
    return '—';
  }
}

function formatHeartbeatLabel(
  status: KeepAliveStatus | null,
  liveAgoSec: number | null,
): { text: string; tone: BadgeTone; hint: string } {
  if (!status || !status.isNative || !status.pluginAvailable) {
    return {
      text: '仅原生 APK 可用',
      tone: 'muted',
      hint: 'Web 浏览器不包含原生 OkHttp 长连接心跳',
    };
  }
  if (liveAgoSec === null) {
    return {
      text: '尚未收到心跳',
      tone: status.serviceRunning ? 'warn' : 'muted',
      hint: status.serviceRunning
        ? '服务已运行但尚未收到服务端 pong 帧（标准心跳周期 35 秒）'
        : '请先启动原生保活服务并确认服务端连通',
    };
  }
  if (liveAgoSec <= 75) {
    return {
      text: `${liveAgoSec} 秒前`,
      tone: 'ok',
      hint: `上次心跳时间 ${formatClockTime(status.lastHeartbeatAtMs)}（35 秒保活周期正常）`,
    };
  }
  return {
    text: `${liveAgoSec} 秒前（超时告警）`,
    tone: 'warn',
    hint: `距上次心跳已超过 75 秒（上次 ${formatClockTime(status.lastHeartbeatAtMs)}），原生层正在重连或网络受限`,
  };
}

export function KeepAliveHealthPage({ embedded = false }: KeepAliveHealthPageProps) {
  const location = useLocation();
  const pushToast = useAppStore((s) => s.pushToast);

  const [status, setStatus] = useState<KeepAliveStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [actionFeedback, setActionFeedback] = useState<StatusFeedback | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());

  // Server URL & device token config
  const [serverUrlInput, setServerUrlInput] = useState(() => getApiBase());
  const [probeResult, setProbeResult] = useState<ServerHealthResult | null>(null);
  const [probing, setProbing] = useState(false);

  const [storedTokenMask, setStoredTokenMask] = useState<string | null>(() =>
    maskTokenTail(getStoredToken()),
  );
  const [tokenPassword, setTokenPassword] = useState('');
  const [manualTokenInput, setManualTokenInput] = useState('');
  const [showManualToken, setShowManualToken] = useState(false);
  const [issuingToken, setIssuingToken] = useState(false);
  const [tokenFeedback, setTokenFeedback] = useState<StatusFeedback | null>(null);
  const [selectedBrand, setSelectedBrand] = useState<BrandGuideId>('xiaomi');

  const activeBrandGuide = useMemo(
    () => ANDROID_BRAND_GUIDES.find((b) => b.id === selectedBrand) ?? ANDROID_BRAND_GUIDES[0],
    [selectedBrand],
  );

  const mountedRef = useRef(true);
  const serverUrlInputRef = useRef<HTMLInputElement>(null);
  const appUpdateAnchorRef = useRef<HTMLDivElement>(null);

  const isNativeEnv = () => status?.isNative ?? isNativeCapacitor();
  const isWebBrowser = status ? !status.isNative : !isNativeCapacitor();
  const hasServerUrlError =
    actionFeedback?.code === 'MISSING_API_BASE' ||
    actionFeedback?.code === 'INVALID_SERVER_URL';

  const refreshStatus = useCallback(async (showSpinner = false) => {
    if (showSpinner) setLoading(true);
    try {
      const next = await getKeepAliveStatus();
      if (!mountedRef.current) return;
      setStatus(next);
      setNowMs(Date.now());
      setStoredTokenMask(maskTokenTail(getStoredToken()));
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void refreshStatus(true);

    const unsubResume = registerAppResumeListener(() => {
      void refreshStatus(false);
    });
    const unsubStatus = registerKeepAliveStatusListener((next) => {
      if (!mountedRef.current) return;
      setStatus(next);
      setNowMs(Date.now());
    });

    return () => {
      mountedRef.current = false;
      unsubResume();
      unsubStatus();
    };
  }, [refreshStatus]);

  // Smoothly scroll & focus the update card when navigating to /keepalive#app-update
  useEffect(() => {
    if (location.hash !== '#app-update' || typeof window === 'undefined') return;
    const target = appUpdateAnchorRef.current ?? document.getElementById('app-update');
    if (!target) return;
    const reduceMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const frameId = window.requestAnimationFrame(() => {
      if (typeof target.scrollIntoView === 'function') {
        target.scrollIntoView({
          behavior: reduceMotion ? 'auto' : 'smooth',
          block: 'start',
        });
      }
      if (typeof target.focus === 'function') {
        try {
          target.focus({ preventScroll: true });
        } catch {
          target.focus();
        }
      }
    });
    return () => window.cancelAnimationFrame(frameId);
  }, [location.hash, location.key]);

  // Live heartbeat age ticker + periodic re-query ONLY when running inside native APK
  useEffect(() => {
    if (!status?.isNative || !status.pluginAvailable) return;
    const secondTimer = window.setInterval(() => {
      setNowMs(Date.now());
    }, 1000);
    const pollTimer = window.setInterval(() => {
      if (typeof document === 'undefined' || document.visibilityState === 'visible') {
        void refreshStatus(false);
      }
    }, 10_000);
    return () => {
      window.clearInterval(secondTimer);
      window.clearInterval(pollTimer);
    };
  }, [status?.isNative, status?.pluginAvailable, refreshStatus]);

  const liveHeartbeatAgoSec = useMemo(() => {
    if (!status || !status.isNative || !status.pluginAvailable) return null;
    if (status.lastHeartbeatAtMs !== null && status.lastHeartbeatAtMs > 0) {
      return Math.max(0, Math.floor((nowMs - status.lastHeartbeatAtMs) / 1000));
    }
    return status.lastHeartbeatAgoSec;
  }, [status, nowMs]);

  const reportActionResult = useCallback(
    (result: NativeActionResult, fallbackOkMsg: string) => {
      const msg = result.message || (result.ok ? fallbackOkMsg : '操作未成功');
      if (result.ok) {
        setActionFeedback({ tone: 'ok', message: msg });
        pushToast({ type: 'success', message: msg });
      } else {
        setActionFeedback({
          tone: result.code === 'WEB_FALLBACK' ? 'info' : 'error',
          code: result.code,
          message: msg,
        });
        pushToast({
          type: result.code === 'WEB_FALLBACK' ? 'info' : 'error',
          code: result.code,
          message: msg,
        });
      }
    },
    [pushToast],
  );

  const handleNativeAction = async (
    actionKey: string,
    runner: () => Promise<NativeActionResult>,
    fallbackOkMsg: string,
  ) => {
    setBusyAction(actionKey);
    setActionFeedback(null);
    try {
      const result = await runner();
      reportActionResult(result, fallbackOkMsg);
      await refreshStatus(false);
    } finally {
      if (mountedRef.current) setBusyAction(null);
    }
  };

  const handleApplyServerPreset = async (presetUrl: string, label: string) => {
    setServerUrlInput(presetUrl);
    setApiBase(presetUrl);
    setProbeResult(null);
    if (!presetUrl) {
      setActionFeedback({
        tone: 'info',
        message: '已切换为 Web 同源默认地址（留空）；若在手机 APK 内请改选内网/公网预设或 HTTPS 地址。',
      });
      pushToast({ type: 'info', message: '已切换为同源默认地址' });
      return;
    }

    if (isNativeEnv() && getStoredToken()?.trim()) {
      const syncRes = await syncNativePushCredentials({
        serverUrl: presetUrl,
        onlyIfRunningOrError: true,
      });
      if (!mountedRef.current) return;
      if (!syncRes.skipped) {
        await refreshStatus(false);
        if (!mountedRef.current) return;
        if (syncRes.ok) {
          const msg = `已切换至「${label}」（${presetUrl}）并同步热切原生保活服务。`;
          setActionFeedback({ tone: 'ok', message: msg });
          pushToast({ type: 'success', message: `已切换至${label}并同步原生服务` });
        } else {
          const msg = `已切换至「${label}」（${presetUrl}），但热切原生保活服务失败：${syncRes.message || '请点击「启动原生保活服务」手动重启'}`;
          setActionFeedback({ tone: 'error', code: syncRes.code, message: msg });
          pushToast({ type: 'error', code: syncRes.code, message: msg });
        }
        return;
      }
    }

    setActionFeedback({
      tone: 'ok',
      message: `已一键切换并保存为「${label}」（${presetUrl}），可点击「测试连通」实时验证。`,
    });
    pushToast({ type: 'success', message: `已切换至${label}` });
  };

  const handleSaveServerUrl = async () => {
    const trimmed = serverUrlInput.trim();
    if (!trimmed) {
      setApiBase('');
      setProbeResult(null);
      setActionFeedback({
        tone: 'info',
        message: '已清空自定义服务地址，当前回退为同源地址（Web 推荐；APK 请填写完整服务地址）。',
      });
      pushToast({ type: 'info', message: '已恢复默认同源地址' });
      return;
    }
    const check = normalizeServerUrl(trimmed);
    if (!check.ok) {
      setActionFeedback({ tone: 'error', code: 'INVALID_SERVER_URL', message: check.error });
      pushToast({ type: 'error', code: 'INVALID_SERVER_URL', message: check.error });
      return;
    }
    setApiBase(check.url);
    setServerUrlInput(check.url);

    if (isNativeEnv() && getStoredToken()?.trim()) {
      const syncRes = await syncNativePushCredentials({
        serverUrl: check.url,
        onlyIfRunningOrError: true,
      });
      if (!mountedRef.current) return;
      await refreshStatus(false);
      if (!mountedRef.current) return;
      if (!syncRes.skipped) {
        if (syncRes.ok) {
          const msg = `已保存服务端地址并同步热切原生保活服务：${check.url}`;
          setActionFeedback({ tone: 'ok', message: msg });
          pushToast({ type: 'success', message: '服务端地址已保存并同步原生服务' });
        } else {
          const msg = `已保存服务端地址（${check.url}），但原生保活服务热切失败：${syncRes.message || '请点击「启动原生保活服务」手动重启'}`;
          setActionFeedback({ tone: 'error', code: syncRes.code, message: msg });
          pushToast({ type: 'error', code: syncRes.code, message: msg });
        }
        return;
      }
    }

    setActionFeedback({ tone: 'ok', message: `已保存服务端地址：${check.url}` });
    pushToast({ type: 'success', message: '服务端地址已保存' });
  };

  const handleProbeServer = async () => {
    const trimmed = serverUrlInput.trim();
    if (isNativeEnv() && !trimmed) {
      const msg = '请先填写并保存你的服务端地址';
      setProbeResult({ ok: false, latencyMs: 0, error: msg });
      setActionFeedback({ tone: 'error', code: 'MISSING_API_BASE', message: msg });
      pushToast({ type: 'error', code: 'MISSING_API_BASE', message: msg });
      requestAnimationFrame(() => serverUrlInputRef.current?.focus());
      return;
    }
    setProbing(true);
    setProbeResult(null);
    try {
      const res = await probeServerHealth(serverUrlInput);
      if (!mountedRef.current) return;
      setProbeResult(res);
      if (res.ok) {
        pushToast({
          type: 'success',
          message: `服务端连通正常（${res.latencyMs} ms）`,
        });
      } else {
        pushToast({
          type: 'error',
          code: 'HEALTH_PROBE_FAILED',
          message: res.error || '服务端健康检查未通过',
        });
      }
    } finally {
      if (mountedRef.current) setProbing(false);
    }
  };

  const handleIssueToken = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = serverUrlInput.trim();
    if (isNativeEnv() && !trimmed) {
      const msg = '请先填写并保存你的服务端地址';
      setTokenFeedback({ tone: 'error', code: 'MISSING_API_BASE', message: msg });
      setActionFeedback({ tone: 'error', code: 'MISSING_API_BASE', message: msg });
      pushToast({ type: 'error', code: 'MISSING_API_BASE', message: msg });
      requestAnimationFrame(() => serverUrlInputRef.current?.focus());
      return;
    }
    setIssuingToken(true);
    setTokenFeedback(null);
    try {
      const res = await issueAndroidDeviceToken(tokenPassword, serverUrlInput);
      if (!mountedRef.current) return;
      setTokenPassword('');
      if (res.ok) {
        setStoredTokenMask(res.tokenHint);
        if (isNativeEnv()) {
          const targetUrl = serverUrlInput.trim() || getApiBase();
          const syncRes = await syncNativePushCredentials({
            serverUrl: targetUrl,
            token: res.token,
            force: true,
          });
          if (!mountedRef.current) return;
          await refreshStatus(true);
          if (!mountedRef.current) return;
          if (syncRes.ok) {
            const msg = `已签发并同步至原生保活服务（尾号 ${res.tokenHint}），正在重连 WS`;
            setTokenFeedback({ tone: 'ok', message: msg });
            setActionFeedback({ tone: 'ok', message: msg });
            pushToast({ type: 'success', message: msg });
          } else {
            const failReason = syncRes.message || '同步至原生保活服务失败';
            const msg = `已签发设备令牌（尾号 ${res.tokenHint}），但自动同步至原生保活服务失败：${failReason}；请点击「启动原生保活服务」重试。`;
            setTokenFeedback({ tone: 'error', code: syncRes.code, message: msg });
            setActionFeedback({ tone: 'error', code: syncRes.code, message: msg });
            pushToast({ type: 'error', code: syncRes.code, message: msg });
          }
        } else {
          const msg = `已签发 Android 设备令牌（尾号 ${res.tokenHint}）`;
          setTokenFeedback({ tone: 'ok', message: msg });
          pushToast({ type: 'success', message: msg });
        }
      } else {
        setTokenFeedback({ tone: 'error', code: res.code, message: res.message });
        pushToast({ type: 'error', code: res.code, message: res.message });
      }
    } finally {
      if (mountedRef.current) setIssuingToken(false);
    }
  };

  const handleSaveManualToken = async () => {
    const trimmed = manualTokenInput.trim();
    if (!trimmed) {
      setTokenFeedback({
        tone: 'error',
        code: 'EMPTY_TOKEN',
        message: '请粘贴有效的 base64url 设备令牌',
      });
      return;
    }
    if (!isValidBase64UrlToken(trimmed)) {
      setTokenFeedback({
        tone: 'error',
        code: 'INVALID_TOKEN_SHAPE',
        message: '令牌格式不符合 base64url 规范（禁止纯十六进制或过短字符串）',
      });
      return;
    }
    setStoredToken(trimmed);
    const hint = maskTokenTail(trimmed);
    setStoredTokenMask(hint);
    setManualTokenInput('');
    setShowManualToken(false);

    if (isNativeEnv()) {
      const candidateUrl = serverUrlInput.trim() || getApiBase();
      const urlCheck = candidateUrl ? normalizeServerUrl(candidateUrl) : null;
      if (urlCheck?.ok) {
        setBusyAction('sync_manual_token');
        try {
          const syncRes = await syncNativePushCredentials({
            serverUrl: urlCheck.url,
            token: trimmed,
            force: true,
          });
          if (!mountedRef.current) return;
          await refreshStatus(true);
          if (!mountedRef.current) return;
          if (syncRes.ok) {
            const msg = `已保存并同步至原生保活服务（尾号 ${hint}），正在重连 WS`;
            setTokenFeedback({ tone: 'ok', message: msg });
            setActionFeedback({ tone: 'ok', message: msg });
            pushToast({ type: 'success', message: msg });
          } else {
            const failReason = syncRes.message || '同步至原生保活服务失败';
            const msg = `已保存设备令牌（尾号 ${hint}），但同步至原生保活服务失败：${failReason}；请点击「启动原生保活服务」重试。`;
            setTokenFeedback({ tone: 'error', code: syncRes.code, message: msg });
            setActionFeedback({ tone: 'error', code: syncRes.code, message: msg });
            pushToast({ type: 'error', code: syncRes.code, message: msg });
          }
        } finally {
          if (mountedRef.current) setBusyAction(null);
        }
        return;
      }
      const msg = `已保存设备令牌（尾号 ${hint}），请填写并保存有效服务端地址后再同步启动原生保活服务。`;
      setTokenFeedback({ tone: 'info', message: msg });
      pushToast({ type: 'info', message: '设备令牌已保存，待配置服务端地址' });
      return;
    }

    setTokenFeedback({ tone: 'ok', message: `已保存设备令牌（尾号 ${hint}）` });
    pushToast({ type: 'success', message: '设备令牌已保存' });
  };

  const handleClearToken = () => {
    setStoredToken(null);
    setStoredTokenMask(null);
    setTokenFeedback({ tone: 'info', message: '已清除本机保存的设备令牌' });
  };

  const handleStartNativeService = async () => {
    const explicitUrl = serverUrlInput.trim() || getApiBase();
    if (isNativeEnv() && !explicitUrl) {
      const msg = '请先填写并保存你的服务端地址';
      setActionFeedback({ tone: 'error', code: 'MISSING_API_BASE', message: msg });
      pushToast({ type: 'error', code: 'MISSING_API_BASE', message: msg });
      requestAnimationFrame(() => serverUrlInputRef.current?.focus());
      return;
    }
    const candidateUrl =
      explicitUrl ||
      (typeof window !== 'undefined' && /^https?:$/i.test(window.location.protocol)
        ? window.location.origin
        : '');
    const token = getStoredToken() ?? '';
    await handleNativeAction(
      'start_service',
      () => startService(candidateUrl, token),
      '已请求启动原生远程消息保活服务',
    );
  };

  // Compute strictly honest overall readiness (never green on Web or partial state)
  const readiness = useMemo(() => {
    if (!status) {
      return {
        tone: 'muted' as BadgeTone,
        title: '正在检测保活状态…',
        detail: '等待实时读取原生插件状态。',
      };
    }
    if (!status.isNative) {
      return {
        tone: 'muted' as BadgeTone,
        title: '当前为 Web 浏览器环境（降级只读模式）',
        detail:
          'Android 16 原生 remoteMessaging 前台服务仅在 Capacitor 8 APK 内可用；Web 阶段请使用自建 ntfy 接收锁屏推送，可在此预先配置服务端地址与 Android 设备令牌。',
      };
    }
    if (!status.pluginAvailable) {
      return {
        tone: 'error' as BadgeTone,
        title: '原生 CompanionPush 插件未就绪',
        detail:
          status.lastError ||
          '检测到 Capacitor 原生容器，但尚未注册 CompanionPush 插件，无法读取系统权限或启动前台保活服务。',
      };
    }
    if (status.foregroundServiceType?.toLowerCase() === 'datasync') {
      return {
        tone: 'error' as BadgeTone,
        title: '检测到违规前台服务类型 dataSync',
        detail:
          'Android 15/16 严禁使用 dataSync（6 小时强杀配额且禁开机自启），必须使用 remoteMessaging！',
      };
    }

    const pending: string[] = [];
    if (status.notificationsEnabled !== true) pending.push('系统通知权限');
    if (status.batteryOptimizationIgnored !== true) pending.push('电池优化豁免');
    if (!status.serviceRunning) pending.push('原生保活服务');
    if (!status.wsConnected) pending.push('原生 OkHttp WS 连接');

    if (pending.length === 0) {
      return {
        tone: 'ok' as BadgeTone,
        title: 'Android 16 原生推送保活已全部就绪',
        detail: `前台服务（${status.foregroundServiceType || 'remoteMessaging'}）运行中，OkHttp WS 已连接，锁屏/划掉 UI 后可稳定接收主动消息。`,
      };
    }
    return {
      tone: 'warn' as BadgeTone,
      title: `还有 ${pending.length} 项保活条件未通过`,
      detail: `待处理：${pending.join('、')}。请按下方卡片逐项开启，返回本页后会自动刷新真实状态。`,
    };
  }, [status]);

  const notifBadge: { tone: BadgeTone; label: string } = !status?.isNative
    ? { tone: 'muted', label: 'Web 不可检测' }
    : !status.pluginAvailable || status.notificationsEnabled === null
      ? { tone: 'warn', label: '未获取到真实状态' }
      : status.notificationsEnabled
        ? { tone: 'ok', label: '已授权' }
        : { tone: 'error', label: '未授权' };

  const batteryBadge: { tone: BadgeTone; label: string } = !status?.isNative
    ? { tone: 'muted', label: 'Web 不可检测' }
    : !status.pluginAvailable || status.batteryOptimizationIgnored === null
      ? { tone: 'warn', label: '未获取到真实状态' }
      : status.batteryOptimizationIgnored
        ? { tone: 'ok', label: '已豁免优化' }
        : { tone: 'error', label: '受省电限制' };

  const serviceBadge: { tone: BadgeTone; label: string } = !status?.isNative
    ? { tone: 'muted', label: '仅 APK 可用' }
    : !status.pluginAvailable
      ? { tone: 'error', label: '插件未注册' }
      : status.serviceRunning
        ? { tone: 'ok', label: '运行中' }
        : { tone: 'warn', label: '未启动' };

  const wsBadge: { tone: BadgeTone; label: string } = !status?.isNative
    ? { tone: 'muted', label: '仅 APK 可用' }
    : !status.pluginAvailable
      ? { tone: 'error', label: '插件未注册' }
      : status.wsState === 'connected'
        ? { tone: 'ok', label: '已连接' }
        : status.wsState === 'connecting' || status.wsState === 'reconnecting'
          ? { tone: 'warn', label: status.wsState === 'reconnecting' ? '重连中' : '连接中' }
          : { tone: 'error', label: '未连接' };

  const heartbeatView = formatHeartbeatLabel(status, liveHeartbeatAgoSec);

  const containerClass = embedded
    ? isWebBrowser
      ? 'space-y-4'
      : 'space-y-5'
    : `max-w-4xl mx-auto px-4 sm:px-6 py-5 sm:py-7 ${isWebBrowser ? 'space-y-4 sm:space-y-5' : 'space-y-5'}`;

  return (
    <div
      data-testid="keep-alive-health-page"
      className={containerClass}
      style={
        embedded
          ? undefined
          : {
              paddingTop: 'max(1.25rem, var(--sat))',
              paddingBottom: 'max(1.75rem, var(--sab))',
            }
      }
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <div className="w-9 h-9 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] flex items-center justify-center text-[#C86D4E] shrink-0">
              <ShieldCheck className="w-5 h-5" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <h1 className="text-lg sm:text-xl font-semibold text-[#2C2520] leading-tight">
                应用更新与保活诊断
              </h1>
              <p className="text-xs text-[#6E6259] mt-0.5">
                统一管理 2 秒免重装界面热更新、原生安装包更新，以及 Android 16 推送保活实时体检
              </p>
            </div>
          </div>
        </div>

        <button
          type="button"
          data-testid="keepalive-refresh-btn"
          onClick={() => void refreshStatus(true)}
          disabled={loading}
          className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-medium text-[#2C2520] hover:border-[#C86D4E] hover:text-[#B35B3D] disabled:opacity-60 transition-colors cursor-pointer ${KEEP_ALIVE_FOCUS_RING}`}
        >
          <RefreshCw
            className={`w-3.5 h-3.5 ${loading ? 'motion-safe:animate-spin' : ''}`}
            aria-hidden="true"
          />
          <span>{loading ? '检测中…' : '立即重新体检'}</span>
        </button>
      </div>

      {/* Environment & Overall Readiness Banner */}
      <section
        data-testid="keepalive-env-banner"
        className={`rounded-2xl border ${isWebBrowser ? 'p-3.5 sm:p-4' : 'p-4 sm:p-5'} ${
          readiness.tone === 'ok'
            ? 'bg-[#F3FAF5] border-[#C7E2D0]'
            : readiness.tone === 'warn'
              ? 'bg-[#FFFBF2] border-[#F4DBB0]'
              : readiness.tone === 'error'
                ? 'bg-[#FDF4F3] border-[#F3C4C1]'
                : 'bg-white border-[#E8E0D5]'
        }`}
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 flex-1 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge
                tone={readiness.tone}
                label={
                  status?.isNative
                    ? `原生容器 · ${status.platform.toUpperCase()}${status.androidApiLevel ? ` (API ${status.androidApiLevel})` : ''}`
                    : 'Web 浏览器'
                }
                testId="keepalive-platform-badge"
              />
              {status?.foregroundServiceType && (
                <span
                  data-testid="keepalive-fgs-type"
                  className="inline-flex items-center px-2 py-0.5 rounded-md bg-[#FAF7F2] border border-[#E8E0D5] font-mono text-[11px] text-[#6E6259]"
                >
                  FGS: {status.foregroundServiceType}
                </span>
              )}
              <span className="text-[11px] text-[#9C8F84]">
                上次检测：{formatClockTime(status?.checkedAtMs ?? null)}
              </span>
            </div>
            <h2 className="text-sm sm:text-[15px] font-semibold text-[#2C2520] pt-1">
              {readiness.title}
            </h2>
            <p className="text-xs text-[#6E6259] leading-relaxed">{readiness.detail}</p>
          </div>
        </div>

        {status?.lastError && (
          <div
            data-testid="keepalive-last-error"
            className="mt-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5 rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] px-3 py-2.5 text-xs text-[#A63530]"
          >
            <div className="flex items-start gap-2 min-w-0 flex-1">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span className="min-w-0 break-words [overflow-wrap:anywhere]">
                原生上报异常：{status.lastError}
              </span>
            </div>
            {isNativeAuthError(status.lastError) && storedTokenMask && (
              <button
                type="button"
                data-testid="keepalive-resync-token-btn"
                disabled={busyAction !== null}
                onClick={() => void handleStartNativeService()}
                className="inline-flex items-center justify-center gap-1.5 self-start sm:self-center max-w-full px-3 py-1.5 rounded-lg bg-[#A63530] hover:bg-[#8E2B27] text-white text-xs font-medium disabled:opacity-60 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#8E2B27] cursor-pointer shrink-0"
              >
                {busyAction === 'start_service' ? (
                  <Loader2
                    className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0"
                    aria-hidden="true"
                  />
                ) : (
                  <RefreshCw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                )}
                <span className="whitespace-normal text-left">同步当前令牌并重连</span>
              </button>
            )}
          </div>
        )}

        {actionFeedback && (
          <div
            data-testid="keepalive-action-feedback"
            role={actionFeedback.tone === 'error' ? 'alert' : 'status'}
            className={`mt-3 flex items-start gap-2 rounded-xl border px-3 py-2 text-xs ${
              actionFeedback.tone === 'ok'
                ? 'bg-[#EBF4EE] border-[#C7E2D0] text-[#2F6A44]'
                : actionFeedback.tone === 'error'
                  ? 'bg-[#FDF0EF] border-[#F3C4C1] text-[#A63530]'
                  : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259]'
            }`}
          >
            {actionFeedback.tone === 'ok' ? (
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
            ) : actionFeedback.tone === 'error' ? (
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            ) : (
              <Info className="w-4 h-4 shrink-0 mt-0.5" />
            )}
            <div className="min-w-0 break-words">
              {actionFeedback.code && (
                <span className="font-mono font-semibold mr-1.5">[{actionFeedback.code}]</span>
              )}
              <span>{actionFeedback.message}</span>
            </div>
          </div>
        )}
      </section>

      {/* App Version & In-App OTA Update Card */}
      <div
        id="app-update"
        ref={appUpdateAnchorRef}
        tabIndex={-1}
        className={`scroll-mt-20 rounded-2xl focus:outline-none ${KEEP_ALIVE_FOCUS_RING}`}
      >
        <AppUpdateCard />
      </div>

      {/* Four Real-Time Diagnostic Cards */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-4" aria-label="保活状态体检项">
        {/* 1. System Notification Permission */}
        <div
          data-testid="keepalive-status-notifications"
          className="bg-white border border-[#E8E0D5] rounded-2xl p-4 sm:p-5 flex flex-col justify-between gap-4"
        >
          <div className="space-y-2">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Bell className="w-4 h-4 text-[#C86D4E] shrink-0" />
                <h3 className="text-sm font-semibold text-[#2C2520] truncate">
                  系统通知权限
                </h3>
              </div>
              <StatusBadge
                tone={notifBadge.tone}
                label={notifBadge.label}
                testId="keepalive-notifications-badge"
              />
            </div>
            <p className="text-xs text-[#6E6259] leading-relaxed">
              对应 Android 13–16 <code className="font-mono text-[11px]">POST_NOTIFICATIONS</code>{' '}
              与应用通知总开关。授权后可分别管理静音保活频道（<code className="font-mono text-[11px]">channel_keepalive</code>）与高优聊天弹窗频道（<code className="font-mono text-[11px]">channel_chat</code>）。
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              data-testid="keepalive-request-notif-btn"
              disabled={busyAction !== null}
              onClick={() =>
                void handleNativeAction(
                  'request_notif',
                  requestNotificationPermission,
                  '已发起系统通知权限授权',
                )
              }
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-xs font-medium text-[#B35B3D] hover:bg-[#F9E3D8] disabled:opacity-60 transition-colors cursor-pointer ${KEEP_ALIVE_FOCUS_RING}`}
            >
              {busyAction === 'request_notif' ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <Bell className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>申请通知权限</span>
            </button>
            <button
              type="button"
              data-testid="keepalive-open-notif-settings-btn"
              disabled={busyAction !== null}
              onClick={() =>
                void handleNativeAction(
                  'open_notif',
                  openNotificationSettings,
                  '已跳转系统通知设置',
                )
              }
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] hover:border-[#C86D4E] disabled:opacity-60 transition-colors cursor-pointer ${KEEP_ALIVE_FOCUS_RING}`}
            >
              <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
              <span>系统通知设置</span>
            </button>
          </div>
        </div>

        {/* 2. Battery Optimization Exemption */}
        <div
          data-testid="keepalive-status-battery"
          className="bg-white border border-[#E8E0D5] rounded-2xl p-4 sm:p-5 flex flex-col justify-between gap-4"
        >
          <div className="space-y-2">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <BatteryCharging className="w-4 h-4 text-[#5E836D] shrink-0" />
                <h3 className="text-sm font-semibold text-[#2C2520] truncate">
                  电池优化豁免
                </h3>
              </div>
              <StatusBadge
                tone={batteryBadge.tone}
                label={batteryBadge.label}
                testId="keepalive-battery-badge"
              />
            </div>
            <p className="text-xs text-[#6E6259] leading-relaxed">
              实时查询系统 <code className="font-mono text-[11px]">isIgnoringBatteryOptimizations</code>。各品牌 Android 系统（HyperOS / HarmonyOS / ColorOS / OriginOS 等）默认可能在息屏后冻结后台网络，建议豁免电池优化并允许后台运行。
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              data-testid="keepalive-open-battery-settings-btn"
              disabled={busyAction !== null}
              onClick={() =>
                void handleNativeAction(
                  'open_battery',
                  openBatteryOptimizationSettings,
                  '已跳转电池优化设置',
                )
              }
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-xs font-medium text-[#B35B3D] hover:bg-[#F9E3D8] disabled:opacity-60 transition-colors cursor-pointer ${KEEP_ALIVE_FOCUS_RING}`}
            >
              {busyAction === 'open_battery' ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>前往电池优化设置</span>
            </button>
          </div>
        </div>

        {/* 3. Native Foreground Service (remoteMessaging) */}
        <div
          data-testid="keepalive-status-service"
          className="bg-white border border-[#E8E0D5] rounded-2xl p-4 sm:p-5 flex flex-col justify-between gap-4"
        >
          <div className="space-y-2">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Smartphone className="w-4 h-4 text-[#C86D4E] shrink-0" />
                <h3 className="text-sm font-semibold text-[#2C2520] truncate">
                  原生保活前台服务
                </h3>
              </div>
              <StatusBadge
                tone={serviceBadge.tone}
                label={serviceBadge.label}
                testId="keepalive-service-badge"
              />
            </div>
            <p className="text-xs text-[#6E6259] leading-relaxed">
              独立运行于原生 Kotlin <code className="font-mono text-[11px]">CompanionPushService</code>（<code className="font-mono text-[11px]">remoteMessaging</code>，严禁 <code className="font-mono text-[11px]">dataSync</code>），划掉 WebView 界面后依然常驻接收主动消息。
            </p>
            {status?.serverUrl && (
              <div className="text-[11px] text-[#6E6259] bg-[#FAF7F2] border border-[#EFE8DC] rounded-lg px-2.5 py-1.5 font-mono truncate">
                目标服务：{status.serverUrl}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              data-testid="keepalive-start-service-btn"
              disabled={busyAction !== null}
              onClick={() => void handleStartNativeService()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B35B3D] disabled:opacity-60 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
            >
              {busyAction === 'start_service' ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>启动原生保活服务</span>
            </button>
            <button
              type="button"
              data-testid="keepalive-stop-service-btn"
              disabled={busyAction !== null}
              onClick={() =>
                void handleNativeAction('stop_service', stopService, '已停止原生保活服务')
              }
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#6E6259] hover:text-[#A63530] hover:border-[#F3C4C1] disabled:opacity-60 transition-colors cursor-pointer ${KEEP_ALIVE_FOCUS_RING}`}
            >
              {busyAction === 'stop_service' ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <Square className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>停止服务</span>
            </button>
          </div>
        </div>

        {/* 4. Native OkHttp WebSocket & Heartbeat Seconds */}
        <div
          data-testid="keepalive-status-ws"
          className="bg-white border border-[#E8E0D5] rounded-2xl p-4 sm:p-5 flex flex-col justify-between gap-4"
        >
          <div className="space-y-2.5">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                {status?.wsConnected ? (
                  <Wifi className="w-4 h-4 text-[#2F6A44] shrink-0" />
                ) : (
                  <WifiOff className="w-4 h-4 text-[#9C8F84] shrink-0" />
                )}
                <h3 className="text-sm font-semibold text-[#2C2520] truncate">
                  原生 OkHttp WS 与心跳
                </h3>
              </div>
              <StatusBadge
                tone={wsBadge.tone}
                label={wsBadge.label}
                testId="keepalive-ws-badge"
              />
            </div>

            <div className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] p-3 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs text-[#6E6259]">
                  <Activity className="w-3.5 h-3.5 text-[#C86D4E]" />
                  最近心跳间隔
                </span>
                <span
                  data-testid="keepalive-heartbeat-sec"
                  className={`text-xs font-semibold font-mono ${
                    heartbeatView.tone === 'ok'
                      ? 'text-[#2F6A44]'
                      : heartbeatView.tone === 'warn'
                        ? 'text-[#9A5B13]'
                        : 'text-[#6E6259]'
                  }`}
                >
                  {heartbeatView.text}
                </span>
              </div>
              <p className="text-[11px] text-[#9C8F84] leading-relaxed">{heartbeatView.hint}</p>
              {status?.lastAckMsgId && (
                <div
                  data-testid="keepalive-last-ack"
                  className="pt-1 border-t border-[#EAE2D6] text-[11px] text-[#6E6259] flex items-center justify-between gap-2"
                >
                  <span>最近推送 ACK</span>
                  <span className="font-mono truncate">
                    #{status.lastAckMsgId} · {formatClockTime(status.lastAckAtMs)}
                  </span>
                </div>
              )}
            </div>
          </div>

          <div className="text-[11px] text-[#9C8F84]">
            通道：<code className="font-mono">WS /api/ws?client=android_apk</code> · 35 秒心跳 · 切网自动重连 · ACK 超时自动降级 <code className="font-mono">ntfy</code>
          </div>
        </div>
      </section>

      {/* Server URL & Android Device Token Config */}
      <section
        data-testid="keepalive-server-config"
        className="bg-white border border-[#E8E0D5] rounded-2xl p-4 sm:p-5 space-y-5"
      >
        <div className="flex items-center gap-2">
          <Server className="w-4 h-4 text-[#C86D4E] shrink-0" />
          <h2 className="text-sm sm:text-[15px] font-semibold text-[#2C2520]">
            本机服务端连接地址与设备令牌
          </h2>
        </div>

        {/* Server URL row */}
        <div className="space-y-2.5">
          <label
            htmlFor="keepalive-server-url-input"
            className="block text-xs font-medium text-[#6E6259]"
          >
            服务端地址（支持填写自托管 HTTPS / 内网地址；Web 同源访问可留空）
          </label>

          {/* Quick Channel Switch Presets */}
          <div className="flex flex-wrap items-center gap-2">
            {SERVER_PRESETS.length > 0 && (
              <div
                role="group"
                aria-label="快捷切换服务器地址"
                data-testid="keepalive-server-presets"
                className="flex flex-wrap items-center gap-2 max-w-full"
              >
                {SERVER_PRESETS.map((preset) => {
                  const normalizedCurrent = serverUrlInput.trim().replace(/\/+$/, '');
                  const isActive = normalizedCurrent === preset.url;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      data-testid={`keepalive-preset-${preset.id}`}
                      aria-pressed={isActive}
                      title={preset.desc}
                      onClick={() => void handleApplyServerPreset(preset.url, preset.label)}
                      className={`inline-flex flex-wrap items-center gap-1.5 max-w-full px-3 py-1.5 rounded-xl border text-xs motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] ${
                        isActive
                          ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] font-semibold'
                          : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#2C2520] hover:border-[#C86D4E] hover:bg-white'
                      }`}
                    >
                      {isActive && (
                        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      )}
                      <span>{preset.label}</span>
                      <span className="font-mono text-[11px] opacity-80 break-all">
                        {preset.url}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
            <button
              type="button"
              data-testid="keepalive-preset-same-origin"
              aria-pressed={serverUrlInput.trim() === ''}
              onClick={() => void handleApplyServerPreset('', 'Web 同源默认')}
              className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl border text-xs motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] ${
                serverUrlInput.trim() === ''
                  ? 'bg-[#EEF5F0] border-[#5E836D] text-[#2F6A44] font-semibold'
                  : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:border-[#C86D4E] hover:text-[#2C2520]'
              }`}
            >
              <span>Web 同源（留空）</span>
            </button>
          </div>

          <p className="text-[11px] text-[#7C7066] leading-relaxed">
            <strong className="text-[#5A4F47]">自定义 HTTPS 地址提示：</strong>
            如已配置反向代理或自有域名 HTTPS（例如{' '}
            <code className="font-mono text-[11px]">https://town.example.com</code>
            ），可直接填入下方输入框并点击「保存地址」，Android 16 原生客户端优先支持 HTTPS 加密通道。
          </p>

          <div className="flex flex-col sm:flex-row gap-2">
            <input
              ref={serverUrlInputRef}
              id="keepalive-server-url-input"
              data-testid="keepalive-server-url-input"
              type="url"
              inputMode="url"
              autoCapitalize="none"
              autoCorrect="off"
              spellCheck={false}
              aria-invalid={hasServerUrlError ? true : undefined}
              value={serverUrlInput}
              onChange={(e) => {
                setServerUrlInput(e.target.value);
                if (hasServerUrlError) setActionFeedback(null);
              }}
              placeholder="例如 https://town.example.com（Web 同源可留空）"
              className="flex-1 min-w-0 px-3.5 py-2.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] motion-safe:transition-colors"
            />
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                data-testid="keepalive-probe-btn"
                disabled={probing}
                onClick={() => void handleProbeServer()}
                className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] hover:border-[#C86D4E] disabled:opacity-60 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
              >
                {probing ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Activity className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>测试连通</span>
              </button>
              <button
                type="button"
                data-testid="keepalive-save-url-btn"
                onClick={() => void handleSaveServerUrl()}
                className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B35B3D] motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
              >
                <span>保存地址</span>
              </button>
            </div>
          </div>

          {probeResult && (
            <div
              data-testid="keepalive-probe-result"
              className={`rounded-xl border px-3 py-2 text-xs flex items-center gap-2 ${
                probeResult.ok
                  ? 'bg-[#EBF4EE] border-[#C7E2D0] text-[#2F6A44]'
                  : 'bg-[#FDF0EF] border-[#F3C4C1] text-[#A63530]'
              }`}
            >
              {probeResult.ok ? (
                <CheckCircle2 className="w-4 h-4 shrink-0" />
              ) : (
                <AlertCircle className="w-4 h-4 shrink-0" />
              )}
              <span className="min-w-0 break-words">
                {probeResult.ok
                  ? `连通成功（HTTP ${probeResult.status ?? 200} · ${probeResult.latencyMs} ms${probeResult.version ? ` · v${probeResult.version}` : ''}${probeResult.db ? ` · DB ${probeResult.db}` : ''}）`
                  : `连通失败：${probeResult.error || '未知错误'}`}
              </span>
            </div>
          )}
        </div>

        {/* Device Token Section */}
        <div
          data-testid="keepalive-token-section"
          className="pt-4 border-t border-[#F2ECE3] space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <KeyRound className="w-4 h-4 text-[#5E836D] shrink-0" />
              <span className="text-xs font-semibold text-[#2C2520]">
                原生 WS 独立认证令牌（base64url）
              </span>
            </div>
            <div className="flex items-center gap-2">
              <StatusBadge
                tone={storedTokenMask ? 'ok' : 'warn'}
                label={storedTokenMask ? `已配置 ${storedTokenMask}` : '尚未配置令牌'}
                testId="keepalive-token-badge"
              />
              {storedTokenMask && (
                <button
                  type="button"
                  data-testid="keepalive-clear-token-btn"
                  onClick={handleClearToken}
                  className={`text-[11px] text-[#9C8F84] hover:text-[#A63530] underline rounded-md cursor-pointer ${KEEP_ALIVE_FOCUS_RING}`}
                >
                  清除
                </button>
              )}
            </div>
          </div>

          <p className="text-xs text-[#6E6259] leading-relaxed">
            原生 Kotlin <code className="font-mono text-[11px]">OkHttp WebSocket</code> 脱离 WebView 独立运行，无法读取浏览器 HttpOnly Cookie；请通过访问密码签发一枚专属 <code className="font-mono text-[11px]">android_apk</code> 设备令牌供后台长连接使用（页面永不回显明文）。
          </p>

          <form onSubmit={handleIssueToken} className="flex flex-col sm:flex-row gap-2">
            <input
              type="password"
              aria-label="小镇访问密码"
              data-testid="keepalive-token-password-input"
              autoComplete="current-password"
              value={tokenPassword}
              onChange={(e) => setTokenPassword(e.target.value)}
              placeholder="输入小镇访问密码，签发 30 天 android_apk 令牌"
              className="flex-1 min-w-0 px-3.5 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
            />
            <button
              type="submit"
              data-testid="keepalive-issue-token-btn"
              disabled={issuingToken || !tokenPassword}
              className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#5E836D] text-white text-xs font-medium hover:bg-[#4E705C] disabled:opacity-60 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer shrink-0"
            >
              {issuingToken ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <KeyRound className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>签发设备令牌</span>
            </button>
          </form>

          <div>
            <button
              type="button"
              onClick={() => setShowManualToken((prev) => !prev)}
              className={`text-[11px] text-[#6E6259] hover:text-[#C86D4E] underline rounded-md cursor-pointer ${KEEP_ALIVE_FOCUS_RING}`}
            >
              {showManualToken ? '收起手动粘贴令牌' : '已有 base64url 设备令牌？手动粘贴'}
            </button>

            {showManualToken && (
              <div className="mt-2 flex flex-col sm:flex-row gap-2">
                <input
                  type="password"
                  aria-label="手动粘贴 base64url 设备令牌"
                  data-testid="keepalive-manual-token-input"
                  value={manualTokenInput}
                  onChange={(e) => setManualTokenInput(e.target.value)}
                  placeholder="粘贴 base64url 设备令牌"
                  className="flex-1 min-w-0 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                />
                <button
                  type="button"
                  data-testid="keepalive-save-manual-token-btn"
                  disabled={busyAction !== null}
                  onClick={() => void handleSaveManualToken()}
                  className="px-3.5 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] hover:border-[#C86D4E] disabled:opacity-60 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer shrink-0"
                >
                  保存令牌
                </button>
              </div>
            )}
          </div>

          {tokenFeedback && (
            <div
              data-testid="keepalive-token-feedback"
              role={tokenFeedback.tone === 'error' ? 'alert' : 'status'}
              className={`rounded-xl border px-3 py-2 text-xs flex items-center gap-2 ${
                tokenFeedback.tone === 'ok'
                  ? 'bg-[#EBF4EE] border-[#C7E2D0] text-[#2F6A44]'
                  : tokenFeedback.tone === 'error'
                    ? 'bg-[#FDF0EF] border-[#F3C4C1] text-[#A63530]'
                    : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#6E6259]'
              }`}
            >
              <span>
                {tokenFeedback.code ? `[${tokenFeedback.code}] ` : ''}
                {tokenFeedback.message}
              </span>
            </div>
          )}
        </div>
      </section>

      {/* Multi-Brand Android Keep-Alive Whitelist Guide */}
      <section
        data-testid="keepalive-brand-guide"
        className="bg-white border border-[#E8E0D5] rounded-2xl p-4 sm:p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="min-w-0">
            <h2 className="text-sm sm:text-[15px] font-semibold text-[#2C2520]">
              各品牌 Android 后台保活白名单指引
            </h2>
            <p className="text-xs text-[#6E6259] mt-0.5">
              选择你的手机品牌查看对应设置路径，一次性配置即可确保息屏、划掉界面与切网后稳定接收推送并直达{' '}
              <code className="font-mono text-[11px]">/phone/{'{charId}'}</code>
            </p>
          </div>
          <button
            type="button"
            data-testid="keepalive-open-app-details-btn"
            disabled={busyAction !== null}
            onClick={() =>
              void handleNativeAction(
                'open_app_details',
                openAppDetailsSettings,
                '已跳转应用详情设置页',
              )
            }
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-medium text-[#2C2520] hover:border-[#C86D4E] disabled:opacity-60 transition-colors cursor-pointer shrink-0 ${KEEP_ALIVE_FOCUS_RING}`}
          >
            <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
            <span>打开应用详情页</span>
          </button>
        </div>

        {/* Brand Selector Pills */}
        <div
          role="group"
          aria-label="选择手机品牌查看保活指引"
          className="flex flex-wrap items-center gap-1.5"
        >
          {ANDROID_BRAND_GUIDES.map((brand) => {
            const active = brand.id === activeBrandGuide.id;
            return (
              <button
                key={brand.id}
                type="button"
                data-testid={`keepalive-brand-tab-${brand.id}`}
                aria-pressed={active}
                onClick={() => setSelectedBrand(brand.id)}
                className={`inline-flex items-center gap-1.5 min-h-8 px-3 py-1.5 rounded-full border text-xs font-medium transition-colors cursor-pointer ${KEEP_ALIVE_FOCUS_RING} ${
                  active
                    ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] font-semibold shadow-2xs'
                    : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#5A4F47] hover:border-[#D4C5B3] hover:bg-white'
                }`}
              >
                <span>{brand.label}</span>
                <span className="text-[10px] opacity-80 hidden sm:inline">({brand.system})</span>
              </button>
            );
          })}
        </div>

        <p className="text-xs text-[#6E594B] bg-[#FAF6EE] border border-[#EFE6D8] rounded-xl px-3 py-2 leading-relaxed">
          <strong className="text-[#2C2520]">
            {activeBrandGuide.label} · {activeBrandGuide.system}：
          </strong>
          {activeBrandGuide.summary}
        </p>

        <ol className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {activeBrandGuide.steps.map((item) => (
            <li
              key={`${activeBrandGuide.id}-${item.step}`}
              className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] p-3.5 space-y-1.5 min-w-0"
            >
              <div className="flex items-center gap-2">
                <span className="inline-flex items-center justify-center w-6 h-6 rounded-lg bg-[#FCEEE8] border border-[#F3D8CC] text-[11px] font-semibold font-mono text-[#B35B3D] shrink-0">
                  {item.step}
                </span>
                <span className="text-xs font-semibold text-[#2C2520] break-words">{item.title}</span>
              </div>
              <div className="text-[11px] font-medium text-[#B35B3D] bg-white/80 border border-[#EFE8DC] rounded-lg px-2.5 py-1.5 break-words">
                {item.path}
              </div>
              <p className="text-[11px] text-[#6E6259] leading-relaxed break-words">{item.detail}</p>
            </li>
          ))}
        </ol>

        <div className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] px-3.5 py-2.5 text-[11px] text-[#6E6259] leading-relaxed">
          <strong className="text-[#2C2520]">自动降级兜底保障：</strong>
          即使极端情况下本 APK 被系统强行停止，后端 <code className="font-mono">PushDispatcher</code> 会在 ACK 超时（默认 20 秒）或检测到原生 WS 离线后自动降级至本机自建 <code className="font-mono">ntfy</code> 补发通知，确保角色主动消息不漏接。
        </div>
      </section>
    </div>
  );
}
export default KeepAliveHealthPage;
