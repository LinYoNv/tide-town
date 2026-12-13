import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom';
import {
  Map,
  Smartphone,
  Users,
  Images,
  BookHeart,
  BookOpen,
  Eye,
  SlidersHorizontal,
  Activity,
  MoreHorizontal,
  LogOut,
  MapPin,
  X,
  CheckCircle2,
  AlertCircle,
  Info,
  WifiOff,
  RefreshCw,
  ChevronRight,
  Download,
  Zap,
} from 'lucide-react';
import { ConfirmDialog } from './ConfirmDialog';
import {
  checkForAppUpdate,
  confirmWebBundleReady,
  isAndroidNativeUpdaterAvailable,
  type AppUpdateCheckResult,
} from '../lib/appUpdater';
import { townWs, type WsConnectionStatus } from '../lib/ws';
import { findRoomMeta, useAppStore } from '../stores/appStore';

interface NavItem {
  to: string;
  label: string;
  shortLabel: string;
  description?: string;
  testId: string;
  icon: typeof Map;
  badgeKey?: 'phone' | 'journal' | 'update';
  match: (pathname: string) => boolean;
}

interface NavGroup {
  id: string;
  title: string;
  items: NavItem[];
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

const DESKTOP_NAV_GROUPS: NavGroup[] = [
  {
    id: 'daily',
    title: '日常陪伴',
    items: [
      {
        to: '/',
        label: '小镇地图',
        shortLabel: '小镇',
        testId: 'nav-town',
        icon: Map,
        match: (p) => p === '/' || p.startsWith('/town') || p.startsWith('/room'),
      },
      {
        to: '/phone',
        label: '手机消息',
        shortLabel: '手机',
        testId: 'nav-phone',
        icon: Smartphone,
        badgeKey: 'phone',
        match: (p) => p.startsWith('/phone'),
      },
      {
        to: '/memoir',
        label: '潮汐回忆录',
        shortLabel: '回忆录',
        testId: 'nav-memoir',
        icon: BookHeart,
        badgeKey: 'journal',
        match: (p) => p.startsWith('/memoir'),
      },
      {
        to: '/characters',
        label: '角色管理',
        shortLabel: '角色',
        testId: 'nav-characters',
        icon: Users,
        match: (p) => p.startsWith('/characters') || p.startsWith('/wardrobe'),
      },
    ],
  },
  {
    id: 'content',
    title: '内容与记忆',
    items: [
      {
        to: '/gallery',
        label: '生图记录',
        shortLabel: '生图',
        testId: 'nav-gallery',
        icon: Images,
        match: (p) => p.startsWith('/gallery'),
      },
      {
        to: '/knowledge',
        label: '记忆与世界书',
        shortLabel: '记忆',
        testId: 'nav-knowledge',
        icon: BookOpen,
        match: (p) => p.startsWith('/knowledge'),
      },
    ],
  },
  {
    id: 'system',
    title: '系统与调试',
    items: [
      {
        to: '/prompt',
        label: '提示词',
        shortLabel: '提示词',
        testId: 'nav-prompt',
        icon: Eye,
        match: (p) => p.startsWith('/prompt'),
      },
      {
        to: '/settings',
        label: '模型与设置',
        shortLabel: '设置',
        testId: 'nav-settings',
        icon: SlidersHorizontal,
        match: (p) => p.startsWith('/settings'),
      },
      {
        to: '/keepalive',
        label: '保活诊断',
        shortLabel: '保活',
        testId: 'nav-keepalive',
        icon: Activity,
        badgeKey: 'update',
        match: (p) => p.startsWith('/keepalive') || p.startsWith('/keep-alive'),
      },
    ],
  },
];

const MOBILE_PRIMARY_ITEMS: NavItem[] = DESKTOP_NAV_GROUPS[0].items;

const MOBILE_MORE_GROUPS: NavGroup[] = [
  {
    id: 'town-content',
    title: '小镇内容',
    items: [
      {
        to: '/gallery',
        label: '生图记录',
        shortLabel: '生图',
        description: '画廊与场景快照',
        testId: 'nav-gallery-mobile',
        icon: Images,
        match: (p) => p.startsWith('/gallery'),
      },
      {
        to: '/knowledge',
        label: '记忆与世界书',
        shortLabel: '记忆',
        description: '长期记忆与设定',
        testId: 'nav-knowledge-mobile',
        icon: BookOpen,
        match: (p) => p.startsWith('/knowledge'),
      },
    ],
  },
  {
    id: 'system-tools',
    title: '系统与工具',
    items: [
      {
        to: '/prompt',
        label: '提示词',
        shortLabel: '提示词',
        description: '上下文与槽位透视',
        testId: 'nav-prompt-mobile',
        icon: Eye,
        match: (p) => p.startsWith('/prompt'),
      },
      {
        to: '/settings',
        label: '模型与设置',
        shortLabel: '设置',
        description: '模型路由与系统项',
        testId: 'nav-settings-mobile',
        icon: SlidersHorizontal,
        match: (p) => p.startsWith('/settings'),
      },
      {
        to: '/keepalive',
        label: '保活诊断',
        shortLabel: '保活',
        description: '推送连接与自检',
        testId: 'nav-keepalive-mobile',
        icon: Activity,
        badgeKey: 'update',
        match: (p) => p.startsWith('/keepalive') || p.startsWith('/keep-alive'),
      },
    ],
  },
];

const MOBILE_MORE_ITEMS: NavItem[] = MOBILE_MORE_GROUPS.flatMap((group) => group.items);

const UPDATE_BANNER_DISMISSED_KEY = 'rp_town_update_banner_dismissed_key';

type AvailableUpdateNotice =
  | {
      kind: 'web_hot';
      dismissKey: string;
      bannerText: string;
      navLabel: string;
      badgeText: string;
    }
  | {
      kind: 'native_apk';
      dismissKey: string;
      bannerText: string;
      navLabel: string;
      badgeText: string;
    };

function normalizeDisplayVersion(versionName: string): string {
  return versionName.trim().replace(/^v/i, '');
}

function buildAvailableUpdateNotice(res: AppUpdateCheckResult): AvailableUpdateNotice | null {
  if (res.updateKind === 'web_hot' && res.latestWeb) {
    return {
      kind: 'web_hot',
      dismissKey: `web:${res.latestWeb.bundle_id}`,
      bannerText: '发现界面热更新 · 2 秒免重装（不影响电池优化）',
      navLabel: '发现界面热更新',
      badgeText: '热更',
    };
  }
  if (res.updateKind === 'native_apk' && res.latest) {
    const displayVersion = normalizeDisplayVersion(res.latest.version_name);
    return {
      kind: 'native_apk',
      dismissKey: `apk:${res.latest.version_code}`,
      bannerText: `发现新版本 v${displayVersion} · 一键更新`,
      navLabel: `发现新版本 v${displayVersion}`,
      badgeText: '新版',
    };
  }
  return null;
}

function readDismissedUpdateKey(): string | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.sessionStorage.getItem(UPDATE_BANNER_DISMISSED_KEY)?.trim();
    return raw ? raw : null;
  } catch {
    return null;
  }
}

function persistDismissedUpdateKey(dismissKey: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.setItem(UPDATE_BANNER_DISMISSED_KEY, dismissKey);
  } catch {
    // Ignore storage access errors; component state still remembers dismissal for this session.
  }
}

function formatBadgeCount(count: number): string {
  return count > 99 ? '99+' : String(count);
}

function formatBadgeAriaLabel(badgeKey: NavItem['badgeKey'], count: number): string {
  if (badgeKey === 'phone') return `${count} 条未读手机消息`;
  if (badgeKey === 'journal') return `${count} 条未读小剧场或日记`;
  return `${count} 条未读消息`;
}

/** Isolated toast container so toast pushes/dismissals never re-render sidebar or nav. */
function ToastStack() {
  const navigate = useNavigate();
  const toasts = useAppStore((s) => s.toasts);
  const dismissToast = useAppStore((s) => s.dismissToast);

  return (
    <div
      aria-live="polite"
      className="fixed top-3 right-3 left-3 sm:left-auto sm:w-96 z-50 flex flex-col gap-2 pointer-events-none"
      style={{ paddingTop: 'var(--sat)' }}
    >
      {toasts.map((t) => {
        const isError = t.type === 'error';
        const isSuccess = t.type === 'success';
        return (
          <div
            key={t.id}
            data-testid={isError ? 'toast-error' : isSuccess ? 'toast-success' : 'toast-info'}
            role={isError ? 'alert' : 'status'}
            className={`pointer-events-auto flex items-start gap-2.5 px-4 py-3 rounded-2xl border shadow-[0_6px_24px_rgba(44,37,32,0.1)] text-xs leading-relaxed ${
              isError
                ? 'bg-[#FDF0EF] border-[#F3C4C1] text-[#9E2F2A]'
                : isSuccess
                  ? 'bg-[#ECF4EE] border-[#C9E0CF] text-[#355A44]'
                  : 'bg-white border-[#E8E0D5] text-[#2C2520]'
            }`}
          >
            {isError ? (
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
            ) : isSuccess ? (
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
            ) : (
              <Info className="w-4 h-4 shrink-0 mt-0.5 text-[#C86D4E]" aria-hidden="true" />
            )}
            <div className="flex-1 min-w-0 break-words">
              <div>
                {t.code && <span className="font-mono font-semibold mr-1.5">[{t.code}]</span>}
                <span>{t.message}</span>
              </div>
              {t.actionLabel && t.actionTo && (
                <button
                  type="button"
                  data-testid="toast-action-btn"
                  onClick={() => {
                    dismissToast(t.id);
                    navigate(t.actionTo!);
                  }}
                  className={`mt-1.5 inline-flex items-center gap-0.5 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition-colors cursor-pointer ${FOCUS_RING} ${
                    isError
                      ? 'bg-[#A63530] text-white hover:bg-[#8E2A26]'
                      : isSuccess
                        ? 'bg-[#355A44] text-white hover:bg-[#294735]'
                        : 'bg-[#FCEEE8] text-[#B35B3D] hover:bg-[#F5DDD2]'
                  }`}
                >
                  <span>{t.actionLabel}</span>
                  <ChevronRight className="w-3 h-3" aria-hidden="true" />
                </button>
              )}
            </div>
            <button
              type="button"
              onClick={() => dismissToast(t.id)}
              aria-label="关闭提示"
              className={`min-w-6 min-h-6 inline-flex items-center justify-center p-1 rounded-md opacity-60 hover:opacity-100 shrink-0 cursor-pointer ${FOCUS_RING}`}
            >
              <X className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        );
      })}
    </div>
  );
}

/** Isolated WebSocket connection banner (renders 0px when healthy). */
function WsStatusBanner() {
  const authStatus = useAppStore((s) => s.authStatus);
  const [wsStatus, setWsStatus] = useState<WsConnectionStatus>(() => townWs.getStatus());
  const [bannerArmed, setBannerArmed] = useState<boolean>(
    () => townWs.getStatus() !== 'disconnected',
  );

  useEffect(() => {
    const current = townWs.getStatus();
    setWsStatus(current);
    if (current !== 'disconnected') {
      setBannerArmed(true);
    }

    const unsub = townWs.onStatusChange((next) => {
      setWsStatus(next);
      setBannerArmed(true);
    });
    const armTimer = window.setTimeout(() => {
      setBannerArmed(true);
    }, 1200);

    return () => {
      unsub();
      window.clearTimeout(armTimer);
    };
  }, []);

  const showBanner =
    authStatus === 'authenticated' &&
    bannerArmed &&
    (wsStatus === 'reconnecting' || wsStatus === 'disconnected');

  if (!showBanner) return null;

  return (
    <div
      data-testid="ws-status-banner"
      role="status"
      aria-live="polite"
      className="shrink-0 bg-[#FDF5E8] border-b border-[#F0D9B5] text-[#7D4F1D] px-4 py-2 text-xs flex items-center justify-between gap-3"
    >
      <div className="flex items-center gap-2 min-w-0">
        <WifiOff className="w-3.5 h-3.5 shrink-0 text-[#B87328]" aria-hidden="true" />
        <span className="truncate">实时连接已断开，正在重连…</span>
      </div>
      <button
        type="button"
        data-testid="ws-reconnect-btn"
        onClick={() => townWs.connect()}
        className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white/90 hover:bg-white border border-[#E6C797] text-[#7D4F1D] font-medium shrink-0 transition-colors cursor-pointer ${FOCUS_RING}`}
      >
        <RefreshCw className="w-3 h-3" aria-hidden="true" />
        <span>立即重连</span>
      </button>
    </div>
  );
}

/** Non-intrusive, dismissible update banner for non-chat screens inside native Android APK. */
function AppUpdateBanner({
  update,
  onDismiss,
}: {
  update: AvailableUpdateNotice;
  onDismiss: () => void;
}) {
  const isWebHot = update.kind === 'web_hot';
  return (
    <div
      data-testid="app-update-banner"
      role="status"
      aria-live="polite"
      className="shrink-0 bg-[#FCEEE8] border-b border-[#F0D0C2] text-[#8F4329] px-3 sm:px-4 py-1.5 flex items-center justify-between gap-2 motion-safe:transition-colors"
    >
      <Link
        to="/keepalive"
        data-testid="app-update-banner-link"
        className={`flex-1 min-w-0 flex items-center gap-2 py-1 px-1 rounded-lg hover:text-[#6E301B] motion-safe:transition-colors ${FOCUS_RING}`}
      >
        <span
          aria-hidden="true"
          className="w-2 h-2 rounded-full bg-[#C86D4E] shrink-0"
        />
        {isWebHot ? (
          <Zap className="w-3.5 h-3.5 shrink-0 text-[#B35B3D]" aria-hidden="true" />
        ) : (
          <Download className="w-3.5 h-3.5 shrink-0 text-[#B35B3D]" aria-hidden="true" />
        )}
        <span className="truncate text-xs font-medium">{update.bannerText}</span>
        <ChevronRight className="w-3.5 h-3.5 shrink-0 text-[#B35B3D]" aria-hidden="true" />
      </Link>
      <button
        type="button"
        data-testid="app-update-banner-dismiss"
        onClick={onDismiss}
        aria-label={isWebHot ? '关闭界面热更新提示' : '关闭新版本提示'}
        className={`min-w-7 min-h-7 inline-flex items-center justify-center rounded-lg text-[#8F4329]/80 hover:text-[#6E301B] hover:bg-[#F5DDD2] shrink-0 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
      >
        <X className="w-3.5 h-3.5" aria-hidden="true" />
      </button>
    </div>
  );
}

/** Native modal <dialog> bottom drawer for mobile secondary navigation. */
function MobileMoreDrawer({
  id,
  open,
  pathname,
  availableUpdate,
  loggingOut,
  onClose,
  onRequestLogout,
}: {
  id: string;
  open: boolean;
  pathname: string;
  availableUpdate: AvailableUpdateNotice | null;
  loggingOut: boolean;
  onClose: () => void;
  onRequestLogout: () => void;
}) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closingByPropRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const titleId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open]);

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (
      !dialog ||
      typeof HTMLDialogElement === 'undefined' ||
      'closedBy' in HTMLDialogElement.prototype
    ) {
      return;
    }
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (dialog.open && pressedOutside && isOutside(e)) {
        dialog.close('');
      }
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  const handleClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  return (
    <dialog
      id={id}
      ref={dialogRef}
      data-testid="nav-more-drawer"
      aria-labelledby={titleId}
      onClose={handleClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-more-drawer"
    >
      <div
        className="px-4 pt-3 overflow-y-auto tide-thin-scrollbar"
        style={{ paddingBottom: 'max(1.25rem, var(--sab))' }}
      >
        <div
          aria-hidden="true"
          className="w-10 h-1 rounded-full bg-[#DDD4C7] mx-auto mb-3"
        />
        <div className="flex items-center justify-between gap-3 mb-3.5 px-1">
          <h2 id={titleId} className="text-sm font-semibold text-[#2C2520]">
            更多功能
          </h2>
          <button
            type="button"
            data-testid="nav-more-close-btn"
            onClick={onClose}
            aria-label="关闭更多菜单"
            className={`min-w-8 min-h-8 inline-flex items-center justify-center rounded-xl text-[#7B6F65] hover:bg-[#F4EFE6] hover:text-[#2C2520] transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        <nav aria-label="更多功能" className="space-y-4">
          {MOBILE_MORE_GROUPS.map((group) => {
            const groupHeadingId = `${titleId}-${group.id}`;
            return (
              <div key={group.id} role="group" aria-labelledby={groupHeadingId}>
                <h3
                  id={groupHeadingId}
                  className="world-brand-subtitle px-1 mb-2 text-[11px] font-semibold tracking-[0.06em] text-[#7B6F65]"
                >
                  {group.title}
                </h3>
                <ul className="grid grid-cols-2 gap-2.5">
                  {group.items.map((item, idx) => {
                    const Icon = item.icon;
                    const active = item.match(pathname);
                    const showUpdateDot = item.badgeKey === 'update' && availableUpdate !== null;
                    const descText = showUpdateDot ? availableUpdate.navLabel : item.description;
                    const itemLabel = item.label;
                    const isFullWidthTail =
                      group.items.length % 2 === 1 && idx === group.items.length - 1;
                    return (
                      <li key={item.to} className={isFullWidthTail ? 'col-span-2' : undefined}>
                        <NavLink
                          to={item.to}
                          data-testid={item.testId}
                          aria-current={active ? 'page' : undefined}
                          aria-label={
                            showUpdateDot ? `${itemLabel}，${availableUpdate.navLabel}` : undefined
                          }
                          onClick={onClose}
                          className={`flex items-center gap-2.5 px-3.5 py-3 rounded-2xl border motion-safe:transition-colors ${FOCUS_RING} ${
                            active
                              ? 'bg-[#FCEEE8] border-[#E8BBAE] text-[#B35B3D]'
                              : 'bg-white border-[#EFE8DC] text-[#2C2520] hover:bg-[#FAF7F2]'
                          }`}
                        >
                          <span
                            aria-hidden="true"
                            className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 ${
                              active ? 'text-[#C86D4E]' : 'text-[#7B6F65]'
                            }`}
                          >
                            <Icon className="w-[18px] h-[18px]" strokeWidth={active ? 2.1 : 1.8} />
                          </span>
                          <span className="min-w-0 flex-1">
                            <span className="flex items-center gap-1.5 text-[13px] font-semibold leading-snug">
                              <span className="truncate">{itemLabel}</span>
                              {showUpdateDot && (
                                <span
                                  data-testid="nav-update-dot"
                                  aria-hidden="true"
                                  className="w-2 h-2 rounded-full bg-[#C86D4E] ring-2 ring-[#FCEEE8] shrink-0"
                                />
                              )}
                            </span>
                            {descText && (
                              <span
                                className={`block text-[11px] mt-0.5 truncate ${
                                  showUpdateDot
                                    ? 'text-[#8F4329] font-medium'
                                    : active
                                      ? 'text-[#B35B3D]/80'
                                      : 'text-[#8C7F74]'
                                }`}
                              >
                                {descText}
                              </span>
                            )}
                          </span>
                        </NavLink>
                      </li>
                    );
                  })}
                </ul>
              </div>
            );
          })}
        </nav>

        <div className="mt-4 pt-3.5 border-t border-[#EFE8DC]">
          <button
            type="button"
            data-testid="logout-btn-mobile"
            disabled={loggingOut}
            onClick={onRequestLogout}
            className={`w-full min-h-[44px] flex items-center justify-center gap-2 px-4 py-2.5 rounded-2xl border border-[#F2D5D2] bg-[#FDF5F4] text-[#A63530] hover:bg-[#FCEBE9] active:bg-[#F9DFDC] disabled:opacity-50 text-[13px] font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            <LogOut
              className="w-[17px] h-[17px] shrink-0 -scale-x-100"
              strokeWidth={1.9}
              aria-hidden="true"
            />
            <span>退出登录</span>
          </button>
        </div>
      </div>
    </dialog>
  );
}

export function Layout({ children }: { children: ReactNode }) {
  const location = useLocation();
  const navigate = useNavigate();
  const authStatus = useAppStore((s) => s.authStatus);
  const places = useAppStore((s) => s.places);
  const userRoomId = useAppStore((s) => s.userRoomId);
  const unreadPhoneCount = useAppStore((s) => s.unreadPhoneCount);
  const unreadJournalCount = useAppStore((s) => s.unreadJournalCount);
  const logout = useAppStore((s) => s.logout);

  const [moreOpen, setMoreOpen] = useState(false);
  const [logoutConfirmOpen, setLogoutConfirmOpen] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);
  const moreDialogId = useId();
  const desktopNavIdPrefix = useId();
  const webBundleConfirmedRef = useRef(false);
  const [availableUpdate, setAvailableUpdate] = useState<AvailableUpdateNotice | null>(null);
  const [dismissedUpdateKey, setDismissedUpdateKey] = useState<string | null>(() =>
    readDismissedUpdateKey(),
  );

  useEffect(() => {
    setMoreOpen(false);
    setLogoutConfirmOpen(false);
  }, [location.pathname]);

  const handleRequestLogout = () => {
    if (loggingOut) return;
    setMoreOpen(false);
    setLogoutConfirmOpen(true);
  };

  const handleConfirmLogout = () => {
    if (loggingOut) return;
    setLogoutConfirmOpen(false);
    setLoggingOut(true);
    void logout().finally(() => {
      setLoggingOut(false);
    });
  };

  // Confirm active Web Bundle OTA is healthy once Layout mounts inside native Android (prevents rollback)
  useEffect(() => {
    if (webBundleConfirmedRef.current || !isAndroidNativeUpdaterAvailable()) {
      return;
    }
    webBundleConfirmedRef.current = true;
    void confirmWebBundleReady().catch(() => {
      // Silent degradation: never interrupt startup
    });
  }, []);

  // Silent one-shot OTA update check on startup ONLY inside native Android APK (zero requests on Web)
  useEffect(() => {
    if (authStatus !== 'authenticated') {
      setAvailableUpdate(null);
      return;
    }
    if (!isAndroidNativeUpdaterAvailable()) {
      return;
    }

    let cancelled = false;
    void checkForAppUpdate()
      .then((res) => {
        if (cancelled) return;
        setAvailableUpdate(buildAvailableUpdateNotice(res));
      })
      .catch(() => {
        // Silent degradation: never interrupt startup or display modal error popups
      });

    return () => {
      cancelled = true;
    };
  }, [authStatus]);

  const activeWorld = useAppStore((s) => s.activeWorld);
  const worldName = activeWorld?.name || '潮汐小镇';
  const worldShortName = activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';
  const worldBadgeChar = activeWorld?.badge_char?.trim() || Array.from(worldName)[0] || '潮';
  const worldSubtitle = activeWorld?.subtitle?.trim()
    ? `Tide Town · ${activeWorld.subtitle.trim()}`
    : 'Tide Town · 温暖透明的陪伴空间';
  const mapNavLabel = activeWorld && !activeWorld.is_builtin ? `${worldName}地图` : '小镇地图';
  const mapShortLabel = activeWorld && !activeWorld.is_builtin ? '地图' : '小镇';
  const memoirNavLabel = activeWorld && !activeWorld.is_builtin ? `${worldName}回忆录` : '潮汐回忆录';

  const resolveNavLabel = (item: NavItem) => {
    if (item.to === '/') return mapNavLabel;
    if (item.to === '/memoir') return memoirNavLabel;
    return item.label;
  };
  const resolveNavShortLabel = (item: NavItem) => {
    if (item.to === '/') return mapShortLabel;
    return item.shortLabel;
  };

  const currentLoc = findRoomMeta(places, userRoomId);
  const isChatScreen =
    location.pathname.startsWith('/room/') ||
    (location.pathname.startsWith('/phone/') && location.pathname !== '/phone');
  const isKeepAliveRoute =
    location.pathname.startsWith('/keepalive') || location.pathname.startsWith('/keep-alive');
  const activeMoreItem = MOBILE_MORE_ITEMS.find((item) => item.match(location.pathname)) ?? null;
  const isMoreActive = activeMoreItem !== null;
  const activeMoreLabel = activeMoreItem ? resolveNavLabel(activeMoreItem) : null;
  const ActiveMoreIcon = activeMoreItem?.icon ?? null;

  const showUpdateBanner =
    !isChatScreen &&
    !isKeepAliveRoute &&
    availableUpdate !== null &&
    dismissedUpdateKey !== availableUpdate.dismissKey;

  const handleDismissUpdateBanner = () => {
    if (!availableUpdate) return;
    setDismissedUpdateKey(availableUpdate.dismissKey);
    persistDismissedUpdateKey(availableUpdate.dismissKey);
  };

  const getBadgeCount = (badgeKey?: NavItem['badgeKey']): number => {
    if (badgeKey === 'phone') return unreadPhoneCount;
    if (badgeKey === 'journal') return unreadJournalCount;
    return 0;
  };

  return (
    <div
      className={`app-shell w-full bg-[#FAF7F2] text-[#2C2520] ${
        isChatScreen ? 'app-shell-chat overflow-hidden' : 'min-h-[100dvh] overflow-x-clip'
      }`}
    >
      {/* Skip link for keyboard navigation (visually hidden until focused, never occupies flex space) */}
      <a
        href="#app-main-content"
        className="visually-hidden fixed top-3 left-3 z-50 px-3.5 py-2 rounded-xl bg-[#2C2520] text-[#FFFDFA] text-xs font-semibold shadow-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]"
      >
        跳到主要内容
      </a>

      {/* Desktop Left Sidebar (>=1024px landscape only; 9 full direct routes) */}
      <aside className="app-desktop-sidebar shrink-0 bg-white border-r border-[#E8E0D5] sticky top-0 h-[100dvh] self-start">
        <div className="world-divider px-5 pt-6 pb-4 border-b border-[#F2ECE3]">
          <button
            type="button"
            onClick={() => navigate('/')}
            className={`flex items-center gap-3 text-left group cursor-pointer rounded-xl max-w-full ${FOCUS_RING}`}
          >
            <div
              aria-hidden="true"
              className="world-brand-badge w-9 h-9 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] flex items-center justify-center text-[#C86D4E] font-semibold text-sm shrink-0"
            >
              {worldBadgeChar}
            </div>
            <div className="min-w-0">
              <div className="world-brand-title font-semibold text-[15px] text-[#2C2520] leading-tight truncate group-hover:text-[#C86D4E] motion-safe:transition-colors">
                {worldName}
              </div>
              <div className="world-brand-subtitle text-[11px] text-[#9C8F84] mt-0.5 truncate">
                {worldSubtitle}
              </div>
            </div>
          </button>
        </div>

        <nav
          className="flex-1 px-3 py-3.5 overflow-y-auto tide-thin-scrollbar space-y-4"
          aria-label="主菜单"
        >
          {DESKTOP_NAV_GROUPS.map((group) => {
            const groupHeadingId = `${desktopNavIdPrefix}-${group.id}`;
            return (
              <div key={group.id} role="group" aria-labelledby={groupHeadingId}>
                <div
                  id={groupHeadingId}
                  className="world-brand-subtitle px-3.5 mb-1.5 text-[11px] font-semibold tracking-[0.06em] text-[#7B6F65] select-none"
                >
                  {group.title}
                </div>
                <ul className="space-y-0.5">
                  {group.items.map((item) => {
                    const Icon = item.icon;
                    const active = item.match(location.pathname);
                    const displayLabel = resolveNavLabel(item);
                    const badgeCount = getBadgeCount(item.badgeKey);
                    const showUpdateDot = item.badgeKey === 'update' && availableUpdate !== null;
                    const badgeAriaLabel =
                      badgeCount > 0
                        ? formatBadgeAriaLabel(item.badgeKey, badgeCount)
                        : showUpdateDot
                          ? availableUpdate.navLabel
                          : undefined;
                    return (
                      <li key={item.to}>
                        <NavLink
                          to={item.to}
                          data-testid={item.testId}
                          aria-current={active ? 'page' : undefined}
                          aria-label={
                            badgeAriaLabel ? `${displayLabel}，${badgeAriaLabel}` : undefined
                          }
                          className={`tide-nav-link flex items-center gap-3 px-3.5 py-2 rounded-xl text-sm font-medium motion-safe:transition-colors ${FOCUS_RING} ${
                            active
                              ? 'bg-[#FCEEE8] text-[#B35B3D]'
                              : 'text-[#6E6259] hover:bg-[#FAF7F2] hover:text-[#2C2520]'
                          }`}
                        >
                          <Icon
                            className="w-[18px] h-[18px] shrink-0"
                            strokeWidth={active ? 2.1 : 1.8}
                            aria-hidden="true"
                          />
                          <span className="truncate flex-1">{displayLabel}</span>
                          {badgeCount > 0 && (
                            <span
                              data-testid={`${item.testId}-badge`}
                              aria-label={badgeAriaLabel}
                              className="bg-[#dc2626] text-white font-semibold text-[11px] leading-none min-w-[20px] h-5 px-1.5 rounded-full inline-flex items-center justify-center ml-auto shrink-0 shadow-xs tabular-nums"
                            >
                              {formatBadgeCount(badgeCount)}
                            </span>
                          )}
                          {showUpdateDot && (
                            <span
                              data-testid="nav-update-dot"
                              aria-hidden="true"
                              className="ml-auto inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F0C8B8] text-[10px] font-semibold leading-none text-[#8F4329] shrink-0"
                            >
                              <span className="w-1.5 h-1.5 rounded-full bg-[#C86D4E] shrink-0" />
                              <span>{availableUpdate.badgeText}</span>
                            </span>
                          )}
                        </NavLink>
                      </li>
                    );
                  })}
                </ul>
              </div>
            );
          })}
        </nav>

        <div className="world-divider p-3 border-t border-[#F2ECE3] space-y-2">
          <div className="world-loc-card px-3 py-2.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC]">
            <div className="flex items-center gap-1.5 text-[11px] text-[#9C8F84]">
              <MapPin className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
              <span>当前所在</span>
            </div>
            <div
              data-testid="sidebar-current-location"
              className="world-loc-value text-xs font-medium text-[#2C2520] mt-1 truncate"
            >
              {currentLoc ? `${currentLoc.place.name} · ${currentLoc.room.name}` : `${worldShortName}漫步中`}
            </div>
          </div>

          <button
            type="button"
            data-testid="logout-btn"
            disabled={loggingOut}
            onClick={handleRequestLogout}
            className={`w-full flex items-center justify-start gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium text-[#6E6259] hover:text-[#A63530] hover:bg-[#FDF0EF] disabled:opacity-50 transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            <LogOut
              className="w-[18px] h-[18px] shrink-0 -scale-x-100"
              strokeWidth={1.8}
              aria-hidden="true"
            />
            <span className="leading-none">退出登录</span>
          </button>
        </div>
      </aside>

      {/* Mobile Top Bar (hidden on desktop landscape and on full-bleed chat pages) */}
      {!isChatScreen && (
        <header
          className="app-mobile-header sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-[#E8E0D5] px-4 pb-2.5 items-center justify-between gap-2"
          style={{ paddingTop: 'max(0.65rem, var(--sat))' }}
        >
          <div className="flex items-center gap-2 min-w-0 flex-1">
            {activeMoreItem && activeMoreLabel && ActiveMoreIcon ? (
              <div className="flex items-center gap-1.5 min-w-0 shrink-0 max-w-[64%]">
                <button
                  type="button"
                  onClick={() => navigate('/')}
                  aria-label={`返回${worldName}`}
                  title={`返回${worldName}`}
                  className={`min-w-8 min-h-8 -ml-0.5 inline-flex items-center justify-center rounded-xl shrink-0 cursor-pointer group ${FOCUS_RING}`}
                >
                  <div
                    aria-hidden="true"
                    className="world-brand-badge w-7 h-7 rounded-lg bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] flex items-center justify-center text-xs font-semibold shrink-0 group-hover:border-[#E2B5A2] motion-safe:transition-colors"
                  >
                    {worldBadgeChar}
                  </div>
                </button>
                <ChevronRight
                  className="world-brand-subtitle w-3.5 h-3.5 text-[#B5A89D] shrink-0"
                  aria-hidden="true"
                />
                <span className="inline-flex items-center gap-1.5 min-w-0">
                  <ActiveMoreIcon
                    className="w-3.5 h-3.5 shrink-0 text-[var(--w-accent)]"
                    strokeWidth={2}
                    aria-hidden="true"
                  />
                  <span
                    data-testid="mobile-header-page-title"
                    className="world-brand-title text-sm font-semibold text-[#2C2520] truncate leading-tight"
                  >
                    {activeMoreLabel}
                  </span>
                </span>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => navigate('/')}
                className={`min-h-8 flex items-center gap-2 shrink-0 text-left cursor-pointer group rounded-lg max-w-[52%] ${FOCUS_RING}`}
              >
                <div
                  aria-hidden="true"
                  className="world-brand-badge w-7 h-7 rounded-lg bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] flex items-center justify-center text-xs font-semibold shrink-0"
                >
                  {worldBadgeChar}
                </div>
                <span className="world-brand-title text-sm font-semibold text-[#2C2520] truncate leading-tight group-hover:text-[#C86D4E] motion-safe:transition-colors">
                  {worldName}
                </span>
              </button>
            )}
            <div className="world-loc-card ml-auto inline-flex items-center gap-1 min-w-0 px-2.5 py-0.5 rounded-full bg-[#FAF7F2] border border-[#EFE8DC] text-[11px] text-[#6E6259]">
              <MapPin className="w-3 h-3 text-[#5E836D] shrink-0" aria-hidden="true" />
              <span className="truncate">
                {currentLoc ? `${currentLoc.place.name} · ${currentLoc.room.name}` : `${worldShortName}漫步中`}
              </span>
            </div>
          </div>
        </header>
      )}

      {/* Main Content */}
      <main
        id="app-main-content"
        tabIndex={-1}
        className={`flex-1 min-w-0 flex flex-col focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-[#B35B3D]/40 ${
          isChatScreen ? 'min-h-0 h-full overflow-hidden' : 'app-main-pad'
        }`}
      >
        <WsStatusBanner />
        {showUpdateBanner && availableUpdate && (
          <AppUpdateBanner
            update={availableUpdate}
            onDismiss={handleDismissUpdateBanner}
          />
        )}
        {children}
      </main>

      {/* Mobile Bottom Navigation (4+1 grid; hidden on desktop landscape and active chat screen) */}
      {!isChatScreen && (
        <nav
          aria-label="底部菜单"
          className="app-mobile-bottom-nav fixed bottom-0 inset-x-0 z-40 bg-white/95 backdrop-blur border-t border-[#E8E0D5]"
          style={{ paddingBottom: 'var(--sab)' }}
        >
          <ul className="grid grid-cols-5 items-center h-14 px-1">
            {MOBILE_PRIMARY_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = item.match(location.pathname);
              const shortLabel = resolveNavShortLabel(item);
              const badgeCount = getBadgeCount(item.badgeKey);
              const badgeAriaLabel =
                badgeCount > 0 ? formatBadgeAriaLabel(item.badgeKey, badgeCount) : undefined;
              return (
                <li key={item.to} className="h-full min-w-0">
                  <NavLink
                    to={item.to}
                    data-testid={`${item.testId}-mobile`}
                    aria-current={active ? 'page' : undefined}
                    aria-label={badgeAriaLabel ? `${shortLabel}，${badgeAriaLabel}` : undefined}
                    className={`tide-mobile-nav-link w-full h-full flex flex-col items-center justify-center gap-0.5 px-1 text-[11px] font-medium whitespace-nowrap motion-safe:transition-colors focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-[#B35B3D] ${
                      active ? 'text-[#C86D4E]' : 'text-[#8C7F74] hover:text-[#2C2520]'
                    }`}
                  >
                    <span
                      className={`world-mobile-nav-pill relative flex items-center justify-center w-9 h-6 rounded-full motion-safe:transition-colors ${
                        active ? 'bg-[#FCEEE8]' : ''
                      }`}
                    >
                      <Icon
                        className="w-[18px] h-[18px] shrink-0"
                        strokeWidth={active ? 2.2 : 1.75}
                        aria-hidden="true"
                      />
                      {badgeCount > 0 && (
                        <span
                          data-testid={`${item.testId}-mobile-badge`}
                          aria-label={badgeAriaLabel}
                          className="absolute -top-1 -right-1.5 bg-[#dc2626] text-white font-semibold text-[10px] leading-none min-w-[17px] h-[17px] px-1 rounded-full inline-flex items-center justify-center ring-2 ring-white shadow-xs tabular-nums pointer-events-none"
                        >
                          {formatBadgeCount(badgeCount)}
                        </span>
                      )}
                    </span>
                    <span className="truncate max-w-full text-[11px] leading-none whitespace-nowrap">
                      {shortLabel}
                    </span>
                  </NavLink>
                </li>
              );
            })}

            <li className="h-full min-w-0">
              <button
                type="button"
                data-testid="nav-more-mobile"
                aria-expanded={moreOpen}
                aria-controls={moreDialogId}
                aria-haspopup="dialog"
                aria-label={
                  availableUpdate !== null ? `更多，${availableUpdate.navLabel}` : undefined
                }
                data-active={isMoreActive ? 'true' : undefined}
                onClick={() => setMoreOpen(true)}
                className={`tide-mobile-nav-link w-full h-full flex flex-col items-center justify-center gap-0.5 px-1 text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-[#B35B3D] ${
                  isMoreActive || moreOpen
                    ? 'text-[#C86D4E]'
                    : 'text-[#8C7F74] hover:text-[#2C2520]'
                }`}
              >
                <span
                  className={`world-mobile-nav-pill relative flex items-center justify-center w-9 h-6 rounded-full motion-safe:transition-colors ${
                    isMoreActive || moreOpen ? 'bg-[#FCEEE8]' : ''
                  }`}
                >
                  <MoreHorizontal
                    className="w-[18px] h-[18px] shrink-0"
                    strokeWidth={isMoreActive || moreOpen ? 2.2 : 1.75}
                    aria-hidden="true"
                  />
                  {availableUpdate !== null && (
                    <span
                      data-testid="nav-more-update-dot"
                      aria-hidden="true"
                      className="absolute top-0 right-1 w-2 h-2 rounded-full bg-[#C86D4E] ring-2 ring-white pointer-events-none"
                    />
                  )}
                </span>
                <span className="truncate max-w-full text-[11px] leading-none whitespace-nowrap">
                  更多
                </span>
              </button>
            </li>
          </ul>
        </nav>
      )}

      <MobileMoreDrawer
        id={moreDialogId}
        open={moreOpen}
        pathname={location.pathname}
        availableUpdate={availableUpdate}
        loggingOut={loggingOut}
        onClose={() => setMoreOpen(false)}
        onRequestLogout={handleRequestLogout}
      />

      <ConfirmDialog
        open={logoutConfirmOpen}
        title="确认退出登录？"
        description="退出后需要重新输入小镇访问密码才能进入。"
        confirmLabel="确认退出"
        cancelLabel="取消"
        danger
        busy={loggingOut}
        testId="confirm-logout-dialog"
        cancelTestId="confirm-logout-cancel-btn"
        confirmTestId="confirm-logout-confirm-btn"
        onConfirm={handleConfirmLogout}
        onCancel={() => setLogoutConfirmOpen(false)}
      />

      <ToastStack />
    </div>
  );
}
