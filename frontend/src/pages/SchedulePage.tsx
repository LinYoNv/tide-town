import {
  Fragment, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState,
  type CSSProperties, type KeyboardEvent,
} from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  BookOpen, Calendar, CalendarClock, ChevronLeft, ChevronRight, Crosshair,
  Loader2, MessageCircle, MoreHorizontal, Play, RefreshCw, Sparkles, Users,
} from 'lucide-react';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { ImageLightbox } from '../components/ImageLightbox';
import { OutfitQuickPopover } from '../components/OutfitQuickPopover';
import { StorybookAvatar } from '../components/StorybookAvatar';
import { BackstageTabView, groupBackstageMessages } from '../components/schedule/BackstageTabView';
import { DiaryTabView, type DiaryFilterMode } from '../components/schedule/DiaryTabView';
import { NowSpotlightCard } from '../components/schedule/NowSpotlightCard';
import {
  DiarySourceDialog, RevisionDiffDialog, SplitHourDialog,
  type DiarySourceModalData, type SplitHourSubmitOptions,
} from '../components/schedule/ScheduleDialogs';
import { ScheduleTimelineView } from '../components/schedule/ScheduleTimelineView';
import { SlotActionDrawer, type SlotEditSubmitPayload } from '../components/schedule/SlotActionDrawer';
import {
  formatHourMinute, formatShortDate, getLocalTodayStr,
  isSlotFutureOrCurrent, isSlotNow, isSlotPast, shiftDateStr,
} from '../components/schedule/scheduleHelpers';
import { ApiError, api } from '../lib/api';
import type {
  BackgroundTickResult, CurrentOutfit, MemoryItem, ScheduleInviteResponse,
  ScheduleResponse, ScheduleRevision, ScheduleSlot, ScheduleSplitHourPayload,
  TimelineMessage, WardrobeItem,
} from '../lib/types';
import { wardrobeApi } from '../lib/wardrobeApi';
import { townWs } from '../lib/ws';
import { findRoomMeta, useAppStore } from '../stores/appStore';

type ScheduleTab = 'timeline' | 'backstage' | 'diary';
type PendingScrollTarget = { kind: 'hour'; hour: number } | { kind: 'now' };
type ActiveModal =
  | { kind: 'none' }
  | { kind: 'drawer'; slotId: number }
  | { kind: 'split'; hour: number }
  | { kind: 'merge'; hour: number }
  | { kind: 'diff'; hour: number | null };

const FOCUS_RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const MENU_ITEM_BASE =
  `w-full min-h-9 flex items-center gap-2.5 px-3 py-2 rounded-xl text-left text-xs font-medium disabled:opacity-45 disabled:cursor-not-allowed motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`;
const HAS_NATIVE_FOCUSGROUP =
  typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'focusGroup');
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function isValidIsoDate(val: string | null | undefined): val is string {
  if (!val || !ISO_DATE_RE.test(val)) return false;
  const [y, m, d] = val.split('-').map((n) => Number.parseInt(n, 10));
  if (m < 1 || m > 12 || d < 1 || d > 31) return false;
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
}

function parseTabParam(raw: string | null): ScheduleTab | null {
  return raw === 'timeline' || raw === 'backstage' || raw === 'diary' ? raw : null;
}

function getTzClockSnapshot(tz: string, now: Date): { todayStr: string; hour: number; minute: number } {
  try {
    const parts = new Intl.DateTimeFormat('en-CA', {
      timeZone: tz, year: 'numeric', month: '2-digit', day: '2-digit',
      hour: '2-digit', minute: '2-digit', hour12: false,
    }).formatToParts(now);
    const pick = (t: string) => parts.find((p) => p.type === t)?.value;
    const [y, m, d] = [pick('year'), pick('month'), pick('day')];
    const h = Number.parseInt(pick('hour') ?? '', 10);
    const min = Number.parseInt(pick('minute') ?? '', 10);
    return {
      todayStr: y && m && d ? `${y}-${m}-${d}` : getLocalTodayStr(now),
      hour: Number.isFinite(h) ? h % 24 : now.getHours(),
      minute: Number.isFinite(min) ? min % 60 : now.getMinutes(),
    };
  } catch {
    return { todayStr: getLocalTodayStr(now), hour: now.getHours(), minute: now.getMinutes() };
  }
}

function isHourSlotsSplit(slots: ScheduleSlot[]): boolean {
  return slots.length > 1 || (slots.length === 1 && (slots[0].start_minute !== 0 || slots[0].duration_minutes !== 60));
}

function scrollTabIntoView(el: HTMLElement | null) {
  el?.scrollIntoView({ block: 'nearest', inline: 'nearest', container: 'nearest' } as ScrollIntoViewOptions);
}

function handleTabListKeyDown(e: KeyboardEvent<HTMLDivElement>) {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const isArrow = e.key === 'ArrowLeft' || e.key === 'ArrowRight';
  const isEdge = e.key === 'Home' || e.key === 'End';
  if ((!isArrow && !isEdge) || (HAS_NATIVE_FOCUSGROUP && isArrow)) return;
  const tabs = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'));
  const idx = tabs.indexOf(document.activeElement as HTMLButtonElement);
  if (tabs.length <= 1 || idx === -1) return;
  e.preventDefault();
  const nextIdx = e.key === 'ArrowRight' ? (idx + 1) % tabs.length
    : e.key === 'ArrowLeft' ? (idx - 1 + tabs.length) % tabs.length
      : e.key === 'Home' ? 0 : tabs.length - 1;
  tabs[nextIdx]?.focus();
  scrollTabIntoView(tabs[nextIdx] ?? null);
}

function sortDiariesDesc(items: MemoryItem[]): MemoryItem[] {
  return items.toSorted((a, b) => {
    const dA = a.diary_date || a.created_at.slice(0, 10) || '';
    const dB = b.diary_date || b.created_at.slice(0, 10) || '';
    return dB.localeCompare(dA) || (b.created_at || '').localeCompare(a.created_at || '') || b.id - a.id;
  });
}

function formatTickSummary(res: BackgroundTickResult | null | undefined): string {
  const tick = (res?.tick ?? res ?? {}) as Record<string, unknown>;
  const countOf = (v: unknown) => (typeof v === 'number' ? v : Array.isArray(v) ? v.length : 0);
  const parts: string[] = [];
  if (typeof tick.current_hour === 'number') parts.push(formatHourMinute(tick.current_hour, 0));
  if (typeof tick.advanced_slots === 'number' && tick.advanced_slots > 0) parts.push(`推进 ${tick.advanced_slots} 条日程`);
  if (Array.isArray(tick.moved_characters) && tick.moved_characters.length > 0) parts.push(`${tick.moved_characters.length} 位角色更新位置`);
  const bsCount = countOf(tick.backstage_generated ?? tick.backstage_count);
  const dyCount = countOf(tick.diaries_generated ?? tick.diary_count);
  if (bsCount > 0) parts.push(`生成 ${bsCount} 段幕后`);
  if (dyCount > 0) parts.push(`写入 ${dyCount} 篇日记`);
  return parts.length > 0 ? `后台生活 Tick 完成（${parts.join(' · ')}）` : '已触发后台生活 Tick，并刷新幕后小剧场与角色日记';
}

function scrollElementSmoothly(el: HTMLElement | null) {
  if (!el) return;
  const reduced = typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  el.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'center' });
}

function formatInlineError(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    const msg = err.message?.trim() || fallback;
    return err.code ? `[${err.code}] ${msg}` : msg;
  }
  if (err instanceof Error && err.message.trim()) return err.message.trim();
  return fallback;
}

export function SchedulePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const characters = useAppStore((s) => s.characters);
  const places = useAppStore((s) => s.places);
  const userRoomId = useAppStore((s) => s.userRoomId);
  const systemConfig = useAppStore((s) => s.systemConfig);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const unreadBackstageCount = useAppStore((s) => s.unreadBackstageCount);
  const unreadDiaryCount = useAppStore((s) => s.unreadDiaryCount);
  const clearBackstageUnread = useAppStore((s) => s.clearBackstageUnread);
  const clearDiaryUnread = useAppStore((s) => s.clearDiaryUnread);

  // Minute ticker keeps `nowMinutes` & midnight rollover accurate
  const [clockNow, setClockNow] = useState<Date>(() => new Date());
  useEffect(() => {
    const id = window.setInterval(() => setClockNow(new Date()), 30_000);
    return () => window.clearInterval(id);
  }, []);

  const tz = systemConfig?.system_timezone || 'Asia/Shanghai';
  const tzClock = useMemo(() => getTzClockSnapshot(tz, clockNow), [tz, clockNow]);
  const todayStr = tzClock.todayStr;
  const userPersonaName = systemConfig?.user_persona?.name?.trim() || '';
  const userBadgeName = userPersonaName || '你';

  const enabledChars = useMemo(() => characters.filter((c) => c.enabled), [characters]);
  const charMap = useMemo(() => new Map(characters.map((c) => [c.id, c])), [characters]);
  const charNameMap = useMemo(() => new Map(characters.map((c) => [c.id, c.name])), [characters]);

  // Measure Layout's sticky mobile header height so our sticky bar sits flush beneath it on mobile
  const [stickyTopOffset, setStickyTopOffset] = useState(0);
  useLayoutEffect(() => {
    const header = document.querySelector<HTMLElement>('.app-mobile-header');
    const measure = () => {
      const h = header?.getBoundingClientRect().height ?? 0;
      setStickyTopOffset(h > 0 ? Math.round(h) : 0);
    };
    measure();
    const ro = typeof ResizeObserver !== 'undefined' && header ? new ResizeObserver(measure) : null;
    if (ro && header) ro.observe(header);
    window.addEventListener('resize', measure);
    return () => { ro?.disconnect(); window.removeEventListener('resize', measure); };
  }, []);

  // Navigation & primary view state
  const initialDateParam = searchParams.get('date');
  const initialValidDate = isValidIsoDate(initialDateParam) ? initialDateParam : null;
  const [activeTab, setActiveTab] = useState<ScheduleTab>(() => parseTabParam(searchParams.get('tab')) ?? 'timeline');
  const [selectedCharId, setSelectedCharId] = useState('');
  const [selectedDate, setSelectedDate] = useState(initialValidDate ?? todayStr);

  // Schedule, single active modal & action busy states
  const [schedule, setSchedule] = useState<ScheduleResponse | null>(null);
  const [scheduleFetchedAt, setScheduleFetchedAt] = useState(0);
  const [revisions, setRevisions] = useState<ScheduleRevision[]>([]);
  const [activeModal, setActiveModal] = useState<ActiveModal>({ kind: 'none' });
  const [modalFeedback, setModalFeedback] = useState<{ kind: 'error' | 'success'; text: string } | null>(null);
  const [showPast, setShowPast] = useState(false);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [generatingAll, setGeneratingAll] = useState(false);
  const [lockingSlotId, setLockingSlotId] = useState<number | null>(null);
  const [invitingSlotId, setInvitingSlotId] = useState<number | null>(null);
  const [inviteReadyByKey, setInviteReadyByKey] = useState<Record<string, ScheduleInviteResponse>>({});
  const [savingEdit, setSavingEdit] = useState(false);
  const [splittingActionKey, setSplittingActionKey] = useState<string | null>(null);
  const [mergingHour, setMergingHour] = useState<number | null>(null);

  // Backstage, diary & provenance states
  const [backstageMessages, setBackstageMessages] = useState<TimelineMessage[]>([]);
  const [loadingBackstage, setLoadingBackstage] = useState(false);
  const [diaries, setDiaries] = useState<MemoryItem[]>([]);
  const [loadingDiaries, setLoadingDiaries] = useState(false);
  const [diaryFilterMode, setDiaryFilterMode] = useState<DiaryFilterMode>('date');
  const [dateLinkedExplicitly, setDateLinkedExplicitly] = useState(false);
  const [ticking, setTicking] = useState(false);
  const [sourceModal, setSourceModal] = useState<DiarySourceModalData | null>(null);

  // Outfit, per-character wardrobe cache & weather states
  const [outfitContext, setOutfitContext] = useState<{
    charId: string; date: string; outfit: CurrentOutfit | null; weather: string;
  } | null>(null);
  const wardrobeCacheRef = useRef<Map<string, WardrobeItem[]>>(new Map());
  const [wardrobeState, setWardrobeState] = useState<{ charId: string; items: WardrobeItem[] }>({ charId: '', items: [] });
  const [loadingOutfit, setLoadingOutfit] = useState(false);
  const [outfitLoadError, setOutfitLoadError] = useState<string | null>(null);
  const [savingWeather, setSavingWeather] = useState(false);
  const [outfitPopoverOpen, setOutfitPopoverOpen] = useState(false);
  const [lockingOutfit, setLockingOutfit] = useState(false);
  const [wearingItemId, setWearingItemId] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<{ src: string; alt?: string; caption?: string } | null>(null);

  // Overflow planning menu ("···"), sequence guards & DOM refs
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);
  const moreMenuContainerRef = useRef<HTMLDivElement | null>(null);
  const moreMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const moreMenuPanelRef = useRef<HTMLDivElement | null>(null);
  const moreMenuEnterFocusRef = useRef(false);
  const moreMenuTriggerId = useId();
  const moreMenuId = useId();
  const tabIdPrefix = useId();
  const reqSeqRef = useRef({ schedule: 0, outfit: 0, diary: 0, source: 0 });
  const selectedViewRef = useRef({ charId: selectedCharId, date: selectedDate });
  selectedViewRef.current = { charId: selectedCharId, date: selectedDate };
  const activeTabRef = useRef(activeTab);
  activeTabRef.current = activeTab;
  const prevTabRef = useRef<ScheduleTab>(activeTab);
  const urlGuardRef = useRef<{ char: string | null; date: string | null }>({ char: null, date: initialValidDate });
  const slotCardRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const subSlotCardRefs = useRef<Map<number, HTMLElement>>(new Map());
  const pendingScrollRef = useRef<PendingScrollTarget | null>(null);

  const setModal = useCallback((next: ActiveModal) => {
    setModalFeedback(null);
    setActiveModal(next);
  }, []);

  const closeSourceModal = useCallback(() => {
    reqSeqRef.current.source += 1;
    setSourceModal(null);
  }, []);

  // URL deep-link sync (?tab, ?date, ?char) & journal unread clearing
  useEffect(() => {
    setActiveTab(parseTabParam(searchParams.get('tab')) ?? 'timeline');
    const dateParam = searchParams.get('date');
    if (!dateParam) {
      if (urlGuardRef.current.date !== null) {
        urlGuardRef.current.date = null;
        setSelectedDate(todayStr);
      }
    } else if (isValidIsoDate(dateParam) && dateParam !== urlGuardRef.current.date) {
      urlGuardRef.current.date = dateParam;
      setSelectedDate(dateParam);
    }
  }, [searchParams, todayStr]);

  useEffect(() => {
    if (activeTab === 'backstage' && unreadBackstageCount > 0) {
      clearBackstageUnread();
    } else if (activeTab === 'diary' && unreadDiaryCount > 0) {
      clearDiaryUnread();
    }
  }, [activeTab, unreadBackstageCount, unreadDiaryCount, clearBackstageUnread, clearDiaryUnread]);

  useEffect(() => {
    if (enabledChars.length === 0) return;
    const charParam = searchParams.get('char');
    if (!charParam) {
      urlGuardRef.current.char = null;
    } else if (charParam !== urlGuardRef.current.char && enabledChars.some((c) => c.id === charParam)) {
      urlGuardRef.current.char = charParam;
      setSelectedCharId(charParam);
      return;
    }
    if (!selectedCharId || !enabledChars.some((c) => c.id === selectedCharId)) {
      setSelectedCharId(enabledChars[0].id);
    }
  }, [enabledChars, selectedCharId, searchParams]);

  const selectedChar = useMemo(() => enabledChars.find((c) => c.id === selectedCharId) ?? null, [enabledChars, selectedCharId]);
  const otherChars = useMemo(() => enabledChars.filter((c) => c.id !== selectedCharId), [enabledChars, selectedCharId]);

  // Overflow planning menu dismiss (outside click, focusout, Esc) & arrow-key navigation
  useEffect(() => {
    if (!moreMenuOpen) return;
    if (moreMenuEnterFocusRef.current) {
      moreMenuEnterFocusRef.current = false;
      window.requestAnimationFrame(() => {
        moreMenuPanelRef.current?.querySelector<HTMLButtonElement>('[role="menuitem"]:not([disabled])')?.focus();
      });
    }
    const closeIfOutside = (target: EventTarget | null) => {
      if (moreMenuContainerRef.current && !moreMenuContainerRef.current.contains(target as Node)) setMoreMenuOpen(false);
    };
    const onPointerDown = (e: PointerEvent) => closeIfOutside(e.target);
    const onFocusIn = (e: FocusEvent) => closeIfOutside(e.target);
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') { e.preventDefault(); setMoreMenuOpen(false); moreMenuTriggerRef.current?.focus(); }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('focusin', onFocusIn);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('focusin', onFocusIn);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [moreMenuOpen]);

  const handleMoreMenuKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="menuitem"]:not([disabled])'));
    if (items.length === 0) return;
    const idx = items.indexOf(document.activeElement as HTMLButtonElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); items[(idx + 1 + items.length) % items.length]?.focus(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); items[(idx - 1 + items.length) % items.length]?.focus(); }
    else if (e.key === 'Home') { e.preventDefault(); items[0]?.focus(); }
    else if (e.key === 'End') { e.preventDefault(); items[items.length - 1]?.focus(); }
    else if (e.key === 'Tab') { setMoreMenuOpen(false); }
  };

  // URL-synced selection handlers
  const updateSearchParam = useCallback((key: string, value: string | null) => {
    setSearchParams((prev) => {
      const next = new URLSearchParams(prev);
      if (value === null) next.delete(key); else next.set(key, value);
      return next;
    }, { replace: true });
  }, [setSearchParams]);

  const handleSelectChar = useCallback((charId: string) => {
    if (!charId) return;
    urlGuardRef.current.char = charId;
    setSelectedCharId(charId);
    if (searchParams.get('char') !== charId) updateSearchParam('char', charId);
  }, [searchParams, updateSearchParam]);

  const handleSelectDate = useCallback((nextDate: string) => {
    if (!isValidIsoDate(nextDate)) return;
    const nextParam = nextDate === todayStr ? null : nextDate;
    urlGuardRef.current.date = nextParam;
    setSelectedDate(nextDate);
    setDiaryFilterMode('date');
    setDateLinkedExplicitly(true);
    if (searchParams.get('date') !== nextParam) updateSearchParam('date', nextParam);
  }, [searchParams, todayStr, updateSearchParam]);

  const handleTabChange = useCallback((nextTab: ScheduleTab) => {
    setActiveTab(nextTab);
    if (nextTab === 'backstage') clearBackstageUnread();
    else if (nextTab === 'diary') clearDiaryUnread();
    updateSearchParam('tab', nextTab === 'timeline' ? null : nextTab);
  }, [clearBackstageUnread, clearDiaryUnread, updateSearchParam]);

  // Data fetchers (schedule, per-char cached wardrobe/outfit, backstage, character-isolated diaries)
  const fetchScheduleData = useCallback(async (charId: string, date: string, silent = false) => {
    if (!charId) return;
    const seq = ++reqSeqRef.current.schedule;
    if (!silent) setLoading(true);
    try {
      const [schedRes, revRes] = await Promise.all([
        api.getSchedule({ character_id: charId, date }),
        api.getScheduleRevisions({ character_id: charId, date }),
      ]);
      if (seq !== reqSeqRef.current.schedule) return;
      setSchedule(schedRes);
      setScheduleFetchedAt(Date.now());
      setRevisions(revRes);
    } catch (err) {
      if (seq === reqSeqRef.current.schedule && !silent) pushApiError(err, '加载日程失败');
    } finally {
      if (seq === reqSeqRef.current.schedule && !silent) setLoading(false);
    }
  }, [pushApiError]);

  const fetchOutfitContext = useCallback(async (charId: string, date: string, silent = false, forceWardrobe = false) => {
    if (!charId) return;
    const seq = ++reqSeqRef.current.outfit;
    const cached = !forceWardrobe ? wardrobeCacheRef.current.get(charId) : undefined;
    if (cached) {
      setWardrobeState((prev) => (prev.charId === charId && prev.items === cached ? prev : { charId, items: cached }));
    }
    if (!silent) { setLoadingOutfit(true); setOutfitLoadError(null); }
    try {
      const [outfitRes, itemsRes] = await Promise.all([
        wardrobeApi.getCurrentOutfit(charId, date),
        cached ? Promise.resolve(cached) : wardrobeApi.listWardrobeItems(charId),
      ]);
      if (seq !== reqSeqRef.current.outfit) return;
      wardrobeCacheRef.current.set(charId, itemsRes);
      setOutfitContext({ charId, date, outfit: outfitRes.current_outfit, weather: outfitRes.weather });
      setWardrobeState({ charId, items: itemsRes });
      setOutfitLoadError(null);
    } catch (err) {
      if (seq !== reqSeqRef.current.outfit) return;
      console.warn('[SchedulePage] fetchOutfitContext failed:', err);
      if (!silent) setOutfitLoadError('衣橱与穿搭详情加载失败，请稍后重试');
    } finally {
      if (seq === reqSeqRef.current.outfit && !silent) setLoadingOutfit(false);
    }
  }, []);

  const fetchBackstageData = useCallback(async (silent = false) => {
    if (!silent) setLoadingBackstage(true);
    try {
      const list = await api.getTimeline({ channel: 'backstage', limit: 50 });
      setBackstageMessages(list.filter((m) => !m.recalled_at));
    } catch (err) {
      if (!silent) pushApiError(err, '加载幕后小剧场失败');
    } finally {
      if (!silent) setLoadingBackstage(false);
    }
  }, [pushApiError]);

  const fetchDiaryData = useCallback(async (charId: string, silent = false) => {
    if (!charId) return;
    const seq = ++reqSeqRef.current.diary;
    if (!silent) setLoadingDiaries(true);
    try {
      const list = await api.getMemories({ character_id: charId, tier: 'diary' });
      if (seq !== reqSeqRef.current.diary) return;
      setDiaries(sortDiariesDesc(list));
    } catch (err) {
      if (seq === reqSeqRef.current.diary && !silent) pushApiError(err, '加载角色日记失败');
    } finally {
      if (seq === reqSeqRef.current.diary && !silent) setLoadingDiaries(false);
    }
  }, [pushApiError]);

  useEffect(() => {
    if (!selectedCharId) return;
    setModal({ kind: 'none' });
    closeSourceModal();
    setLightbox(null);
    pendingScrollRef.current = null;
    setOutfitPopoverOpen(false);
    setMoreMenuOpen(false);
    setShowPast(false);
    void fetchScheduleData(selectedCharId, selectedDate);
    void fetchOutfitContext(selectedCharId, selectedDate);
  }, [selectedCharId, selectedDate, setModal, closeSourceModal, fetchScheduleData, fetchOutfitContext]);

  useEffect(() => { void fetchBackstageData(activeTabRef.current !== 'backstage'); }, [fetchBackstageData]);

  useEffect(() => {
    setDiaries([]);
    if (selectedCharId) void fetchDiaryData(selectedCharId, activeTabRef.current !== 'diary');
  }, [selectedCharId, fetchDiaryData]);

  useEffect(() => {
    const prev = prevTabRef.current;
    prevTabRef.current = activeTab;
    if (activeTab !== 'timeline') setOutfitPopoverOpen(false);
    if (prev === activeTab) return;
    if (activeTab !== 'diary') closeSourceModal();
    if (activeTab === 'backstage') void fetchBackstageData(true);
    if (activeTab === 'diary' && selectedCharId) void fetchDiaryData(selectedCharId, true);
  }, [activeTab, selectedCharId, closeSourceModal, fetchBackstageData, fetchDiaryData]);

  // Real-time WebSocket subscription (all 7 schedule/life/wardrobe event types)
  useEffect(() => {
    if (!selectedCharId) return;
    return townWs.subscribeTypes(
      [
        'schedule.updated', 'character.moved', 'backstage.created',
        'diary.created', 'memory.updated', 'outfit.updated', 'wardrobe.updated',
      ],
      (msg) => {
        const targetCharId = typeof msg.character_id === 'string' ? msg.character_id : null;
        const affectsChar = !targetCharId || targetCharId === selectedCharId;
        if (msg.type === 'wardrobe.updated') {
          if (targetCharId) wardrobeCacheRef.current.delete(targetCharId);
          else wardrobeCacheRef.current.clear();
        }
        if (affectsChar && (msg.type === 'schedule.updated' || msg.type === 'character.moved' || msg.type === 'outfit.updated')) {
          void fetchScheduleData(selectedCharId, selectedDate, true);
        }
        if (affectsChar && (msg.type === 'outfit.updated' || msg.type === 'wardrobe.updated' || msg.type === 'schedule.updated')) {
          void fetchOutfitContext(selectedCharId, selectedDate, true, msg.type === 'wardrobe.updated');
        }
        if (msg.type === 'backstage.created' || msg.type === 'character.moved' || msg.type === 'schedule.updated') {
          void fetchBackstageData(true);
        }
        if (affectsChar && (msg.type === 'diary.created' || msg.type === 'memory.updated' || msg.type === 'backstage.created')) {
          void fetchDiaryData(selectedCharId, true);
        }
        if (msg.type === 'backstage.created' && activeTab === 'backstage') {
          clearBackstageUnread();
        }
        if (msg.type === 'diary.created' && activeTab === 'diary') {
          clearDiaryUnread();
        }
      },
    );
  }, [activeTab, selectedCharId, selectedDate, fetchScheduleData, fetchOutfitContext, fetchBackstageData, fetchDiaryData, clearBackstageUnread, clearDiaryUnread]);

  // Derived view models
  const currentSchedule =
    schedule && schedule.character_id === selectedCharId && (!schedule.local_date || schedule.local_date === selectedDate)
      ? schedule : null;
  const currentSlots = useMemo(() => currentSchedule?.slots ?? [], [currentSchedule]);
  const currentRevisions = useMemo(
    () => revisions.filter((r) => r.character_id === selectedCharId && (!r.local_date || r.local_date === selectedDate)),
    [revisions, selectedCharId, selectedDate],
  );

  const revisionsByHour = useMemo(() => {
    const map = new Map<number, ScheduleRevision[]>();
    for (const rev of currentRevisions) {
      const list = map.get(rev.hour) ?? [];
      list.push(rev);
      map.set(rev.hour, list);
    }
    for (const [hr, list] of map.entries()) {
      list.sort((a, b) => (b.created_at || '').localeCompare(a.created_at || '') || b.id - a.id);
      map.set(hr, list);
    }
    return map;
  }, [currentRevisions]);

  const getHourSlots = useCallback(
    (hour: number) => currentSlots.filter((s) => s.hour === hour).toSorted((a, b) => a.start_minute - b.start_minute || a.id - b.id),
    [currentSlots],
  );

  const isToday = selectedDate === todayStr;
  const nowMinutes = useMemo(() => {
    if (!isToday) return -1;
    if (typeof currentSchedule?.current_hour === 'number' && scheduleFetchedAt > 0) {
      const baseH = Math.max(0, Math.min(23, Math.floor(currentSchedule.current_hour)));
      const baseM = typeof currentSchedule.current_minute === 'number'
        ? Math.max(0, Math.min(59, Math.floor(currentSchedule.current_minute)))
        : getTzClockSnapshot(tz, new Date(scheduleFetchedAt)).minute;
      const total = baseH * 60 + baseM + Math.max(0, Math.floor((clockNow.getTime() - scheduleFetchedAt) / 60_000));
      if (total < 1440) return total;
    }
    return tzClock.hour * 60 + tzClock.minute;
  }, [isToday, currentSchedule?.current_hour, currentSchedule?.current_minute, scheduleFetchedAt, clockNow, tz, tzClock.hour, tzClock.minute]);

  const currentHour = isToday && nowMinutes >= 0 ? Math.floor(nowMinutes / 60) : -1;
  const currentMinute = isToday && nowMinutes >= 0 ? nowMinutes % 60 : null;
  const activeNowSlot = useMemo(() => currentSlots.find((s) => isSlotNow(s, nowMinutes, isToday)) ?? null, [currentSlots, nowMinutes, isToday]);
  const hasExistingSlots = currentSlots.length > 0;
  const isBusyGenerating = generating || generatingAll;

  // Outfit, weather & badge summaries
  const matchedOutfitCtx =
    outfitContext && outfitContext.charId === selectedCharId && outfitContext.date === selectedDate ? outfitContext : null;
  const activeOutfit = useMemo<CurrentOutfit | null>(() => {
    if (matchedOutfitCtx) return matchedOutfitCtx.outfit;
    const storeOutfit = selectedChar?.current_outfit ?? null;
    return storeOutfit && (storeOutfit.local_date === selectedDate || (!storeOutfit.local_date && isToday)) ? storeOutfit : null;
  }, [matchedOutfitCtx, selectedChar?.current_outfit, selectedDate, isToday]);

  const currentWardrobeItems = wardrobeState.charId === selectedCharId ? wardrobeState.items : [];
  const rawWeatherValue = matchedOutfitCtx?.weather?.trim() || currentSchedule?.town_weather?.trim() || '';
  const displayWeather = rawWeatherValue || '晴朗微风';
  const isOutfitLocked = Boolean(activeOutfit?.locked_by_user);
  const outfitBadgeLabel =
    activeOutfit?.name?.trim() || activeOutfit?.description?.trim() || currentSchedule?.daily_outfit?.trim() || '日常舒适穿搭';
  const backstageSceneCount = useMemo(() => groupBackstageMessages(backstageMessages).length, [backstageMessages]);

  const activeInviteReadyBySlotId = useMemo<Record<number, ScheduleInviteResponse>>(() => {
    if (!selectedCharId) return {};
    const prefix = `${selectedCharId}:${selectedDate}:`;
    const scoped: Record<number, ScheduleInviteResponse> = {};
    for (const [key, val] of Object.entries(inviteReadyByKey)) {
      if (!key.startsWith(prefix)) continue;
      const id = Number.parseInt(key.slice(prefix.length), 10);
      if (Number.isFinite(id)) scoped[id] = val;
    }
    return scoped;
  }, [inviteReadyByKey, selectedCharId, selectedDate]);

  const resolveLocationLabel = useCallback((roomId?: string | null, placeName?: string | null, roomName?: string | null): string => {
    if (placeName && roomName) return `${placeName} · ${roomName}`;
    if (roomId) {
      const meta = findRoomMeta(places, roomId);
      if (meta) return `${meta.place.name} · ${meta.room.name}`;
    }
    return roomName || placeName || roomId || '未指定地点';
  }, [places]);

  // Scroll & jump coordination (expands folded past hours automatically)
  const registerHourRef = useCallback((hour: number, el: HTMLDivElement | null) => {
    if (el) slotCardRefs.current.set(hour, el); else slotCardRefs.current.delete(hour);
  }, []);
  const registerSubSlotRef = useCallback((slotId: number, el: HTMLElement | null) => {
    if (el) subSlotCardRefs.current.set(slotId, el); else subSlotCardRefs.current.delete(slotId);
  }, []);

  useEffect(() => {
    const pending = pendingScrollRef.current;
    if (!pending || activeTab !== 'timeline') return;
    const rafId = window.requestAnimationFrame(() => {
      const targetEl = pending.kind === 'now'
        ? ((activeNowSlot ? subSlotCardRefs.current.get(activeNowSlot.id) : undefined) ??
          (currentHour >= 0 ? slotCardRefs.current.get(currentHour) : undefined) ?? null)
        : (slotCardRefs.current.get(pending.hour) ?? null);
      if (targetEl) {
        pendingScrollRef.current = null;
        scrollElementSmoothly(targetEl);
      } else if (currentSlots.length > 0 && (pending.kind !== 'hour' || showPast || !isToday)) {
        pendingScrollRef.current = null;
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [activeTab, showPast, currentSlots, activeNowSlot, currentHour, isToday]);

  const handleJumpToHour = useCallback((hour: number) => {
    const slots = getHourSlots(hour);
    const isFoldedPast = isToday && !showPast && slots.length > 0 && slots.every((s) => isSlotPast(s, nowMinutes, isToday));
    if (activeTab !== 'timeline' || isFoldedPast) {
      pendingScrollRef.current = { kind: 'hour', hour };
      if (isFoldedPast) setShowPast(true);
      if (activeTab !== 'timeline') handleTabChange('timeline');
      return;
    }
    scrollElementSmoothly(slotCardRefs.current.get(hour) ?? null);
  }, [getHourSlots, isToday, showPast, nowMinutes, activeTab, handleTabChange]);

  const handleJumpToNow = useCallback(() => {
    if (!isToday || currentHour < 0) return;
    if (activeTab !== 'timeline') { pendingScrollRef.current = { kind: 'now' }; handleTabChange('timeline'); return; }
    const targetEl = (activeNowSlot ? subSlotCardRefs.current.get(activeNowSlot.id) : undefined) ?? slotCardRefs.current.get(currentHour) ?? null;
    if (targetEl) scrollElementSmoothly(targetEl);
    else { pendingScrollRef.current = { kind: 'now' }; setShowPast(true); }
  }, [isToday, currentHour, activeTab, activeNowSlot, handleTabChange]);

  // Shared optimistic schedule & outfit state updaters
  const patchSlotInSchedule = (slotId: number, patch: Partial<ScheduleSlot>) => {
    setSchedule((prev) => (prev ? { ...prev, slots: prev.slots.map((s) => (s.id === slotId ? { ...s, ...patch } : s)) } : prev));
  };

  const replaceHourInSchedule = (charId: string, date: string, hour: number, nextSlots: ScheduleSlot[]) => {
    setSchedule((prev) => {
      if (!prev || prev.character_id !== charId || (prev.local_date && prev.local_date !== date)) return prev;
      return {
        ...prev,
        slots: [...prev.slots.filter((s) => s.hour !== hour), ...nextSlots].toSorted(
          (a, b) => a.hour - b.hour || a.start_minute - b.start_minute,
        ),
      };
    });
  };

  const syncOutfitState = (charId: string, date: string, outfit: CurrentOutfit | null, weather?: string) => {
    setOutfitContext((prev) => ({
      charId,
      date,
      outfit,
      weather: weather ?? (prev?.date === date ? prev.weather : (currentSchedule?.town_weather ?? '')),
    }));
  };

  const refreshActiveView = async (includeLifeStreams = false) => {
    const view = selectedViewRef.current;
    const tasks: Array<Promise<unknown>> = [refreshWorld({ immediate: true })];
    if (includeLifeStreams) tasks.push(fetchBackstageData(true));
    if (view.charId) {
      tasks.push(fetchScheduleData(view.charId, view.date, true), fetchOutfitContext(view.charId, view.date, true));
      if (includeLifeStreams) tasks.push(fetchDiaryData(view.charId, true));
    }
    await Promise.all(tasks);
  };

  // Action handlers
  const handleTriggerTick = async () => {
    if (ticking) return;
    setTicking(true);
    try {
      const res = await api.triggerBackgroundTick();
      pushToast({ type: 'success', message: formatTickSummary(res) });
      await refreshActiveView(true);
    } catch (err) {
      pushApiError(err, '触发后台生活 Tick 失败');
    } finally {
      setTicking(false);
    }
  };

  const handleGenerate = async (forceUnlocked: boolean) => {
    if (!selectedCharId || isBusyGenerating) return;
    const [targetCharId, targetDate, charName] = [selectedCharId, selectedDate, selectedChar?.name ?? selectedCharId];
    setGenerating(true);
    try {
      await api.generateSchedule({ character_id: targetCharId, date: targetDate, force_unlocked: forceUnlocked });
      pushToast({
        type: 'success',
        message: forceUnlocked
          ? `已为「${charName}」重生成 ${targetDate} 未锁定日程（已锁定及已过去时段保持不变）`
          : `已为「${charName}」生成 ${targetDate} 日程`,
      });
      await refreshActiveView();
    } catch (err) {
      pushApiError(err, forceUnlocked ? '重生成未锁定日程失败' : (targetDate === todayStr ? '生成今日日程失败' : '生成当日日程失败'));
    } finally {
      setGenerating(false);
    }
  };

  const handleRegenerateAll = async () => {
    if (enabledChars.length === 0 || isBusyGenerating) return;
    const targetDate = selectedDate;
    setGeneratingAll(true);
    try {
      const res = await api.generateSchedule({ date: targetDate, force_unlocked: true });
      const count = Array.isArray(res?.schedules) ? res.schedules.length : enabledChars.length;
      pushToast({
        type: 'success',
        message: `已顺序重刷全员（${count} 位角色）在 ${targetDate} 的未锁定日程（已锁定及已过去时段保持不变）`,
      });
      await refreshActiveView();
    } catch (err) {
      pushApiError(err, '重刷全员未锁定日程失败');
    } finally {
      setGeneratingAll(false);
    }
  };

  const handleRefreshAll = () => {
    const view = selectedViewRef.current;
    if (view.charId) {
      void fetchScheduleData(view.charId, view.date);
      void fetchOutfitContext(view.charId, view.date, false, true);
      void fetchDiaryData(view.charId, activeTab !== 'diary');
    }
    void fetchBackstageData(activeTab !== 'backstage');
  };

  const handleSaveWeather = async (nextDraft: string): Promise<boolean> => {
    if (savingWeather) return false;
    const trimmed = nextDraft.trim();
    if (!trimmed) { pushToast({ type: 'error', message: '请输入天气描述' }); return false; }
    if (trimmed.length > 24) { pushToast({ type: 'error', message: '天气描述最多 24 个字' }); return false; }
    const [targetDate, targetCharId] = [selectedDate, selectedCharId];
    setSavingWeather(true);
    try {
      const res = await wardrobeApi.updateTownWeather(trimmed, targetDate);
      const nextWeather = res.weather || trimmed;
      if (targetCharId && selectedViewRef.current.charId === targetCharId && selectedViewRef.current.date === targetDate) {
        syncOutfitState(targetCharId, targetDate, activeOutfit, nextWeather);
      }
      setSchedule((prev) => (prev && (!prev.local_date || prev.local_date === targetDate) ? { ...prev, town_weather: nextWeather } : prev));
      pushToast({
        type: 'success',
        message: targetDate === todayStr ? `今日天气已更新为「${nextWeather}」` : `${targetDate} 天气已更新为「${nextWeather}」`,
      });
      return true;
    } catch (err) {
      pushApiError(err, '保存天气失败');
      return false;
    } finally {
      setSavingWeather(false);
    }
  };

  const handleToggleOutfitPopover = () => {
    setOutfitPopoverOpen((prev) => {
      const next = !prev;
      if (next && selectedCharId) void fetchOutfitContext(selectedCharId, selectedDate, true);
      return next;
    });
  };

  const handleToggleOutfitLock = async () => {
    if (!selectedCharId || lockingOutfit) return;
    const [targetCharId, targetDate, nextLocked] = [selectedCharId, selectedDate, !isOutfitLocked];
    setLockingOutfit(true);
    try {
      const updated = await wardrobeApi.setOutfitLock(targetCharId, nextLocked, targetDate);
      const view = selectedViewRef.current;
      if (view.charId !== targetCharId || view.date !== targetDate) return;
      if (updated) syncOutfitState(targetCharId, targetDate, updated);
      else await fetchOutfitContext(targetCharId, targetDate, true);
      pushToast({ type: 'success', message: nextLocked ? '已锁定今日穿搭，日程重生成不会覆盖' : '已解除今日穿搭锁定' });
      void refreshWorld();
    } catch (err) {
      pushApiError(err, '更新穿搭锁定状态失败');
    } finally {
      setLockingOutfit(false);
    }
  };

  const handleQuickWearItem = async (item: WardrobeItem) => {
    if (!selectedCharId || wearingItemId) return;
    const [targetCharId, targetDate] = [selectedCharId, selectedDate];
    setWearingItemId(item.id);
    try {
      const res = await wardrobeApi.wearOutfit({
        character_id: targetCharId, date: targetDate, wardrobe_item_id: item.id, source: 'manual',
      });
      const view = selectedViewRef.current;
      if (view.charId !== targetCharId || view.date !== targetDate) return;
      if (res.current_outfit) {
        const nextOutfit = res.current_outfit;
        syncOutfitState(targetCharId, targetDate, nextOutfit, res.weather);
        const summary = nextOutfit.description || nextOutfit.name || item.name;
        setSchedule((prev) =>
          prev && prev.character_id === targetCharId && (!prev.local_date || prev.local_date === targetDate)
            ? { ...prev, daily_outfit: summary } : prev,
        );
      }
      pushToast({ type: 'success', message: `${selectedChar?.name ?? '角色'}已换上「${item.name}」` });
      await Promise.all([fetchOutfitContext(targetCharId, targetDate, true), refreshWorld()]);
    } catch (err) {
      pushApiError(err, '换装失败');
    } finally {
      setWearingItemId(null);
    }
  };

  const handleToggleLock = async (slot: ScheduleSlot) => {
    if (lockingSlotId !== null) return;
    setLockingSlotId(slot.id);
    setModalFeedback(null);
    const nextLock = !slot.locked_by_user;
    try {
      const updated = await api.patchScheduleSlot(slot.id, { locked_by_user: nextLock });
      patchSlotInSchedule(slot.id, updated);
      const msg = nextLock ? `已锁定 ${slot.time_label} 时段（重生成不会覆盖）` : `已解锁 ${slot.time_label} 时段`;
      if (activeModal.kind === 'drawer') setModalFeedback({ kind: 'success', text: msg });
      pushToast({ type: 'success', message: msg });
    } catch (err) {
      if (activeModal.kind === 'drawer') {
        setModalFeedback({ kind: 'error', text: formatInlineError(err, '更新锁定状态失败') });
      }
      pushApiError(err, '更新锁定状态失败');
    } finally {
      setLockingSlotId(null);
    }
  };

  const handleInviteSlot = async (slot: ScheduleSlot, fromDrawer = false) => {
    if (!selectedCharId || invitingSlotId !== null) return;
    setInvitingSlotId(slot.id);
    if (fromDrawer) setModalFeedback(null);
    try {
      const res = await api.inviteScheduleSlot({
        character_id: selectedCharId, date: selectedDate, hour: slot.hour, slot_id: slot.id,
        start_minute: slot.start_minute, duration_minutes: slot.duration_minutes,
        room_id: slot.room_id, activity: slot.activity,
      });
      patchSlotInSchedule(slot.id, res.slot);
      setInviteReadyByKey((prev) => ({ ...prev, [`${selectedCharId}:${selectedDate}:${slot.id}`]: res }));
      if (fromDrawer) {
        setModal({ kind: 'none' });
        window.requestAnimationFrame(() => {
          const el = subSlotCardRefs.current.get(slot.id) ?? slotCardRefs.current.get(slot.hour) ?? null;
          scrollElementSmoothly(el);
        });
      }
      pushToast({ type: 'success', message: `已锁定 ${slot.time_label} 与${selectedChar?.name ?? '她'}的约定，可一键发消息邀约！` });
    } catch (err) {
      if (fromDrawer) setModalFeedback({ kind: 'error', text: formatInlineError(err, '锁定约定失败') });
      pushApiError(err, '锁定约定失败');
    } finally {
      setInvitingSlotId(null);
    }
  };

  const handleDismissInviteBanner = useCallback((slotId: number) => {
    const key = `${selectedCharId}:${selectedDate}:${slotId}`;
    setInviteReadyByKey((prev) => {
      if (!(key in prev)) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  }, [selectedCharId, selectedDate]);

  const handleSaveSlotEdit = async (slot: ScheduleSlot, payload: SlotEditSubmitPayload) => {
    if (savingEdit) return;
    const trimmedActivity = payload.activity.trim();
    if (!trimmedActivity) {
      setModalFeedback({ kind: 'error', text: '请填写该时段的活动内容' });
      pushToast({ type: 'error', message: '请填写该时段的活动内容' });
      return;
    }
    setSavingEdit(true);
    setModalFeedback(null);
    try {
      const updated = await api.patchScheduleSlot(slot.id, {
        room_id: payload.room_id, activity: trimmedActivity, detail_note: payload.detail_note,
        companion_with: payload.companion_with, locked_by_user: payload.locked_by_user,
      });
      patchSlotInSchedule(slot.id, updated);
      setModal({ kind: 'none' });
      pushToast({ type: 'success', message: `已保存 ${slot.time_label} 日程改动` });
      await Promise.all([fetchScheduleData(selectedCharId, selectedDate, true), refreshWorld()]);
    } catch (err) {
      setModalFeedback({ kind: 'error', text: formatInlineError(err, '保存时段改动失败') });
      pushApiError(err, '保存时段改动失败');
    } finally {
      setSavingEdit(false);
    }
  };

  const handleSplitHour = async (hour: number, options: SplitHourSubmitOptions) => {
    if (!selectedCharId || splittingActionKey !== null) return;
    const [targetCharId, targetDate] = [selectedCharId, selectedDate];
    setSplittingActionKey(options.mode === 'quarters' ? 'quarters' : `split_${options.splitAtMinute}`);
    setModalFeedback(null);
    try {
      const payload: ScheduleSplitHourPayload = { date: targetDate, hour, mode: options.mode };
      if (options.mode === 'split_at' && options.splitAtMinute) {
        payload.split_at_minute = options.splitAtMinute;
        if (options.secondRoomId) payload.second_room_id = options.secondRoomId;
        if (options.secondActivity) payload.second_activity = options.secondActivity;
      }
      const res = await api.splitScheduleHour(targetCharId, payload);
      if (res.slots.length > 0) replaceHourInSchedule(targetCharId, targetDate, hour, res.slots);
      setModal({ kind: 'none' });
      pushToast({
        type: 'success',
        message: options.mode === 'quarters'
          ? `已将 ${formatHourMinute(hour, 0)} 细化为 4×15 分钟子时段`
          : `已按 ${formatHourMinute(hour, options.splitAtMinute ?? 0)} 切开 ${formatHourMinute(hour, 0)} 时段`,
      });
      await Promise.all([fetchScheduleData(targetCharId, targetDate, true), refreshWorld()]);
    } catch (err) {
      setModalFeedback({ kind: 'error', text: formatInlineError(err, '细化时段失败') });
      pushApiError(err, '细化时段失败');
    } finally {
      setSplittingActionKey(null);
    }
  };

  const handleConfirmMergeHour = async () => {
    if (!selectedCharId || activeModal.kind !== 'merge' || mergingHour !== null) return;
    const [targetHour, targetCharId, targetDate] = [activeModal.hour, selectedCharId, selectedDate];
    const hourSlots = getHourSlots(targetHour);
    const keepSlot = hourSlots.find((s) => isSlotNow(s, nowMinutes, isToday)) ?? hourSlots[0] ?? null;
    setModal({ kind: 'none' });
    setMergingHour(targetHour);
    try {
      const res = await api.mergeScheduleHour(targetCharId, { date: targetDate, hour: targetHour, keep_slot_id: keepSlot?.id });
      if (res.slot?.id) replaceHourInSchedule(targetCharId, targetDate, targetHour, [res.slot]);
      pushToast({ type: 'success', message: `已将 ${formatHourMinute(targetHour, 0)} 合并为整点时段` });
      await Promise.all([fetchScheduleData(targetCharId, targetDate, true), refreshWorld()]);
    } catch (err) {
      pushApiError(err, '合并整点失败');
    } finally {
      setMergingHour(null);
    }
  };

  // Diary provenance lookup (local backstage cache + up to 3×200 timeline pages)
  const handleOpenSourceMessage = async (msgId: number, diary: MemoryItem) => {
    const seq = ++reqSeqRef.current.source;
    const localHit = backstageMessages.find((m) => m.id === msgId) ?? null;
    if (localHit) {
      setSourceModal({ msgId, diary, loading: false, message: localHit, notFound: false });
      return;
    }
    setSourceModal({ msgId, diary, loading: true, message: null, notFound: false });
    try {
      let found: TimelineMessage | null = null;
      let beforeSeq: number | undefined;
      const targetCharId = diary.character_id || selectedCharId;
      for (let page = 0; page < 3 && !found; page += 1) {
        const batch = await api.getTimeline({ character_id: targetCharId || undefined, before_seq: beforeSeq, limit: 200 });
        if (seq !== reqSeqRef.current.source) return;
        found = batch.find((m) => m.id === msgId) ?? null;
        if (found || batch.length < 200) break;
        const minSeq = batch.reduce((min, item) => (item.seq > 0 && item.seq < min ? item.seq : min), Number.POSITIVE_INFINITY);
        if (!Number.isFinite(minSeq) || minSeq <= 1) break;
        beforeSeq = minSeq;
      }
      if (seq !== reqSeqRef.current.source) return;
      setSourceModal({ msgId, diary, loading: false, message: found, notFound: !found });
    } catch {
      if (seq !== reqSeqRef.current.source) return;
      setSourceModal({ msgId, diary, loading: false, message: null, notFound: true });
    }
  };

  // Derived modal targets & compact navigation configs
  const drawerSlot = activeModal.kind === 'drawer' ? (currentSlots.find((s) => s.id === activeModal.slotId) ?? null) : null;
  const drawerHourSlots = drawerSlot ? getHourSlots(drawerSlot.hour) : [];
  const splitTargetHour = activeModal.kind === 'split' ? activeModal.hour : null;
  const mergeConfirmHour = activeModal.kind === 'merge' ? activeModal.hour : null;
  const mergeHourSlots = mergeConfirmHour !== null ? getHourSlots(mergeConfirmHour) : [];
  const mergeKeepSlot = mergeHourSlots.find((s) => isSlotNow(s, nowMinutes, isToday)) ?? mergeHourSlots[0] ?? null;
  const diffOpen = activeModal.kind === 'diff';
  const diffHour = activeModal.kind === 'diff' ? activeModal.hour : null;

  const mergeDialogDescription = useMemo(() => {
    if (mergeConfirmHour === null || mergeHourSlots.length === 0) return '';
    const keep = mergeKeepSlot ? `将保留「${mergeKeepSlot.time_label} · ${mergeKeepSlot.activity}」的内容` : '';
    const lockNote = mergeHourSlots.some((s) => s.locked_by_user)
      ? '（包含已锁定子段，合并后会重新整理为单条整点并记录修订历史）。'
      : '，并记录本次合并修订历史。';
    return `确定将 ${formatHourMinute(mergeConfirmHour, 0)} 的 ${mergeHourSlots.length} 个子时段合并回 1 条整点日程吗？${keep}${lockNote}`;
  }, [mergeConfirmHour, mergeHourSlots, mergeKeepSlot]);

  const planningMenuItems = [
    {
      testId: 'schedule-generate-btn',
      label: generating
        ? (hasExistingSlots ? '重生成未锁定日程中…' : '生成日程中…')
        : (hasExistingSlots ? '重生成未锁定日程' : (isToday ? '生成今日日程' : '生成当日日程')),
      icon: generating ? Loader2 : Sparkles,
      iconCls: `text-[#C86D4E] ${generating ? 'motion-safe:animate-spin' : ''}`,
      itemCls: 'text-[#2C2520] hover:bg-[#FCEEE8] hover:text-[#B35B3D]',
      disabled: !selectedCharId || isBusyGenerating,
      onClick: () => void handleGenerate(hasExistingSlots),
    },
    {
      testId: 'schedule-regen-all-btn',
      label: generatingAll ? '重刷全员日程中…' : '重刷全员未锁定日程',
      icon: generatingAll ? Loader2 : Users,
      iconCls: `text-[#C86D4E] ${generatingAll ? 'motion-safe:animate-spin' : ''}`,
      itemCls: 'text-[#2C2520] hover:bg-[#FCEEE8] hover:text-[#B35B3D]',
      disabled: enabledChars.length === 0 || isBusyGenerating,
      onClick: () => void handleRegenerateAll(),
    },
    {
      testId: 'schedule-menu-tick-btn',
      label: ticking ? '后台生活 Tick 推演中…' : '触发后台生活 Tick',
      icon: ticking ? Loader2 : Play,
      iconCls: `text-[#5E836D] ${ticking ? 'motion-safe:animate-spin' : ''}`,
      itemCls: 'text-[#2C2520] hover:bg-[#EEF4F0] hover:text-[#355A44]',
      disabled: ticking,
      onClick: () => void handleTriggerTick(),
    },
    {
      dividerBefore: true,
      testId: 'schedule-refresh-btn',
      label: '刷新数据',
      icon: RefreshCw,
      iconCls: loading ? 'motion-safe:animate-spin' : '',
      itemCls: 'text-[#534A43] hover:bg-[#FAF7F2] hover:text-[#2C2520]',
      disabled: loading || loadingBackstage || loadingDiaries,
      onClick: handleRefreshAll,
    },
    ...(isToday && currentHour >= 0 && hasExistingSlots ? [{
      testId: 'schedule-menu-jump-now-btn',
      label: `定位此刻 (${formatHourMinute(currentHour, currentMinute ?? 0)})`,
      icon: Crosshair,
      iconCls: '',
      itemCls: 'text-[#B35B3D] hover:bg-[#FCEEE8] tabular-nums',
      disabled: false,
      onClick: handleJumpToNow,
    }] : []),
  ];

  const primaryTabs = [
    {
      key: 'timeline' as const,
      id: `${tabIdPrefix}-tab-timeline`,
      label: '日程',
      testId: 'schedule-tab-timeline',
      icon: CalendarClock,
      activeIconCls: 'text-[#C86D4E]',
      badgeCount: 0,
      activeBadgeCls: '',
      unreadCount: 0,
      unreadTestId: undefined,
      unreadAriaNoun: '',
    },
    {
      key: 'backstage' as const,
      id: `${tabIdPrefix}-tab-backstage`,
      label: '小剧场',
      testId: 'schedule-tab-backstage',
      icon: MessageCircle,
      activeIconCls: 'text-[#C86D4E]',
      badgeCount: backstageSceneCount,
      activeBadgeCls: 'bg-[#FCEEE8] text-[#B35B3D]',
      unreadCount: unreadBackstageCount,
      unreadTestId: 'schedule-tab-backstage-unread',
      unreadAriaNoun: '条未读小剧场',
    },
    {
      key: 'diary' as const,
      id: `${tabIdPrefix}-tab-diary`,
      label: '日记',
      testId: 'schedule-tab-diary',
      icon: BookOpen,
      activeIconCls: 'text-[#5E836D]',
      badgeCount: diaries.length,
      activeBadgeCls: 'bg-[#ECF4EE] text-[#355A44]',
      unreadCount: unreadDiaryCount,
      unreadTestId: 'schedule-tab-diary-unread',
      unreadAriaNoun: '篇未读日记',
    },
  ];
  const activeTabLabelId = primaryTabs.find((t) => t.key === activeTab)?.id ?? `${tabIdPrefix}-tab-timeline`;
  const isAnyPlanningJobRunning = isBusyGenerating || ticking;
  const rootStyle = useMemo(() => ({ '--sched-sticky-top': `${stickyTopOffset}px` }) as CSSProperties, [stickyTopOffset]);

  return (
    <div data-testid="schedule-page" style={rootStyle} className="w-full min-w-0 flex-1 flex flex-col">
      <h1 className="visually-hidden">今日日程、小剧场与角色日记</h1>

      {/* Sticky Compact Control Bar */}
      <div
        style={{ top: 'var(--sched-sticky-top, 0px)' }}
        className="sticky z-20 w-full bg-[#FAF7F2]/95 backdrop-blur-sm border-b border-[#E8E0D5]/80"
      >
        <div className="max-w-6xl mx-auto w-full px-3 sm:px-6">
          {/* Row 1: Character Switcher + Date Stepper + Overflow Planning Menu */}
          <div className="flex items-center justify-between gap-2 py-1.5 min-w-0">
            <div
              role="group" aria-label="切换角色"
              className="flex flex-nowrap items-center gap-1.5 min-w-0 flex-1 overflow-x-auto no-scrollbar pt-1.5 pb-1"
            >
              {enabledChars.map((ch) => {
                const active = ch.id === selectedCharId;
                return (
                  <button
                    key={ch.id} type="button" data-testid={`schedule-char-tab-${ch.id}`}
                    aria-pressed={active} onClick={() => handleSelectChar(ch.id)}
                    className={`shrink-0 min-h-8 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-semibold motion-safe:transition-colors whitespace-nowrap cursor-pointer ${FOCUS_RING} ${
                      active
                        ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] shadow-2xs'
                        : 'bg-white/90 border-[#E6DDD0] text-[#534A43] hover:border-[#D4C5B4] hover:text-[#2C2520]'
                    }`}
                  >
                    <StorybookAvatar char={ch} size={22} moodWhisper={ch.mood_whisper} />
                    <span>{ch.name}</span>
                    {ch.room_name && (
                      <span className="hidden lg:inline text-[11px] font-normal opacity-75">· {ch.room_name}</span>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="shrink-0 flex items-center gap-1 sm:gap-1.5">
              {/* Date Stepper: < 12/09 周三 > + native date picker */}
              <div className="inline-flex items-center rounded-full bg-white border border-[#E6DDD0] shadow-2xs">
                <button
                  type="button" aria-label="前一天"
                  onClick={() => handleSelectDate(shiftDateStr(selectedDate, -1))}
                  className={`min-w-7 min-h-8 inline-flex items-center justify-center rounded-l-full text-[#6E6259] hover:bg-[#FAF7F2] hover:text-[#2C2520] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                >
                  <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
                </button>

                <div className="relative inline-flex items-center min-h-8 px-1.5 sm:px-2 text-[11px] sm:text-xs font-semibold text-[#2C2520] rounded-md focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[#C86D4E]">
                  <Calendar className="hidden sm:inline-block w-3.5 h-3.5 text-[#C86D4E] mr-1 shrink-0" aria-hidden="true" />
                  <span className="tabular-nums whitespace-nowrap select-none">{formatShortDate(selectedDate)}</span>
                  <input
                    type="date" aria-label="选择日程日期" value={selectedDate}
                    onClick={(e) => { try { e.currentTarget.showPicker?.(); } catch { /* native fallback */ } }}
                    onChange={(e) => { if (e.target.value) handleSelectDate(e.target.value); }}
                    className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
                  />
                </div>

                <button
                  type="button" aria-label="后一天"
                  onClick={() => handleSelectDate(shiftDateStr(selectedDate, 1))}
                  className={`min-w-7 min-h-8 inline-flex items-center justify-center rounded-r-full text-[#6E6259] hover:bg-[#FAF7F2] hover:text-[#2C2520] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                >
                  <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>

              {!isToday && (
                <button
                  type="button" data-testid="schedule-back-today-btn"
                  onClick={() => handleSelectDate(todayStr)}
                  className={`min-h-8 px-2.5 py-1 rounded-full bg-[#FCEEE8] hover:bg-[#F7DFD3] border border-[#EFC8B7] text-[#B35B3D] text-[11px] font-semibold whitespace-nowrap motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                >
                  回今天
                </button>
              )}

              {/* Overflow Planning Menu ("···") */}
              <div ref={moreMenuContainerRef} className="relative">
                <button
                  ref={moreMenuTriggerRef} id={moreMenuTriggerId} type="button"
                  data-testid="schedule-more-actions-btn" aria-label="日程规划与更多操作"
                  aria-haspopup="menu" aria-expanded={moreMenuOpen}
                  aria-controls={moreMenuOpen ? moreMenuId : undefined}
                  aria-busy={isAnyPlanningJobRunning || undefined}
                  title={isAnyPlanningJobRunning ? '正在执行规划任务…' : '更多日程规划操作'}
                  onClick={() => setMoreMenuOpen((prev) => !prev)}
                  onKeyDown={(e) => {
                    if ((e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ') && !moreMenuOpen) {
                      e.preventDefault();
                      moreMenuEnterFocusRef.current = true;
                      setMoreMenuOpen(true);
                    }
                  }}
                  className={`min-w-8 min-h-8 inline-flex items-center justify-center rounded-full border motion-safe:transition-colors cursor-pointer ${FOCUS_RING} ${
                    moreMenuOpen
                      ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D]'
                      : 'bg-white border-[#E6DDD0] text-[#5E5248] hover:border-[#D4C5B4] hover:text-[#2C2520]'
                  }`}
                >
                  {isAnyPlanningJobRunning
                    ? <Loader2 className="w-4 h-4 text-[#C86D4E] motion-safe:animate-spin" aria-hidden="true" />
                    : <MoreHorizontal className="w-4 h-4" aria-hidden="true" />}
                </button>

                {moreMenuOpen && (
                  <div
                    ref={moreMenuPanelRef} id={moreMenuId} role="menu" aria-labelledby={moreMenuTriggerId}
                    onKeyDown={handleMoreMenuKeyDown}
                    className="absolute right-0 top-full mt-1.5 z-30 w-60 max-w-[calc(100vw-1.5rem)] rounded-2xl bg-[#FFFDFA] border border-[#E6DDD0] shadow-[0_12px_36px_rgba(44,37,32,0.14)] p-1.5 space-y-0.5"
                  >
                    {planningMenuItems.map((item) => {
                      const Icon = item.icon;
                      return (
                        <Fragment key={item.testId}>
                          {item.dividerBefore && <div role="separator" className="my-1 border-t border-[#EFE8DC]" />}
                          <button
                            type="button" role="menuitem" data-testid={item.testId} disabled={item.disabled}
                            onClick={() => { setMoreMenuOpen(false); item.onClick(); }}
                            className={`${MENU_ITEM_BASE} ${item.itemCls}`}
                          >
                            <Icon className={`w-3.5 h-3.5 shrink-0 ${item.iconCls}`} aria-hidden="true" />
                            <span className="truncate">{item.label}</span>
                          </button>
                        </Fragment>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Row 2: Three Equal Primary Tabs (日程 · 小剧场 · 日记) */}
          <div className="flex items-center justify-between gap-2 pb-1.5 min-w-0">
            <div
              role="tablist" aria-label="日程、小剧场与日记视图切换" onKeyDown={handleTabListKeyDown}
              {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
              className="inline-flex flex-nowrap overflow-x-auto no-scrollbar tide-tab-scroll max-w-full items-center gap-1"
            >
              {primaryTabs.map((tab) => {
                const Icon = tab.icon;
                const selected = activeTab === tab.key;
                const unreadText = tab.unreadCount > 99 ? '99+' : `+${tab.unreadCount}`;
                return (
                  <button
                    key={tab.key} id={tab.id} type="button" role="tab" aria-selected={selected}
                    tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : selected ? 0 : -1}
                    data-testid={tab.testId} onClick={() => handleTabChange(tab.key)}
                    onFocus={(e) => scrollTabIntoView(e.currentTarget)}
                    {...(selected ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
                    className={`tide-tab shrink-0 whitespace-nowrap min-h-9 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING} ${
                      selected ? 'text-[#2C2520]' : 'text-[#73665C] hover:text-[#2C2520] hover:bg-[#EFE9DF]/60'
                    }`}
                  >
                    <Icon className={`w-3.5 h-3.5 shrink-0 ${selected ? tab.activeIconCls : 'opacity-75'}`} aria-hidden="true" />
                    <span>{tab.label}</span>
                    {tab.badgeCount > 0 && (
                      <span
                        aria-hidden="true"
                        className={`inline-flex items-center justify-center min-w-4 h-4 px-1.5 rounded-full text-[10px] font-semibold tabular-nums leading-none ${
                          selected ? tab.activeBadgeCls : 'bg-[#EFE9DF] text-[#7A6C61]'
                        }`}
                      >
                        {tab.badgeCount}
                      </span>
                    )}
                    {tab.unreadCount > 0 && (
                      <>
                        <span
                          data-testid={tab.unreadTestId}
                          aria-hidden="true"
                          title={`${tab.unreadCount} ${tab.unreadAriaNoun}`}
                          className="inline-flex items-center justify-center min-w-[18px] h-[18px] px-1.5 rounded-full border border-transparent bg-[#D93829] text-white text-[10px] font-bold tabular-nums leading-none shadow-xs"
                        >
                          {unreadText}
                        </span>
                        <span className="visually-hidden">
                          ，{tab.unreadCount} {tab.unreadAriaNoun}
                        </span>
                      </>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Main Content Stage */}
      <div className="max-w-6xl mx-auto w-full px-3 sm:px-6 pt-3.5 pb-6 sm:pt-5 sm:pb-8 flex-1 min-w-0">
        {enabledChars.length === 0 ? (
          <div className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-8 text-center space-y-2">
            <p className="text-sm font-semibold text-[#2C2520]">还没有启用的小镇角色</p>
            <p className="text-xs text-[#6E6259]">请先前往左侧「角色管理」创建或启用角色。</p>
          </div>
        ) : (
          <div role="tabpanel" aria-labelledby={activeTabLabelId} className="min-w-0">
            {activeTab === 'timeline' && selectedChar && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-5 items-start min-w-0">
                <div className="lg:col-span-4 lg:sticky lg:top-[calc(var(--sched-sticky-top,0px)+116px)] lg:self-start lg:max-h-[calc(100dvh-var(--sched-sticky-top,0px)-132px)] lg:overflow-y-auto tide-thin-scrollbar min-w-0">
                  <NowSpotlightCard
                    character={selectedChar} selectedDate={selectedDate} todayStr={todayStr} isToday={isToday}
                    nowMinutes={nowMinutes} currentHour={currentHour} currentMinute={currentMinute}
                    slots={currentSlots} revisionCount={currentRevisions.length}
                    onOpenRevisions={() => setModal({ kind: 'diff', hour: null })}
                    weatherText={displayWeather} rawWeatherValue={rawWeatherValue} savingWeather={savingWeather}
                    onSaveWeather={handleSaveWeather} outfitLabel={outfitBadgeLabel} isOutfitLocked={isOutfitLocked}
                    outfitPopoverOpen={outfitPopoverOpen} onOpenOutfitPopover={handleToggleOutfitPopover}
                    userBadgeName={userBadgeName} resolveLocationLabel={resolveLocationLabel}
                    invitingSlotId={invitingSlotId} onInviteSlot={handleInviteSlot}
                    onJumpToHour={handleJumpToHour} onJumpToNow={handleJumpToNow}
                  />
                </div>

                <div className="lg:col-span-8 min-w-0">
                  <ScheduleTimelineView
                    characterId={selectedChar.id} characterName={selectedChar.name} characterRoomId={selectedChar.room_id}
                    selectedDate={selectedDate} todayStr={todayStr} isToday={isToday} nowMinutes={nowMinutes}
                    slots={currentSlots} revisionsByHour={revisionsByHour}
                    loading={loading && !currentSchedule} generating={generating}
                    userRoomId={userRoomId} userBadgeName={userBadgeName} charNameMap={charNameMap}
                    resolveLocationLabel={resolveLocationLabel} invitingSlotId={invitingSlotId}
                    inviteReadyBySlotId={activeInviteReadyBySlotId} showPast={showPast} onToggleShowPast={setShowPast}
                    onGenerateSchedule={() => handleGenerate(false)} onInviteSlot={handleInviteSlot}
                    onManageSlot={(slot) => setModal({ kind: 'drawer', slotId: slot.id })}
                    onOpenRevisionDiff={(hour) => setModal({ kind: 'diff', hour })}
                    onDismissInviteBanner={handleDismissInviteBanner}
                    registerHourRef={registerHourRef} registerSubSlotRef={registerSubSlotRef}
                  />
                </div>
              </div>
            )}

            {activeTab === 'backstage' && (
              <BackstageTabView
                messages={backstageMessages} loading={loadingBackstage} ticking={ticking}
                selectedCharId={selectedCharId} charMap={charMap} charNameMap={charNameMap}
                resolveLocationLabel={resolveLocationLabel} onTriggerTick={handleTriggerTick}
                onRefresh={() => fetchBackstageData()}
              />
            )}

            {activeTab === 'diary' && (
              <DiaryTabView
                characterName={selectedChar?.name ?? ''} selectedDate={selectedDate} todayStr={todayStr}
                diaries={diaries} loading={loadingDiaries} filterMode={diaryFilterMode}
                dateLinkedExplicitly={dateLinkedExplicitly}
                onChangeFilterMode={(mode) => { setDiaryFilterMode(mode); setDateLinkedExplicitly(true); }}
                onRefresh={() => { if (selectedCharId) return fetchDiaryData(selectedCharId); }}
                onOpenDiarySource={handleOpenSourceMessage}
              />
            )}
          </div>
        )}
      </div>

      {/* Drawers, Modals & Popovers */}
      <SlotActionDrawer
        slot={drawerSlot} characterName={selectedChar?.name} places={places}
        otherCharacters={otherChars} userBadgeName={userBadgeName}
        locationLabel={drawerSlot ? resolveLocationLabel(drawerSlot.room_id, drawerSlot.place_name, drawerSlot.room_name) : undefined}
        canInvite={drawerSlot ? isSlotFutureOrCurrent(drawerSlot, nowMinutes, isToday, selectedDate, todayStr) : false}
        isSplitHour={isHourSlotsSplit(drawerHourSlots)} canSplit={drawerHourSlots.length < 4}
        revisionCount={drawerSlot ? (revisionsByHour.get(drawerSlot.hour)?.length ?? 0) : 0}
        saving={savingEdit}
        locking={drawerSlot !== null && lockingSlotId === drawerSlot.id}
        inviting={drawerSlot !== null && invitingSlotId === drawerSlot.id}
        merging={drawerSlot !== null && mergingHour === drawerSlot.hour}
        actionFeedback={activeModal.kind === 'drawer' ? modalFeedback : null}
        onClose={() => setModal({ kind: 'none' })} onSave={handleSaveSlotEdit}
        onToggleLock={handleToggleLock} onInvite={(slot) => handleInviteSlot(slot, true)}
        onOpenSplit={(hour) => { setSplittingActionKey(null); setModal({ kind: 'split', hour }); }}
        onRequestMerge={(hour) => setModal({ kind: 'merge', hour })}
        onOpenRevisions={(hour) => setModal({ kind: 'diff', hour })}
      />

      <SplitHourDialog
        hour={splitTargetHour} hourSlots={splitTargetHour !== null ? getHourSlots(splitTargetHour) : []}
        places={places} splittingActionKey={splittingActionKey}
        actionFeedback={activeModal.kind === 'split' ? modalFeedback : null}
        onSplit={handleSplitHour} onClose={() => setModal({ kind: 'none' })}
      />

      <ConfirmDialog
        open={mergeConfirmHour !== null}
        title={mergeConfirmHour !== null ? `合并 ${formatHourMinute(mergeConfirmHour, 0)} 为整点时段？` : '合并整点时段'}
        description={mergeDialogDescription}
        confirmLabel="确认合并" cancelLabel="取消" danger={false} busy={mergingHour !== null}
        testId="schedule-merge-confirm-dialog" cancelTestId="schedule-merge-cancel-btn" confirmTestId="schedule-merge-confirm-btn"
        onConfirm={() => void handleConfirmMergeHour()} onCancel={() => setModal({ kind: 'none' })}
      />

      <RevisionDiffDialog
        open={diffOpen} hour={diffHour} date={selectedDate} characterName={selectedChar?.name}
        revisions={diffHour !== null ? (revisionsByHour.get(diffHour) ?? []) : currentRevisions}
        currentSlots={diffHour !== null ? getHourSlots(diffHour) : currentSlots}
        places={places} onClose={() => setModal({ kind: 'none' })}
      />

      <DiarySourceDialog
        source={sourceModal} selectedCharId={selectedCharId} userBadgeName={userBadgeName}
        charNameMap={charNameMap} places={places} onClose={closeSourceModal}
      />

      <OutfitQuickPopover
        open={outfitPopoverOpen} onClose={() => setOutfitPopoverOpen(false)}
        character={selectedChar} outfit={activeOutfit} items={currentWardrobeItems}
        title={`${selectedChar?.name ? `${selectedChar.name} · ` : ''}${isToday ? '今日穿搭' : `${selectedDate} 穿搭`}`}
        fallbackDescription={currentSchedule?.daily_outfit?.trim() || undefined}
        loadingItems={loadingOutfit} loadError={outfitLoadError}
        onRetryLoad={() => { if (selectedCharId) void fetchOutfitContext(selectedCharId, selectedDate, false, true); }}
        locking={lockingOutfit} onToggleLock={handleToggleOutfitLock}
        wearingItemId={wearingItemId} onQuickWear={handleQuickWearItem}
        onOpenLightbox={(payload) => setLightbox(payload)}
        wardrobeLinkLabel="打开完整衣橱" wornBadgeLabel="当前穿着" showAvatar={false}
        testIds={{
          dialog: 'schedule-outfit-popover', source: 'schedule-outfit-source', thumb: 'schedule-outfit-thumb',
          lockBtn: 'schedule-outfit-lock-btn', wearItemPrefix: 'schedule-quick-wear-', openWardrobeLink: 'schedule-open-wardrobe-link',
        }}
      />

      <ImageLightbox
        src={lightbox?.src ?? null} alt={lightbox?.alt} caption={lightbox?.caption}
        onClose={() => setLightbox(null)}
      />
    </div>
  );
}
