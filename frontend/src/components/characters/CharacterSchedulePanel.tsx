import {
  Fragment,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
} from 'react';
import {
  Calendar,
  CalendarClock,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  GitCompareArrows,
  Loader2,
  MoreHorizontal,
  PauseCircle,
  Play,
  RefreshCw,
  Sparkles,
  Users,
} from 'lucide-react';
import { ConfirmDialog } from '../ConfirmDialog';
import { ImageLightbox } from '../ImageLightbox';
import { OutfitQuickPopover } from '../OutfitQuickPopover';
import { NowSpotlightCard } from '../schedule/NowSpotlightCard';
import {
  RevisionDiffDialog,
  SplitHourDialog,
  type SplitHourSubmitOptions,
} from '../schedule/ScheduleDialogs';
import { ScheduleTimelineView } from '../schedule/ScheduleTimelineView';
import { SlotActionDrawer, type SlotEditSubmitPayload } from '../schedule/SlotActionDrawer';
import {
  formatHourMinute,
  formatShortDate,
  getLocalTodayStr,
  isSlotFutureOrCurrent,
  isSlotNow,
  isSlotPast,
  shiftDateStr,
} from '../schedule/scheduleHelpers';
import { ApiError, api } from '../../lib/api';
import { CHARACTER_ARCHIVE_COPY } from '../../lib/characterArchive';
import type {
  BackgroundTickResult,
  Character,
  CurrentOutfit,
  ScheduleInviteResponse,
  ScheduleResponse,
  ScheduleRevision,
  ScheduleSlot,
  ScheduleSplitHourPayload,
  WardrobeItem,
} from '../../lib/types';
import { wardrobeApi } from '../../lib/wardrobeApi';
import { townWs } from '../../lib/ws';
import { findRoomMeta, useAppStore } from '../../stores/appStore';

export interface CharacterSchedulePanelProps {
  character: Character;
  initialDate?: string;
  onDateChange?: (date: string) => void;
}

type PendingScrollTarget = { kind: 'hour'; hour: number } | { kind: 'now' };
type ActiveModal =
  | { kind: 'none' }
  | { kind: 'drawer'; slotId: number }
  | { kind: 'split'; hour: number }
  | { kind: 'merge'; hour: number }
  | { kind: 'diff'; hour: number | null };

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const MENU_ITEM_BASE =
  `w-full min-h-9 flex items-center gap-2.5 px-3 py-2 rounded-xl text-left text-xs font-medium disabled:opacity-45 disabled:cursor-not-allowed motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`;
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function isValidIsoDate(val: string | null | undefined): val is string {
  if (!val || !ISO_DATE_RE.test(val)) return false;
  const [y, m, d] = val.split('-').map((n) => Number.parseInt(n, 10));
  if (m < 1 || m > 12 || d < 1 || d > 31) return false;
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
}

function getTzClockSnapshot(
  tz: string,
  now: Date,
): { todayStr: string; hour: number; minute: number } {
  try {
    const parts = new Intl.DateTimeFormat('en-CA', {
      timeZone: tz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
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
  return (
    slots.length > 1 ||
    (slots.length === 1 && (slots[0].start_minute !== 0 || slots[0].duration_minutes !== 60))
  );
}

function formatTickSummary(res: BackgroundTickResult | null | undefined): string {
  const tick = (res?.tick ?? res ?? {}) as Record<string, unknown>;
  const countOf = (v: unknown) => (typeof v === 'number' ? v : Array.isArray(v) ? v.length : 0);
  const parts: string[] = [];
  if (typeof tick.current_hour === 'number') parts.push(formatHourMinute(tick.current_hour, 0));
  if (typeof tick.advanced_slots === 'number' && tick.advanced_slots > 0) {
    parts.push(`推进 ${tick.advanced_slots} 条日程`);
  }
  if (Array.isArray(tick.moved_characters) && tick.moved_characters.length > 0) {
    parts.push(`${tick.moved_characters.length} 位角色更新位置`);
  }
  const bsCount = countOf(tick.backstage_generated ?? tick.backstage_count);
  const dyCount = countOf(tick.diaries_generated ?? tick.diary_count);
  if (bsCount > 0) parts.push(`生成 ${bsCount} 段幕后`);
  if (dyCount > 0) parts.push(`写入 ${dyCount} 篇日记`);
  return parts.length > 0
    ? `后台生活 Tick 完成（${parts.join(' · ')}）`
    : '已触发后台生活 Tick，并刷新当日日程';
}

function scrollElementSmoothly(el: HTMLElement | null) {
  if (!el) return;
  const reduced =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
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

/**
 * Self-contained daily schedule panel embedded as the 3rd tab inside CharactersPage.
 * Reuses schedule/* components & OutfitQuickPopover without duplicating any character switcher.
 */
export function CharacterSchedulePanel({
  character,
  initialDate,
  onDateChange,
}: CharacterSchedulePanelProps) {
  const characters = useAppStore((s) => s.characters);
  const places = useAppStore((s) => s.places);
  const userRoomId = useAppStore((s) => s.userRoomId);
  const systemConfig = useAppStore((s) => s.systemConfig);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const refreshWorld = useAppStore((s) => s.refreshWorld);

  const characterId = character.id;

  // Minute ticker keeps `nowMinutes` & midnight rollover accurate
  const [clockNow, setClockNow] = useState<Date>(() => new Date());
  useEffect(() => {
    const id = window.setInterval(() => setClockNow(new Date()), 30_000);
    return () => window.clearInterval(id);
  }, []);

  const tz = systemConfig?.system_timezone || 'Asia/Shanghai';
  const tzClock = useMemo(() => getTzClockSnapshot(tz, clockNow), [tz, clockNow]);
  const todayStr = tzClock.todayStr;
  const userBadgeName = systemConfig?.user_persona?.name?.trim() || '你';

  const enabledChars = useMemo(() => characters.filter((c) => c.enabled), [characters]);
  const otherChars = useMemo(
    () => enabledChars.filter((c) => c.id !== characterId),
    [enabledChars, characterId],
  );
  const charNameMap = useMemo(() => new Map(characters.map((c) => [c.id, c.name])), [characters]);

  // Date state synced cleanly with optional `initialDate` URL prop (supports Back/Forward without self-loops)
  const validInitialDate = isValidIsoDate(initialDate) ? initialDate : undefined;
  const [selectedDate, setSelectedDate] = useState<string>(() => validInitialDate ?? todayStr);
  const prevInitialDatePropRef = useRef<string | undefined>(validInitialDate);

  useEffect(() => {
    if (validInitialDate === prevInitialDatePropRef.current) return;
    prevInitialDatePropRef.current = validInitialDate;
    setSelectedDate(validInitialDate ?? todayStr);
  }, [validInitialDate, todayStr]);

  // Schedule, single active modal & action busy states
  const [schedule, setSchedule] = useState<ScheduleResponse | null>(null);
  const [scheduleFetchedAt, setScheduleFetchedAt] = useState(0);
  const [revisions, setRevisions] = useState<ScheduleRevision[]>([]);
  const [activeModal, setActiveModal] = useState<ActiveModal>({ kind: 'none' });
  const [modalFeedback, setModalFeedback] = useState<{
    kind: 'error' | 'success';
    text: string;
  } | null>(null);
  const [showPast, setShowPast] = useState(false);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [generatingAll, setGeneratingAll] = useState(false);
  const [ticking, setTicking] = useState(false);
  const [lockingSlotId, setLockingSlotId] = useState<number | null>(null);
  const [invitingSlotId, setInvitingSlotId] = useState<number | null>(null);
  const [inviteReadyByKey, setInviteReadyByKey] = useState<
    Record<string, ScheduleInviteResponse>
  >({});
  const [savingEdit, setSavingEdit] = useState(false);
  const [splittingActionKey, setSplittingActionKey] = useState<string | null>(null);
  const [mergingHour, setMergingHour] = useState<number | null>(null);

  // Outfit, per-character wardrobe cache & weather states
  const [outfitContext, setOutfitContext] = useState<{
    charId: string;
    date: string;
    outfit: CurrentOutfit | null;
    weather: string;
  } | null>(null);
  const wardrobeCacheRef = useRef<Map<string, WardrobeItem[]>>(new Map());
  const [wardrobeState, setWardrobeState] = useState<{ charId: string; items: WardrobeItem[] }>({
    charId: '',
    items: [],
  });
  const [loadingOutfit, setLoadingOutfit] = useState(false);
  const [outfitLoadError, setOutfitLoadError] = useState<string | null>(null);
  const [savingWeather, setSavingWeather] = useState(false);
  const [outfitPopoverOpen, setOutfitPopoverOpen] = useState(false);
  const [lockingOutfit, setLockingOutfit] = useState(false);
  const [wearingItemId, setWearingItemId] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<{ src: string; alt?: string; caption?: string } | null>(
    null,
  );

  // Overflow planning menu ("···"), sequence guards & DOM refs
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);
  const moreMenuContainerRef = useRef<HTMLDivElement | null>(null);
  const moreMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const moreMenuPanelRef = useRef<HTMLDivElement | null>(null);
  const moreMenuEnterFocusRef = useRef<'first' | 'last' | null>(null);
  const moreMenuTriggerId = useId();
  const moreMenuId = useId();

  const mountedRef = useRef(true);
  const reqSeqRef = useRef({ schedule: 0, outfit: 0 });
  const selectedViewRef = useRef({ charId: characterId, date: selectedDate });
  selectedViewRef.current = { charId: characterId, date: selectedDate };
  const activeModalRef = useRef<ActiveModal>(activeModal);
  activeModalRef.current = activeModal;
  const slotCardRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const subSlotCardRefs = useRef<Map<number, HTMLElement>>(new Map());
  const pendingScrollRef = useRef<PendingScrollTarget | null>(null);

  const isSameActiveView = (targetCharId: string, targetDate: string): boolean =>
    mountedRef.current &&
    selectedViewRef.current.charId === targetCharId &&
    selectedViewRef.current.date === targetDate;

  const setModal = useCallback((next: ActiveModal) => {
    setModalFeedback(null);
    setActiveModal(next);
  }, []);

  // Invalidate in-flight fetches on unmount so stale errors/refetches never fire after leaving tab
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      reqSeqRef.current.schedule += 1;
      reqSeqRef.current.outfit += 1;
    };
  }, []);

  // Overflow planning menu dismiss (outside click, focusout, Esc) & keyboard entry focus
  useEffect(() => {
    if (!moreMenuOpen) return;
    const focusTarget = moreMenuEnterFocusRef.current;
    if (focusTarget) {
      moreMenuEnterFocusRef.current = null;
      window.requestAnimationFrame(() => {
        const items = Array.from(
          moreMenuPanelRef.current?.querySelectorAll<HTMLButtonElement>(
            '[role="menuitem"]:not([disabled])',
          ) ?? [],
        );
        if (items.length === 0) return;
        (focusTarget === 'last' ? items[items.length - 1] : items[0])?.focus();
      });
    }
    const closeIfOutside = (target: EventTarget | null) => {
      if (moreMenuContainerRef.current && !moreMenuContainerRef.current.contains(target as Node)) {
        setMoreMenuOpen(false);
      }
    };
    const onPointerDown = (e: PointerEvent) => closeIfOutside(e.target);
    const onFocusIn = (e: FocusEvent) => closeIfOutside(e.target);
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setMoreMenuOpen(false);
        moreMenuTriggerRef.current?.focus();
      }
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
    const items = Array.from(
      e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="menuitem"]:not([disabled])'),
    );
    if (items.length === 0) return;
    const idx = items.indexOf(document.activeElement as HTMLButtonElement);
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      items[(idx + 1 + items.length) % items.length]?.focus();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      items[(idx - 1 + items.length) % items.length]?.focus();
    } else if (e.key === 'Home') {
      e.preventDefault();
      items[0]?.focus();
    } else if (e.key === 'End') {
      e.preventDefault();
      items[items.length - 1]?.focus();
    } else if (e.key === 'Tab') {
      setMoreMenuOpen(false);
    }
  };

  const handleSelectDate = useCallback(
    (nextDate: string) => {
      if (!isValidIsoDate(nextDate)) return;
      setSelectedDate(nextDate);
      onDateChange?.(nextDate);
    },
    [onDateChange],
  );

  // Race-guarded data fetchers (sequence number refs prevent stale character/date overwrites)
  const fetchScheduleData = useCallback(
    async (charId: string, date: string, silent = false) => {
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
        if (seq === reqSeqRef.current.schedule && !silent) {
          pushApiError(err, '加载日程失败');
        }
      } finally {
        if (seq === reqSeqRef.current.schedule && !silent) {
          setLoading(false);
        }
      }
    },
    [pushApiError],
  );

  const fetchOutfitContext = useCallback(
    async (charId: string, date: string, silent = false, forceWardrobe = false) => {
      if (!charId) return;
      const seq = ++reqSeqRef.current.outfit;
      const cached = !forceWardrobe ? wardrobeCacheRef.current.get(charId) : undefined;
      if (cached) {
        setWardrobeState((prev) =>
          prev.charId === charId && prev.items === cached ? prev : { charId, items: cached },
        );
      }
      if (!silent) {
        setLoadingOutfit(true);
        setOutfitLoadError(null);
      }
      try {
        const [outfitRes, itemsRes] = await Promise.all([
          wardrobeApi.getCurrentOutfit(charId, date),
          cached ? Promise.resolve(cached) : wardrobeApi.listWardrobeItems(charId),
        ]);
        if (seq !== reqSeqRef.current.outfit) return;
        wardrobeCacheRef.current.set(charId, itemsRes);
        setOutfitContext({
          charId,
          date,
          outfit: outfitRes.current_outfit,
          weather: outfitRes.weather,
        });
        setWardrobeState({ charId, items: itemsRes });
        setOutfitLoadError(null);
      } catch (err) {
        if (seq !== reqSeqRef.current.outfit) return;
        console.warn('[CharacterSchedulePanel] fetchOutfitContext failed:', err);
        if (!silent) setOutfitLoadError('衣橱与穿搭详情加载失败，请稍后重试');
      } finally {
        if (seq === reqSeqRef.current.outfit && !silent) {
          setLoadingOutfit(false);
        }
      }
    },
    [],
  );

  // Clean all transient dialogs/popovers & reload when switching character or date
  useEffect(() => {
    if (!characterId) return;
    setModal({ kind: 'none' });
    setLightbox(null);
    pendingScrollRef.current = null;
    setOutfitPopoverOpen(false);
    setMoreMenuOpen(false);
    setShowPast(false);
    void fetchScheduleData(characterId, selectedDate);
    void fetchOutfitContext(characterId, selectedDate);
  }, [characterId, selectedDate, setModal, fetchScheduleData, fetchOutfitContext]);

  // Real-time WebSocket synchronization for schedule, movement, outfit & wardrobe changes
  useEffect(() => {
    if (!characterId) return;
    return townWs.subscribeTypes(
      ['schedule.updated', 'character.moved', 'outfit.updated', 'wardrobe.updated'],
      (msg) => {
        const targetCharId = typeof msg.character_id === 'string' ? msg.character_id : null;
        const affectsChar = !targetCharId || targetCharId === characterId;
        if (msg.type === 'wardrobe.updated') {
          if (targetCharId) wardrobeCacheRef.current.delete(targetCharId);
          else wardrobeCacheRef.current.clear();
        }
        if (
          affectsChar &&
          (msg.type === 'schedule.updated' ||
            msg.type === 'character.moved' ||
            msg.type === 'outfit.updated')
        ) {
          void fetchScheduleData(characterId, selectedDate, true);
        }
        if (
          affectsChar &&
          (msg.type === 'outfit.updated' ||
            msg.type === 'wardrobe.updated' ||
            msg.type === 'schedule.updated')
        ) {
          void fetchOutfitContext(
            characterId,
            selectedDate,
            true,
            msg.type === 'wardrobe.updated',
          );
        }
      },
    );
  }, [characterId, selectedDate, fetchScheduleData, fetchOutfitContext]);

  // Derived view models (strictly scoped to current `characterId` + `selectedDate`)
  const currentSchedule =
    schedule &&
    schedule.character_id === characterId &&
    (!schedule.local_date || schedule.local_date === selectedDate)
      ? schedule
      : null;
  const currentSlots = useMemo(() => currentSchedule?.slots ?? [], [currentSchedule]);
  const currentRevisions = useMemo(
    () =>
      revisions.filter(
        (r) => r.character_id === characterId && (!r.local_date || r.local_date === selectedDate),
      ),
    [revisions, characterId, selectedDate],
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
    (hour: number) =>
      currentSlots
        .filter((s) => s.hour === hour)
        .toSorted((a, b) => a.start_minute - b.start_minute || a.id - b.id),
    [currentSlots],
  );

  const isToday = selectedDate === todayStr;
  const nowMinutes = useMemo(() => {
    if (!isToday) return -1;
    if (typeof currentSchedule?.current_hour === 'number' && scheduleFetchedAt > 0) {
      const baseH = Math.max(0, Math.min(23, Math.floor(currentSchedule.current_hour)));
      const baseM =
        typeof currentSchedule.current_minute === 'number'
          ? Math.max(0, Math.min(59, Math.floor(currentSchedule.current_minute)))
          : getTzClockSnapshot(tz, new Date(scheduleFetchedAt)).minute;
      const total =
        baseH * 60 +
        baseM +
        Math.max(0, Math.floor((clockNow.getTime() - scheduleFetchedAt) / 60_000));
      if (total < 1440) return total;
    }
    return tzClock.hour * 60 + tzClock.minute;
  }, [
    isToday,
    currentSchedule?.current_hour,
    currentSchedule?.current_minute,
    scheduleFetchedAt,
    clockNow,
    tz,
    tzClock.hour,
    tzClock.minute,
  ]);

  const currentHour = isToday && nowMinutes >= 0 ? Math.floor(nowMinutes / 60) : -1;
  const currentMinute = isToday && nowMinutes >= 0 ? nowMinutes % 60 : null;
  const activeNowSlot = useMemo(
    () => currentSlots.find((s) => isSlotNow(s, nowMinutes, isToday)) ?? null,
    [currentSlots, nowMinutes, isToday],
  );
  const hasExistingSlots = currentSlots.length > 0;
  const isBusyGenerating = generating || generatingAll;

  // Outfit, weather & badge summaries
  const matchedOutfitCtx =
    outfitContext && outfitContext.charId === characterId && outfitContext.date === selectedDate
      ? outfitContext
      : null;
  const activeOutfit = useMemo<CurrentOutfit | null>(() => {
    if (matchedOutfitCtx) return matchedOutfitCtx.outfit;
    const storeOutfit = character.current_outfit ?? null;
    return storeOutfit &&
      (storeOutfit.local_date === selectedDate || (!storeOutfit.local_date && isToday))
      ? storeOutfit
      : null;
  }, [matchedOutfitCtx, character.current_outfit, selectedDate, isToday]);

  const currentWardrobeItems = wardrobeState.charId === characterId ? wardrobeState.items : [];
  const rawWeatherValue =
    matchedOutfitCtx?.weather?.trim() || currentSchedule?.town_weather?.trim() || '';
  const displayWeather = rawWeatherValue || '晴朗微风';
  const isOutfitLocked = Boolean(activeOutfit?.locked_by_user);
  const outfitBadgeLabel =
    activeOutfit?.name?.trim() ||
    activeOutfit?.description?.trim() ||
    currentSchedule?.daily_outfit?.trim() ||
    '日常舒适穿搭';

  const activeInviteReadyBySlotId = useMemo<Record<number, ScheduleInviteResponse>>(() => {
    if (!characterId) return {};
    const prefix = `${characterId}:${selectedDate}:`;
    const scoped: Record<number, ScheduleInviteResponse> = {};
    for (const [key, val] of Object.entries(inviteReadyByKey)) {
      if (!key.startsWith(prefix)) continue;
      const id = Number.parseInt(key.slice(prefix.length), 10);
      if (Number.isFinite(id)) scoped[id] = val;
    }
    return scoped;
  }, [inviteReadyByKey, characterId, selectedDate]);

  const resolveLocationLabel = useCallback(
    (roomId?: string | null, placeName?: string | null, roomName?: string | null): string => {
      if (placeName && roomName) return `${placeName} · ${roomName}`;
      if (roomId) {
        const meta = findRoomMeta(places, roomId);
        if (meta) return `${meta.place.name} · ${meta.room.name}`;
      }
      return roomName || placeName || roomId || '未指定地点';
    },
    [places],
  );

  // Scroll & jump coordination (automatically expands folded past hours)
  const registerHourRef = useCallback((hour: number, el: HTMLDivElement | null) => {
    if (el) slotCardRefs.current.set(hour, el);
    else slotCardRefs.current.delete(hour);
  }, []);

  const registerSubSlotRef = useCallback((slotId: number, el: HTMLElement | null) => {
    if (el) subSlotCardRefs.current.set(slotId, el);
    else subSlotCardRefs.current.delete(slotId);
  }, []);

  useEffect(() => {
    const pending = pendingScrollRef.current;
    if (!pending) return;
    const rafId = window.requestAnimationFrame(() => {
      const targetEl =
        pending.kind === 'now'
          ? ((activeNowSlot ? subSlotCardRefs.current.get(activeNowSlot.id) : undefined) ??
            (currentHour >= 0 ? slotCardRefs.current.get(currentHour) : undefined) ??
            null)
          : (slotCardRefs.current.get(pending.hour) ?? null);
      if (targetEl) {
        pendingScrollRef.current = null;
        scrollElementSmoothly(targetEl);
      } else if (currentSlots.length > 0 && (pending.kind !== 'hour' || showPast || !isToday)) {
        pendingScrollRef.current = null;
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [showPast, currentSlots, activeNowSlot, currentHour, isToday]);

  const handleJumpToHour = useCallback(
    (hour: number) => {
      const slots = getHourSlots(hour);
      const isFoldedPast =
        isToday &&
        !showPast &&
        slots.length > 0 &&
        slots.every((s) => isSlotPast(s, nowMinutes, isToday));
      if (isFoldedPast) {
        pendingScrollRef.current = { kind: 'hour', hour };
        setShowPast(true);
        return;
      }
      scrollElementSmoothly(slotCardRefs.current.get(hour) ?? null);
    },
    [getHourSlots, isToday, showPast, nowMinutes],
  );

  const handleJumpToNow = useCallback(() => {
    if (!isToday || currentHour < 0) return;
    const targetEl =
      (activeNowSlot ? subSlotCardRefs.current.get(activeNowSlot.id) : undefined) ??
      slotCardRefs.current.get(currentHour) ??
      null;
    if (targetEl) {
      scrollElementSmoothly(targetEl);
    } else {
      pendingScrollRef.current = { kind: 'now' };
      setShowPast(true);
    }
  }, [isToday, currentHour, activeNowSlot]);

  // Character/date-guarded optimistic schedule & outfit updaters
  const patchSlotInSchedule = (
    targetCharId: string,
    targetDate: string,
    slotId: number,
    patch: Partial<ScheduleSlot>,
  ) => {
    setSchedule((prev) => {
      if (
        !prev ||
        prev.character_id !== targetCharId ||
        (prev.local_date && prev.local_date !== targetDate)
      ) {
        return prev;
      }
      return {
        ...prev,
        slots: prev.slots.map((s) => (s.id === slotId ? { ...s, ...patch } : s)),
      };
    });
  };

  const replaceHourInSchedule = (
    targetCharId: string,
    targetDate: string,
    hour: number,
    nextSlots: ScheduleSlot[],
  ) => {
    setSchedule((prev) => {
      if (
        !prev ||
        prev.character_id !== targetCharId ||
        (prev.local_date && prev.local_date !== targetDate)
      ) {
        return prev;
      }
      return {
        ...prev,
        slots: [...prev.slots.filter((s) => s.hour !== hour), ...nextSlots].toSorted(
          (a, b) => a.hour - b.hour || a.start_minute - b.start_minute,
        ),
      };
    });
  };

  const syncOutfitState = (
    targetCharId: string,
    targetDate: string,
    outfit: CurrentOutfit | null,
    weather?: string,
  ) => {
    setOutfitContext((prev) => ({
      charId: targetCharId,
      date: targetDate,
      outfit,
      weather:
        weather ?? (prev?.date === targetDate ? prev.weather : (currentSchedule?.town_weather ?? '')),
    }));
  };

  const refreshActiveView = async () => {
    const view = selectedViewRef.current;
    const tasks: Array<Promise<unknown>> = [refreshWorld({ immediate: true })];
    if (mountedRef.current && view.charId) {
      tasks.push(
        fetchScheduleData(view.charId, view.date, true),
        fetchOutfitContext(view.charId, view.date, true),
      );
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
      await refreshActiveView();
    } catch (err) {
      pushApiError(err, '触发后台生活 Tick 失败');
    } finally {
      setTicking(false);
    }
  };

  const handleGenerate = async (forceUnlocked: boolean) => {
    if (!characterId || !character.enabled || isBusyGenerating) return;
    const [targetCharId, targetDate, charName] = [characterId, selectedDate, character.name];
    setGenerating(true);
    try {
      await api.generateSchedule({
        character_id: targetCharId,
        date: targetDate,
        force_unlocked: forceUnlocked,
      });
      pushToast({
        type: 'success',
        message: forceUnlocked
          ? `已为「${charName}」重生成 ${targetDate} 未锁定日程（已锁定及已过去时段保持不变）`
          : `已为「${charName}」生成 ${targetDate} 日程`,
      });
      await refreshActiveView();
    } catch (err) {
      pushApiError(
        err,
        forceUnlocked
          ? '重生成未锁定日程失败'
          : targetDate === todayStr
            ? '生成今日日程失败'
            : '生成当日日程失败',
      );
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
        message: `已为所有启用的角色（${count} 位）生成 ${targetDate} 未锁定日程（已锁定及已过去时段保持不变）`,
      });
      await refreshActiveView();
    } catch (err) {
      pushApiError(err, '为所有角色生成日程失败');
    } finally {
      setGeneratingAll(false);
    }
  };

  const handleRefreshSchedule = () => {
    const view = selectedViewRef.current;
    if (!view.charId) return;
    void fetchScheduleData(view.charId, view.date);
    void fetchOutfitContext(view.charId, view.date, false, true);
  };

  const handleSaveWeather = async (nextDraft: string): Promise<boolean> => {
    if (savingWeather) return false;
    const trimmed = nextDraft.trim();
    if (!trimmed) {
      pushToast({ type: 'error', message: '请输入天气描述' });
      return false;
    }
    if (trimmed.length > 24) {
      pushToast({ type: 'error', message: '天气描述最多 24 个字' });
      return false;
    }
    const [targetDate, targetCharId] = [selectedDate, characterId];
    setSavingWeather(true);
    try {
      const res = await wardrobeApi.updateTownWeather(trimmed, targetDate);
      const nextWeather = res.weather || trimmed;
      if (isSameActiveView(targetCharId, targetDate)) {
        setOutfitContext((prev) =>
          prev && prev.charId === targetCharId && prev.date === targetDate
            ? { ...prev, weather: nextWeather }
            : {
                charId: targetCharId,
                date: targetDate,
                outfit: activeOutfit,
                weather: nextWeather,
              },
        );
      }
      setSchedule((prev) =>
        prev && (!prev.local_date || prev.local_date === targetDate)
          ? { ...prev, town_weather: nextWeather }
          : prev,
      );
      pushToast({
        type: 'success',
        message:
          targetDate === todayStr
            ? `今日天气已更新为「${nextWeather}」`
            : `${targetDate} 天气已更新为「${nextWeather}」`,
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
      if (next && characterId) void fetchOutfitContext(characterId, selectedDate, true);
      return next;
    });
  };

  const handleToggleOutfitLock = async () => {
    if (!characterId || lockingOutfit) return;
    const [targetCharId, targetDate, nextLocked] = [characterId, selectedDate, !isOutfitLocked];
    setLockingOutfit(true);
    try {
      const updated = await wardrobeApi.setOutfitLock(targetCharId, nextLocked, targetDate);
      if (isSameActiveView(targetCharId, targetDate)) {
        if (updated) syncOutfitState(targetCharId, targetDate, updated);
        else await fetchOutfitContext(targetCharId, targetDate, true);
      }
      pushToast({
        type: 'success',
        message: nextLocked ? '已锁定今日穿搭，日程重生成不会覆盖' : '已解除今日穿搭锁定',
      });
      void refreshWorld();
    } catch (err) {
      pushApiError(err, '更新穿搭锁定状态失败');
    } finally {
      setLockingOutfit(false);
    }
  };

  const handleQuickWearItem = async (item: WardrobeItem) => {
    if (!characterId || wearingItemId) return;
    const [targetCharId, targetDate, targetCharName] = [characterId, selectedDate, character.name];
    setWearingItemId(item.id);
    try {
      const res = await wardrobeApi.wearOutfit({
        character_id: targetCharId,
        date: targetDate,
        wardrobe_item_id: item.id,
        source: 'manual',
      });
      if (isSameActiveView(targetCharId, targetDate) && res.current_outfit) {
        const nextOutfit = res.current_outfit;
        syncOutfitState(targetCharId, targetDate, nextOutfit, res.weather);
        const summary = nextOutfit.description || nextOutfit.name || item.name;
        setSchedule((prev) =>
          prev &&
          prev.character_id === targetCharId &&
          (!prev.local_date || prev.local_date === targetDate)
            ? { ...prev, daily_outfit: summary }
            : prev,
        );
      }
      pushToast({ type: 'success', message: `${targetCharName}已换上「${item.name}」` });
      await Promise.all([
        isSameActiveView(targetCharId, targetDate)
          ? fetchOutfitContext(targetCharId, targetDate, true)
          : Promise.resolve(),
        refreshWorld(),
      ]);
    } catch (err) {
      pushApiError(err, '换装失败');
    } finally {
      setWearingItemId(null);
    }
  };

  const handleToggleLock = async (slot: ScheduleSlot) => {
    if (lockingSlotId !== null) return;
    const [targetCharId, targetDate] = [characterId, selectedDate];
    setLockingSlotId(slot.id);
    setModalFeedback(null);
    const nextLock = !slot.locked_by_user;
    try {
      const updated = await api.patchScheduleSlot(slot.id, { locked_by_user: nextLock });
      patchSlotInSchedule(targetCharId, targetDate, slot.id, updated);
      const msg = nextLock
        ? `已锁定 ${slot.time_label} 时段（重生成不会覆盖）`
        : `已解锁 ${slot.time_label} 时段`;
      if (isSameActiveView(targetCharId, targetDate) && activeModalRef.current.kind === 'drawer') {
        setModalFeedback({ kind: 'success', text: msg });
      }
      pushToast({ type: 'success', message: msg });
    } catch (err) {
      if (isSameActiveView(targetCharId, targetDate) && activeModalRef.current.kind === 'drawer') {
        setModalFeedback({ kind: 'error', text: formatInlineError(err, '更新锁定状态失败') });
      }
      pushApiError(err, '更新锁定状态失败');
    } finally {
      setLockingSlotId(null);
    }
  };

  const handleInviteSlot = async (slot: ScheduleSlot, fromDrawer = false) => {
    if (!characterId || invitingSlotId !== null) return;
    if (!character.enabled) {
      pushToast({
        type: 'info',
        message: '该角色当前已停用封存，重新启用后即可发起日程约定',
      });
      return;
    }
    const [targetCharId, targetDate, targetCharName] = [characterId, selectedDate, character.name];
    setInvitingSlotId(slot.id);
    if (fromDrawer) setModalFeedback(null);
    try {
      const res = await api.inviteScheduleSlot({
        character_id: targetCharId,
        date: targetDate,
        hour: slot.hour,
        slot_id: slot.id,
        start_minute: slot.start_minute,
        duration_minutes: slot.duration_minutes,
        room_id: slot.room_id,
        activity: slot.activity,
      });
      patchSlotInSchedule(targetCharId, targetDate, slot.id, res.slot);
      setInviteReadyByKey((prev) => ({
        ...prev,
        [`${targetCharId}:${targetDate}:${slot.id}`]: res,
      }));
      if (fromDrawer && isSameActiveView(targetCharId, targetDate)) {
        setModal({ kind: 'none' });
        window.requestAnimationFrame(() => {
          const el =
            subSlotCardRefs.current.get(slot.id) ?? slotCardRefs.current.get(slot.hour) ?? null;
          scrollElementSmoothly(el);
        });
      }
      pushToast({
        type: 'success',
        message: `已锁定 ${slot.time_label} 与${targetCharName}的约定，可一键发消息邀约！`,
      });
    } catch (err) {
      if (fromDrawer && isSameActiveView(targetCharId, targetDate)) {
        setModalFeedback({ kind: 'error', text: formatInlineError(err, '锁定约定失败') });
      }
      pushApiError(err, '锁定约定失败');
    } finally {
      setInvitingSlotId(null);
    }
  };

  const handleDismissInviteBanner = useCallback(
    (slotId: number) => {
      const key = `${characterId}:${selectedDate}:${slotId}`;
      setInviteReadyByKey((prev) => {
        if (!(key in prev)) return prev;
        const next = { ...prev };
        delete next[key];
        return next;
      });
    },
    [characterId, selectedDate],
  );

  const handleSaveSlotEdit = async (slot: ScheduleSlot, payload: SlotEditSubmitPayload) => {
    if (savingEdit) return;
    const trimmedActivity = payload.activity.trim();
    if (!trimmedActivity) {
      setModalFeedback({ kind: 'error', text: '请填写该时段的活动内容' });
      pushToast({ type: 'error', message: '请填写该时段的活动内容' });
      return;
    }
    const [targetCharId, targetDate] = [characterId, selectedDate];
    setSavingEdit(true);
    setModalFeedback(null);
    try {
      const updated = await api.patchScheduleSlot(slot.id, {
        room_id: payload.room_id,
        activity: trimmedActivity,
        detail_note: payload.detail_note,
        companion_with: payload.companion_with,
        locked_by_user: payload.locked_by_user,
      });
      patchSlotInSchedule(targetCharId, targetDate, slot.id, updated);
      if (isSameActiveView(targetCharId, targetDate)) {
        setModal({ kind: 'none' });
      }
      pushToast({ type: 'success', message: `已保存 ${slot.time_label} 日程改动` });
      await Promise.all([
        isSameActiveView(targetCharId, targetDate)
          ? fetchScheduleData(targetCharId, targetDate, true)
          : Promise.resolve(),
        refreshWorld(),
      ]);
    } catch (err) {
      if (isSameActiveView(targetCharId, targetDate)) {
        setModalFeedback({ kind: 'error', text: formatInlineError(err, '保存时段改动失败') });
      }
      pushApiError(err, '保存时段改动失败');
    } finally {
      setSavingEdit(false);
    }
  };

  const handleSplitHour = async (hour: number, options: SplitHourSubmitOptions) => {
    if (!characterId || splittingActionKey !== null) return;
    const [targetCharId, targetDate] = [characterId, selectedDate];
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
      if (isSameActiveView(targetCharId, targetDate)) {
        setModal({ kind: 'none' });
      }
      pushToast({
        type: 'success',
        message:
          options.mode === 'quarters'
            ? `已将 ${formatHourMinute(hour, 0)} 细化为 4×15 分钟子时段`
            : `已按 ${formatHourMinute(hour, options.splitAtMinute ?? 0)} 切开 ${formatHourMinute(hour, 0)} 时段`,
      });
      await Promise.all([
        isSameActiveView(targetCharId, targetDate)
          ? fetchScheduleData(targetCharId, targetDate, true)
          : Promise.resolve(),
        refreshWorld(),
      ]);
    } catch (err) {
      if (isSameActiveView(targetCharId, targetDate)) {
        setModalFeedback({ kind: 'error', text: formatInlineError(err, '细化时段失败') });
      }
      pushApiError(err, '细化时段失败');
    } finally {
      setSplittingActionKey(null);
    }
  };

  const handleConfirmMergeHour = async () => {
    if (!characterId || activeModal.kind !== 'merge' || mergingHour !== null) return;
    const [targetHour, targetCharId, targetDate] = [activeModal.hour, characterId, selectedDate];
    const hourSlots = getHourSlots(targetHour);
    const keepSlot = hourSlots.find((s) => isSlotNow(s, nowMinutes, isToday)) ?? hourSlots[0] ?? null;
    setModal({ kind: 'none' });
    setMergingHour(targetHour);
    try {
      const res = await api.mergeScheduleHour(targetCharId, {
        date: targetDate,
        hour: targetHour,
        keep_slot_id: keepSlot?.id,
      });
      if (res.slot?.id) replaceHourInSchedule(targetCharId, targetDate, targetHour, [res.slot]);
      pushToast({ type: 'success', message: `已将 ${formatHourMinute(targetHour, 0)} 合并为整点时段` });
      await Promise.all([
        isSameActiveView(targetCharId, targetDate)
          ? fetchScheduleData(targetCharId, targetDate, true)
          : Promise.resolve(),
        refreshWorld(),
      ]);
    } catch (err) {
      pushApiError(err, '合并整点失败');
    } finally {
      setMergingHour(null);
    }
  };

  // Derived modal targets
  const drawerSlot =
    activeModal.kind === 'drawer'
      ? (currentSlots.find((s) => s.id === activeModal.slotId) ?? null)
      : null;
  const drawerHourSlots = drawerSlot ? getHourSlots(drawerSlot.hour) : [];
  const splitTargetHour = activeModal.kind === 'split' ? activeModal.hour : null;
  const mergeConfirmHour = activeModal.kind === 'merge' ? activeModal.hour : null;
  const mergeHourSlots = mergeConfirmHour !== null ? getHourSlots(mergeConfirmHour) : [];
  const mergeKeepSlot =
    mergeHourSlots.find((s) => isSlotNow(s, nowMinutes, isToday)) ?? mergeHourSlots[0] ?? null;
  const diffOpen = activeModal.kind === 'diff';
  const diffHour = activeModal.kind === 'diff' ? activeModal.hour : null;

  const mergeDialogDescription = useMemo(() => {
    if (mergeConfirmHour === null || mergeHourSlots.length === 0) return '';
    const keep = mergeKeepSlot
      ? `将保留「${mergeKeepSlot.time_label} · ${mergeKeepSlot.activity}」的内容`
      : '';
    const lockNote = mergeHourSlots.some((s) => s.locked_by_user)
      ? '（包含已锁定子段，合并后会重新整理为单条整点并记录修订历史）。'
      : '，并记录本次合并修订历史。';
    return `确定将 ${formatHourMinute(mergeConfirmHour, 0)} 的 ${mergeHourSlots.length} 个子时段合并回 1 条整点日程吗？${keep}${lockNote}`;
  }, [mergeConfirmHour, mergeHourSlots, mergeKeepSlot]);

  const planningMenuItems = [
    {
      testId: 'schedule-generate-btn',
      label: generating
        ? hasExistingSlots
          ? '重生成未锁定日程中…'
          : '生成日程中…'
        : hasExistingSlots
          ? '重生成未锁定日程'
          : isToday
            ? '生成今日日程'
            : '生成当日日程',
      icon: generating ? Loader2 : Sparkles,
      iconCls: `text-[#C86D4E] ${generating ? 'motion-safe:animate-spin' : ''}`,
      itemCls: 'text-[#2C2520] hover:bg-[#FCEEE8] hover:text-[#B35B3D]',
      disabled: !characterId || !character.enabled || isBusyGenerating,
      onClick: () => void handleGenerate(hasExistingSlots),
    },
    {
      testId: 'schedule-regen-all-btn',
      label: generatingAll
        ? '为所有角色生成中…'
        : isToday
          ? '为所有角色生成今日日程'
          : '为所有角色生成当日日程',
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
      testId: 'schedule-menu-revisions-btn',
      label:
        currentRevisions.length > 0
          ? `查看当日改动记录 (${currentRevisions.length})`
          : '查看当日改动记录',
      icon: GitCompareArrows,
      iconCls: 'text-[#9A5E14]',
      itemCls: 'text-[#534A43] hover:bg-[#FDF6E4] hover:text-[#946118]',
      disabled: false,
      onClick: () => setModal({ kind: 'diff', hour: null }),
    },
    {
      testId: 'schedule-refresh-btn',
      label: '刷新日程',
      icon: RefreshCw,
      iconCls: loading ? 'motion-safe:animate-spin' : '',
      itemCls: 'text-[#534A43] hover:bg-[#FAF7F2] hover:text-[#2C2520]',
      disabled: loading,
      onClick: handleRefreshSchedule,
    },
  ];

  const isAnyPlanningJobRunning = isBusyGenerating || ticking;
  const canLocateNow = isToday && currentHour >= 0 && hasExistingSlots;

  return (
    <div data-testid="character-schedule-panel" className="min-w-0 space-y-3 sm:space-y-4">
      {/* Compact Schedule Control Bar (Date Stepper + Back Today + Locate Now + Overflow Menu) */}
      <div className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-2xl px-3 py-2 shadow-[0_2px_10px_rgba(44,37,32,0.035)] flex flex-wrap items-center justify-between gap-2 min-w-0">
        {/* Left: Compact Date Stepper + Back Today */}
        <div className="flex items-center gap-1.5 min-w-0">
          <div className="inline-flex items-center rounded-full bg-[#FAF7F2] border border-[#E6DDD0] shadow-2xs">
            <button
              type="button"
              data-testid="schedule-prev-day-btn"
              aria-label="前一天"
              onClick={() => handleSelectDate(shiftDateStr(selectedDate, -1))}
              className={`min-w-8 min-h-8 inline-flex items-center justify-center rounded-l-full text-[#6E6259] hover:bg-[#EFE8DC] hover:text-[#2C2520] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
            >
              <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
            </button>

            <div className="relative inline-flex items-center min-h-8 px-1.5 sm:px-2.5 text-[11px] sm:text-xs font-semibold text-[#2C2520] rounded-md focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[#C86D4E]">
              <Calendar
                className="hidden sm:inline-block w-3.5 h-3.5 text-[#C86D4E] mr-1 shrink-0"
                aria-hidden="true"
              />
              <span className="tabular-nums whitespace-nowrap select-none">
                {formatShortDate(selectedDate)}
              </span>
              <input
                type="date"
                aria-label="选择日程日期"
                value={selectedDate}
                onClick={(e) => {
                  try {
                    e.currentTarget.showPicker?.();
                  } catch {
                    /* native fallback */
                  }
                }}
                onChange={(e) => {
                  if (e.target.value) handleSelectDate(e.target.value);
                }}
                className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
              />
            </div>

            <button
              type="button"
              data-testid="schedule-next-day-btn"
              aria-label="后一天"
              onClick={() => handleSelectDate(shiftDateStr(selectedDate, 1))}
              className={`min-w-8 min-h-8 inline-flex items-center justify-center rounded-r-full text-[#6E6259] hover:bg-[#EFE8DC] hover:text-[#2C2520] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
            >
              <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>

          {!isToday && (
            <button
              type="button"
              data-testid="schedule-back-today-btn"
              onClick={() => handleSelectDate(todayStr)}
              className={`min-h-8 px-2.5 py-1 rounded-full bg-[#FCEEE8] hover:bg-[#F7DFD3] border border-[#EFC8B7] text-[#B35B3D] text-[11px] font-semibold whitespace-nowrap motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
            >
              回今天
            </button>
          )}
        </div>

        {/* Right: Locate Now (when today has schedule) + Overflow Planning Menu ("···") */}
        <div className="flex items-center gap-1.5 shrink-0 ml-auto">
          {canLocateNow && (
            <button
              type="button"
              data-testid="schedule-toolbar-jump-now-btn"
              onClick={handleJumpToNow}
              title={`定位此刻 (${formatHourMinute(currentHour, currentMinute ?? 0)})`}
              className={`min-h-8 inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FCEEE8] hover:bg-[#F7DFD3] border border-[#EFC8B7] text-[#B35B3D] text-[11px] sm:text-xs font-semibold whitespace-nowrap motion-safe:transition-colors cursor-pointer tabular-nums ${FOCUS_RING}`}
            >
              <Crosshair className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>定位此刻</span>
            </button>
          )}

          <div ref={moreMenuContainerRef} className="relative">
            <button
              ref={moreMenuTriggerRef}
              id={moreMenuTriggerId}
              type="button"
              data-testid="schedule-more-actions-btn"
              aria-label="日程规划与更多操作"
              aria-haspopup="menu"
              aria-expanded={moreMenuOpen}
              aria-controls={moreMenuOpen ? moreMenuId : undefined}
              aria-busy={isAnyPlanningJobRunning || undefined}
              title={isAnyPlanningJobRunning ? '正在执行规划任务…' : '更多日程规划操作'}
              onClick={(event) => {
                const willOpen = !moreMenuOpen;
                if (willOpen && event.detail === 0) {
                  moreMenuEnterFocusRef.current = 'first';
                }
                setMoreMenuOpen(willOpen);
              }}
              onKeyDown={(e) => {
                if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && !moreMenuOpen) {
                  e.preventDefault();
                  moreMenuEnterFocusRef.current = e.key === 'ArrowUp' ? 'last' : 'first';
                  setMoreMenuOpen(true);
                }
              }}
              className={`min-w-8 min-h-8 inline-flex items-center justify-center rounded-full border motion-safe:transition-colors cursor-pointer ${FOCUS_RING} ${
                moreMenuOpen
                  ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D]'
                  : 'bg-[#FAF7F2] hover:bg-[#F1EAE0] border-[#E6DDD0] text-[#5E5248] hover:text-[#2C2520]'
              }`}
            >
              {isAnyPlanningJobRunning ? (
                <Loader2
                  className="w-4 h-4 text-[#C86D4E] motion-safe:animate-spin"
                  aria-hidden="true"
                />
              ) : (
                <MoreHorizontal className="w-4 h-4" aria-hidden="true" />
              )}
            </button>

            {moreMenuOpen && (
              <div
                ref={moreMenuPanelRef}
                id={moreMenuId}
                role="menu"
                aria-labelledby={moreMenuTriggerId}
                onKeyDown={handleMoreMenuKeyDown}
                className="absolute right-0 top-full mt-1.5 z-30 w-60 max-w-[calc(100vw-1.5rem)] rounded-2xl bg-[#FFFDFA] border border-[#E6DDD0] shadow-[0_12px_36px_rgba(44,37,32,0.14)] p-1.5 space-y-0.5"
              >
                {planningMenuItems.map((item) => {
                  const Icon = item.icon;
                  return (
                    <Fragment key={item.testId}>
                      {item.dividerBefore && (
                        <div role="separator" className="my-1 border-t border-[#EFE8DC]" />
                      )}
                      <button
                        type="button"
                        role="menuitem"
                        data-testid={item.testId}
                        disabled={item.disabled}
                        onClick={() => {
                          setMoreMenuOpen(false);
                          item.onClick();
                        }}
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

      {!character.enabled && (
        <div
          data-testid="schedule-archived-notice"
          role="status"
          className="flex items-start gap-2 px-3.5 py-2.5 rounded-2xl bg-[#F3EFE8] border border-[#E1D8CA] text-xs text-[#594F46] leading-relaxed"
        >
          <PauseCircle className="w-4 h-4 text-[#7A6E63] shrink-0 mt-0.5" aria-hidden="true" />
          <span className="min-w-0 flex-1">{CHARACTER_ARCHIVE_COPY.scheduleArchivedNotice}</span>
        </div>
      )}

      {/* Main Two-Column Desktop / Single-Column Mobile Schedule Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-[288px_minmax(0,1fr)] 2xl:grid-cols-[312px_minmax(0,1fr)] gap-4 items-start min-w-0">
        <div className="xl:sticky xl:top-6 xl:self-start xl:max-h-[calc(100dvh-3rem)] xl:overflow-y-auto tide-thin-scrollbar min-w-0">
          <NowSpotlightCard
            character={character}
            selectedDate={selectedDate}
            todayStr={todayStr}
            isToday={isToday}
            nowMinutes={nowMinutes}
            currentHour={currentHour}
            currentMinute={currentMinute}
            slots={currentSlots}
            revisionCount={currentRevisions.length}
            onOpenRevisions={() => setModal({ kind: 'diff', hour: null })}
            weatherText={displayWeather}
            rawWeatherValue={rawWeatherValue}
            savingWeather={savingWeather}
            onSaveWeather={handleSaveWeather}
            outfitLabel={outfitBadgeLabel}
            isOutfitLocked={isOutfitLocked}
            outfitPopoverOpen={outfitPopoverOpen}
            onOpenOutfitPopover={handleToggleOutfitPopover}
            userBadgeName={userBadgeName}
            resolveLocationLabel={resolveLocationLabel}
            invitingSlotId={invitingSlotId}
            onInviteSlot={handleInviteSlot}
            onJumpToHour={handleJumpToHour}
            onJumpToNow={handleJumpToNow}
          />
        </div>

        <div className="min-w-0">
          {!character.enabled && currentSlots.length === 0 && !(loading && !currentSchedule) ? (
            <div
              data-testid="schedule-empty-state"
              className="bg-[#FAF8F4] border border-[#E2D9CB] rounded-3xl p-8 sm:p-10 text-center space-y-3.5 shadow-[0_4px_18px_rgba(44,37,32,0.03)]"
            >
              <div className="w-12 h-12 rounded-2xl bg-[#EFEAE2] border border-[#DDD4C7] text-[#7A6E63] mx-auto flex items-center justify-center">
                <CalendarClock className="w-6 h-6" aria-hidden="true" />
              </div>
              <div className="space-y-1.5">
                <h3 className="text-base font-bold text-[#2C2520]">
                  {character.name}在 {selectedDate} 暂无日程记录
                </h3>
                <p className="text-xs text-[#594F46] max-w-md mx-auto leading-relaxed">
                  {CHARACTER_ARCHIVE_COPY.scheduleArchivedNotice}
                </p>
              </div>
              <button
                type="button"
                data-testid="schedule-empty-generate-btn"
                disabled
                className={`min-h-10 inline-flex items-center justify-center gap-1.5 px-5 py-2 rounded-full bg-[#E8E1D6] border border-[#D8CFC1] text-[#6E6259] text-xs font-semibold opacity-75 cursor-not-allowed ${FOCUS_RING}`}
              >
                <PauseCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{CHARACTER_ARCHIVE_COPY.scheduleEmptyGenerateDisabledLabel}</span>
              </button>
            </div>
          ) : (
            <ScheduleTimelineView
              characterId={character.id}
              characterName={character.name}
              characterRoomId={character.room_id}
              selectedDate={selectedDate}
              todayStr={todayStr}
              isToday={isToday}
              nowMinutes={nowMinutes}
              slots={currentSlots}
              revisionsByHour={revisionsByHour}
              loading={loading && !currentSchedule}
              generating={generating}
              userRoomId={userRoomId}
              userBadgeName={userBadgeName}
              charNameMap={charNameMap}
              resolveLocationLabel={resolveLocationLabel}
              invitingSlotId={invitingSlotId}
              inviteReadyBySlotId={activeInviteReadyBySlotId}
              showPast={showPast}
              onToggleShowPast={setShowPast}
              onGenerateSchedule={() => handleGenerate(false)}
              onInviteSlot={handleInviteSlot}
              onManageSlot={(slot) => setModal({ kind: 'drawer', slotId: slot.id })}
              onOpenRevisionDiff={(hour) => setModal({ kind: 'diff', hour })}
              onDismissInviteBanner={handleDismissInviteBanner}
              registerHourRef={registerHourRef}
              registerSubSlotRef={registerSubSlotRef}
            />
          )}
        </div>
      </div>

      {/* Drawers, Modals & Popovers */}
      <SlotActionDrawer
        slot={drawerSlot}
        characterName={character.name}
        places={places}
        otherCharacters={otherChars}
        userBadgeName={userBadgeName}
        locationLabel={
          drawerSlot
            ? resolveLocationLabel(drawerSlot.room_id, drawerSlot.place_name, drawerSlot.room_name)
            : undefined
        }
        canInvite={
          character.enabled && drawerSlot
            ? isSlotFutureOrCurrent(drawerSlot, nowMinutes, isToday, selectedDate, todayStr)
            : false
        }
        isSplitHour={isHourSlotsSplit(drawerHourSlots)}
        canSplit={drawerHourSlots.length < 4}
        revisionCount={drawerSlot ? (revisionsByHour.get(drawerSlot.hour)?.length ?? 0) : 0}
        saving={savingEdit}
        locking={drawerSlot !== null && lockingSlotId === drawerSlot.id}
        inviting={drawerSlot !== null && invitingSlotId === drawerSlot.id}
        merging={drawerSlot !== null && mergingHour === drawerSlot.hour}
        actionFeedback={activeModal.kind === 'drawer' ? modalFeedback : null}
        onClose={() => setModal({ kind: 'none' })}
        onSave={handleSaveSlotEdit}
        onToggleLock={handleToggleLock}
        onInvite={(slot) => handleInviteSlot(slot, true)}
        onOpenSplit={(hour) => {
          setSplittingActionKey(null);
          setModal({ kind: 'split', hour });
        }}
        onRequestMerge={(hour) => setModal({ kind: 'merge', hour })}
        onOpenRevisions={(hour) => setModal({ kind: 'diff', hour })}
      />

      <SplitHourDialog
        hour={splitTargetHour}
        hourSlots={splitTargetHour !== null ? getHourSlots(splitTargetHour) : []}
        places={places}
        splittingActionKey={splittingActionKey}
        actionFeedback={activeModal.kind === 'split' ? modalFeedback : null}
        onSplit={handleSplitHour}
        onClose={() => setModal({ kind: 'none' })}
      />

      <ConfirmDialog
        open={mergeConfirmHour !== null}
        title={
          mergeConfirmHour !== null
            ? `合并 ${formatHourMinute(mergeConfirmHour, 0)} 为整点时段？`
            : '合并整点时段'
        }
        description={mergeDialogDescription}
        confirmLabel="确认合并"
        cancelLabel="取消"
        danger={false}
        busy={mergingHour !== null}
        testId="schedule-merge-confirm-dialog"
        cancelTestId="schedule-merge-cancel-btn"
        confirmTestId="schedule-merge-confirm-btn"
        onConfirm={() => void handleConfirmMergeHour()}
        onCancel={() => setModal({ kind: 'none' })}
      />

      <RevisionDiffDialog
        open={diffOpen}
        hour={diffHour}
        date={selectedDate}
        characterName={character.name}
        revisions={diffHour !== null ? (revisionsByHour.get(diffHour) ?? []) : currentRevisions}
        currentSlots={diffHour !== null ? getHourSlots(diffHour) : currentSlots}
        places={places}
        onClose={() => setModal({ kind: 'none' })}
      />

      <OutfitQuickPopover
        open={outfitPopoverOpen}
        onClose={() => setOutfitPopoverOpen(false)}
        character={character}
        outfit={activeOutfit}
        items={currentWardrobeItems}
        title={`${character.name} · ${isToday ? '今日穿搭' : `${selectedDate} 穿搭`}`}
        fallbackDescription={currentSchedule?.daily_outfit?.trim() || undefined}
        loadingItems={loadingOutfit}
        loadError={outfitLoadError}
        onRetryLoad={() => {
          if (characterId) void fetchOutfitContext(characterId, selectedDate, false, true);
        }}
        locking={lockingOutfit}
        onToggleLock={handleToggleOutfitLock}
        wearingItemId={wearingItemId}
        onQuickWear={handleQuickWearItem}
        onOpenLightbox={(payload) => setLightbox(payload)}
        wardrobeLinkLabel="打开完整衣橱"
        wornBadgeLabel="当前穿着"
        showAvatar={false}
        testIds={{
          dialog: 'schedule-outfit-popover',
          source: 'schedule-outfit-source',
          thumb: 'schedule-outfit-thumb',
          lockBtn: 'schedule-outfit-lock-btn',
          wearItemPrefix: 'schedule-quick-wear-',
          openWardrobeLink: 'schedule-open-wardrobe-link',
        }}
      />

      <ImageLightbox
        src={lightbox?.src ?? null}
        alt={lightbox?.alt}
        caption={lightbox?.caption}
        onClose={() => setLightbox(null)}
      />
    </div>
  );
}

export default CharacterSchedulePanel;
