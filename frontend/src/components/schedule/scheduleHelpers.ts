import type { ScheduleRevisionSnapshot, ScheduleSlot, SleepState } from '../../lib/types';

export type TimePeriodKey = 'dawn' | 'morning' | 'afternoon' | 'evening' | 'night';

export type SlotMoodKind = 'sleep' | 'outing' | 'home';

export type SlotSleepBadgeKind = 'asleep' | 'drowsy' | null;

export interface PeriodMeta {
  key: TimePeriodKey;
  label: string;
  rangeLabel: string;
}

export interface PeriodGroup<T> {
  meta: PeriodMeta;
  items: T[];
}

interface SlotStartLike {
  hour: number;
  start_minute?: number;
}

interface SlotRangeLike extends SlotStartLike {
  end_minute?: number;
}

const ISO_DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;
const WEEKDAY_CN = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'] as const;

const PERIOD_META_BY_KEY: Record<TimePeriodKey, PeriodMeta> = {
  dawn: { key: 'dawn', label: '凌晨', rangeLabel: '00:00–06:00' },
  morning: { key: 'morning', label: '晨间', rangeLabel: '06:00–12:00' },
  afternoon: { key: 'afternoon', label: '午后', rangeLabel: '12:00–18:00' },
  evening: { key: 'evening', label: '傍晚', rangeLabel: '18:00–22:00' },
  night: { key: 'night', label: '夜间', rangeLabel: '22:00–24:00' },
};

const PERIOD_ORDER: readonly TimePeriodKey[] = [
  'dawn',
  'morning',
  'afternoon',
  'evening',
  'night',
];

const SLEEP_ACTIVITY_RE =
  /(睡觉|睡眠|午睡|补眠|安睡|入睡|熟睡|小睡|补觉|睡午觉|酣睡|沉睡|浅眠|就寝|睡着)|\b(sleep|sleeping|asleep|nap|napping)\b/i;

const NOT_ASLEEP_ACTIVITY_RE =
  /(?:准备|打算|正要|快要|将要|即将)[^，。；、,.;]{0,6}(?:睡觉|睡眠|入睡|就寝|午睡|小睡|补觉|补眠|睡)|睡前|还没睡|没睡着|睡不着|失眠|睡醒|刚醒|醒来|起床|\b(?:before\s+sleep|ready\s+(?:for|to)\s+sleep|about\s+to\s+sleep|preparing\s+(?:for|to)\s+sleep|can'?t\s+sleep|wake\s*up|woke\s*up|waking\s*up)\b/i;

const DROWSY_ACTIVITY_RE =
  /(?:准备|打算|正要|快要|将要|即将)[^，。；、,.;]{0,6}(?:睡觉|睡眠|入睡|就寝|午睡|小睡|补觉|补眠|睡)|睡前|犯困|微困|略困|有点困|好困|很困|困倦|困意|睡意|困了|发困|打哈欠|想睡|\b(?:drowsy|sleepy|yawning|bedtime|wind(?:ing)?\s+down|ready\s+(?:for|to)\s+sleep|before\s+sleep)\b/i;

function normalizeKnownSleepState(val?: string | null): SleepState | null {
  if (typeof val !== 'string') return null;
  const normalized = val.trim().toLowerCase();
  if (normalized === 'asleep' || normalized === 'drowsy' || normalized === 'awake') {
    return normalized;
  }
  return null;
}

function isFallbackSleepActivity(text: string): boolean {
  if (!text) return false;
  if (NOT_ASLEEP_ACTIVITY_RE.test(text)) return false;
  return SLEEP_ACTIVITY_RE.test(text);
}

function isFallbackDrowsyActivity(text: string): boolean {
  if (!text) return false;
  return DROWSY_ACTIVITY_RE.test(text);
}

function parseIsoDateParts(dateStr: string): { year: number; month: number; day: number } | null {
  const match = ISO_DATE_RE.exec(dateStr);
  if (!match) return null;
  const year = Number.parseInt(match[1], 10);
  const month = Number.parseInt(match[2], 10);
  const day = Number.parseInt(match[3], 10);
  if (month < 1 || month > 12 || day < 1 || day > 31) return null;
  const dt = new Date(Date.UTC(year, month - 1, day));
  if (
    dt.getUTCFullYear() !== year ||
    dt.getUTCMonth() !== month - 1 ||
    dt.getUTCDate() !== day
  ) {
    return null;
  }
  return { year, month, day };
}

function clampHour(hour: number): number {
  if (!Number.isFinite(hour)) return 0;
  return Math.max(0, Math.min(23, Math.floor(hour)));
}

function clampStartMinute(startMinute?: number): number {
  if (startMinute === undefined || !Number.isFinite(startMinute)) return 0;
  return Math.max(0, Math.min(59, Math.floor(startMinute)));
}

function clampEndMinute(endMinute: number | undefined, startMinute: number): number {
  if (endMinute === undefined || !Number.isFinite(endMinute)) return 60;
  return Math.max(startMinute, Math.min(60, Math.floor(endMinute)));
}

/** Return local calendar date string `YYYY-MM-DD` (defaults to current time). */
export function getLocalTodayStr(now?: Date): string {
  const dt = now instanceof Date && !Number.isNaN(now.getTime()) ? now : new Date();
  const y = String(dt.getFullYear()).padStart(4, '0');
  const m = String(dt.getMonth() + 1).padStart(2, '0');
  const d = String(dt.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

/** Shift an ISO date string `YYYY-MM-DD` by `deltaDays` without DST drift. */
export function shiftDateStr(dateStr: string, deltaDays: number): string {
  const parts = parseIsoDateParts(dateStr);
  if (!parts || !Number.isFinite(deltaDays)) return dateStr;
  const dt = new Date(Date.UTC(parts.year, parts.month - 1, parts.day + Math.trunc(deltaDays)));
  const y = String(dt.getUTCFullYear()).padStart(4, '0');
  const m = String(dt.getUTCMonth() + 1).padStart(2, '0');
  const d = String(dt.getUTCDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

/** Format `YYYY-MM-DD` as a compact Chinese short date with weekday, e.g. `12/09 周三`. */
export function formatShortDate(dateStr: string): string {
  const parts = parseIsoDateParts(dateStr);
  if (!parts) return dateStr;
  const dt = new Date(Date.UTC(parts.year, parts.month - 1, parts.day));
  const mm = String(parts.month).padStart(2, '0');
  const dd = String(parts.day).padStart(2, '0');
  const weekday = WEEKDAY_CN[dt.getUTCDay()];
  return `${mm}/${dd} ${weekday}`;
}

/** Format hour and optional minute as `HH:MM` (supports `24:00` end-of-day display). */
export function formatHourMinute(hour: number, minute = 0): string {
  const rawH = Number.isFinite(hour) ? Math.floor(hour) : 0;
  const rawM = Number.isFinite(minute) ? Math.floor(minute) : 0;
  const safeH = Math.max(0, Math.min(24, rawH));
  if (safeH === 24) return '24:00';
  const safeM = Math.max(0, rawM);
  if (safeM >= 60) {
    const carriedH = Math.min(24, safeH + Math.floor(safeM / 60));
    const remM = carriedH === 24 ? 0 : safeM % 60;
    return `${String(carriedH).padStart(2, '0')}:${String(remM).padStart(2, '0')}`;
  }
  return `${String(safeH).padStart(2, '0')}:${String(safeM).padStart(2, '0')}`;
}

/** Return slot start offset in minutes from midnight (`0..1439`). */
export function getSlotStartMinutes(slot: SlotStartLike): number {
  const h = clampHour(slot.hour);
  const sm = clampStartMinute(slot.start_minute);
  return h * 60 + sm;
}

/** Return slot end offset in minutes from midnight (`0..1440`). */
export function getSlotEndMinutes(slot: SlotRangeLike): number {
  const h = clampHour(slot.hour);
  const sm = clampStartMinute(slot.start_minute);
  const em = clampEndMinute(slot.end_minute, sm);
  return h * 60 + em;
}

/** Format a slot range: full hour as `11:00`, split sub-slot as `11:15–11:30`. */
export function formatSlotTimeRange(slot: SlotRangeLike): string {
  const h = clampHour(slot.hour);
  const sm = clampStartMinute(slot.start_minute);
  const em = clampEndMinute(slot.end_minute, sm);
  if (sm === 0 && em === 60) {
    return formatHourMinute(h, 0);
  }
  const startLabel = formatHourMinute(h, sm);
  const endLabel = em >= 60 ? formatHourMinute(h + 1, 0) : formatHourMinute(h, em);
  return `${startLabel}–${endLabel}`;
}

/** True when `isToday` and `nowMinutes` falls within `[start, end)`. */
export function isSlotNow(slot: SlotRangeLike, nowMinutes: number, isToday: boolean): boolean {
  if (!isToday || !Number.isFinite(nowMinutes) || nowMinutes < 0) return false;
  const start = getSlotStartMinutes(slot);
  const end = getSlotEndMinutes(slot);
  return nowMinutes >= start && nowMinutes < end;
}

/** True when `isToday` and the slot has completely finished (`end <= nowMinutes`). */
export function isSlotPast(slot: SlotRangeLike, nowMinutes: number, isToday: boolean): boolean {
  if (!isToday || !Number.isFinite(nowMinutes) || nowMinutes < 0) return false;
  return getSlotEndMinutes(slot) <= nowMinutes;
}

/** True when the slot belongs to a future date, or is today and has not yet finished. */
export function isSlotFutureOrCurrent(
  slot: SlotRangeLike,
  nowMinutes: number,
  isToday: boolean,
  dateStr: string,
  todayStr: string,
): boolean {
  if (dateStr > todayStr) return true;
  if (!isToday || !Number.isFinite(nowMinutes) || nowMinutes < 0) return false;
  return getSlotEndMinutes(slot) > nowMinutes;
}

/** Return true when `placeId` matches the active world's home place (defaults to `'home'`). */
export function isHomePlaceId(placeId?: string | null, homePlaceId?: string | null): boolean {
  const normalizedPlace = (placeId ?? '').trim().toLowerCase();
  if (!normalizedPlace) return true;
  const normalizedHome = (homePlaceId ?? '').trim().toLowerCase() || 'home';
  return normalizedPlace === normalizedHome;
}

/** Return true when a room is excluded from autonomous daily scheduling. */
export function isRoomScheduleExcluded(room?: {
  room_role?: string | null;
  auto_schedule_excluded?: boolean;
} | null): boolean {
  if (!room) return false;
  return room.auto_schedule_excluded === true || room.room_role === 'private_excluded';
}

/**
 * Resolve the authoritative sleep badge (`'asleep'` / `'drowsy'` / `null`) for a schedule slot.
 * Prefers backend `sleep_state`, then `is_sleep`, and only falls back to safe activity matching
 * when both backend fields are absent.
 */
export function resolveSlotSleepBadge(
  slot: Pick<ScheduleSlot, 'activity' | 'sleep_state' | 'is_sleep'>,
): SlotSleepBadgeKind {
  const authoritative = normalizeKnownSleepState(slot.sleep_state);
  if (authoritative === 'asleep') return 'asleep';
  if (authoritative === 'drowsy') return 'drowsy';
  if (authoritative === 'awake') return null;

  if (slot.is_sleep === true) return 'asleep';

  const text = (slot.activity ?? '').trim();
  if (!text) return null;
  if (slot.is_sleep !== false && isFallbackSleepActivity(text)) {
    return 'asleep';
  }
  if (isFallbackDrowsyActivity(text)) {
    return 'drowsy';
  }
  return null;
}

/**
 * Classify a schedule slot into visual mood category (`sleep` / `outing` / `home`).
 * When authoritative `sleepState` (`'awake' | 'drowsy' | 'asleep'`) is provided, it is the single
 * source of truth; legacy callers passing a non-sleep-state `homePlaceId` as the 3rd arg remain supported.
 */
export function classifySlotMood(
  activityText?: string | null,
  placeId?: string | null,
  sleepState?: SleepState | string | null,
  homePlaceId?: string | null,
): SlotMoodKind {
  const authoritativeSleep = normalizeKnownSleepState(sleepState);
  const resolvedHomePlaceId =
    homePlaceId !== undefined
      ? homePlaceId
      : authoritativeSleep !== null
        ? undefined
        : sleepState;

  if (authoritativeSleep === 'asleep') {
    return 'sleep';
  }
  if (authoritativeSleep === null) {
    const text = (activityText ?? '').trim();
    if (text && isFallbackSleepActivity(text)) {
      return 'sleep';
    }
  }
  const normalizedPlace = (placeId ?? '').trim().toLowerCase();
  const normalizedHome = (resolvedHomePlaceId ?? '').trim().toLowerCase() || 'home';
  if (normalizedPlace && normalizedPlace !== normalizedHome) {
    return 'outing';
  }
  return 'home';
}

/** Map hour `0..23` to its Storybook time-of-day period metadata. */
export function getTimePeriod(hour: number): PeriodMeta {
  const h = clampHour(hour);
  if (h <= 5) return { ...PERIOD_META_BY_KEY.dawn };
  if (h <= 11) return { ...PERIOD_META_BY_KEY.morning };
  if (h <= 17) return { ...PERIOD_META_BY_KEY.afternoon };
  if (h <= 21) return { ...PERIOD_META_BY_KEY.evening };
  return { ...PERIOD_META_BY_KEY.night };
}

/** Group hourly items chronologically by time-of-day period, omitting empty periods. */
export function groupHoursByPeriod<T extends { hour: number }>(items: T[]): PeriodGroup<T>[] {
  if (items.length === 0) return [];
  const buckets = new Map<TimePeriodKey, T[]>();
  for (const item of items) {
    const { key } = getTimePeriod(item.hour);
    const list = buckets.get(key);
    if (list) {
      list.push(item);
    } else {
      buckets.set(key, [item]);
    }
  }
  const groups: PeriodGroup<T>[] = [];
  for (const key of PERIOD_ORDER) {
    const list = buckets.get(key);
    if (!list || list.length === 0) continue;
    groups.push({
      meta: { ...PERIOD_META_BY_KEY[key] },
      items: list.toSorted((a, b) => clampHour(a.hour) - clampHour(b.hour)),
    });
  }
  return groups;
}

/** Pick the active slot at `nowMinutes` and the next upcoming slot (today only). */
export function pickCurrentAndNextSlot<T extends SlotRangeLike>(
  slots: T[],
  nowMinutes: number,
  isToday: boolean,
): { current: T | null; next: T | null } {
  if (!isToday || slots.length === 0 || !Number.isFinite(nowMinutes) || nowMinutes < 0) {
    return { current: null, next: null };
  }
  const ordered = slots.toSorted(
    (a, b) =>
      getSlotStartMinutes(a) - getSlotStartMinutes(b) ||
      getSlotEndMinutes(a) - getSlotEndMinutes(b),
  );
  const currentIdx = ordered.findIndex((slot) => isSlotNow(slot, nowMinutes, true));
  if (currentIdx !== -1) {
    const current = ordered[currentIdx];
    const currentEnd = getSlotEndMinutes(current);
    const next =
      ordered.find((slot, idx) => idx > currentIdx && getSlotStartMinutes(slot) >= currentEnd) ??
      null;
    return { current, next };
  }
  const next = ordered.find((slot) => getSlotStartMinutes(slot) > nowMinutes) ?? null;
  return { current: null, next };
}

/**
 * Extract valid sub-segments from a revision snapshot, sorted chronologically by `start_minute`.
 * Preserves relative order for ties or segments without numeric `start_minute`.
 */
export function getRevisionSnapshotSegments(
  snap?: ScheduleRevisionSnapshot | null,
): ScheduleRevisionSnapshot[] {
  if (!snap || !Array.isArray(snap.segments) || snap.segments.length === 0) {
    return [];
  }
  const valid = snap.segments.filter(
    (seg): seg is ScheduleRevisionSnapshot =>
      seg !== null && typeof seg === 'object' && !Array.isArray(seg),
  );
  if (valid.length <= 1) return valid;
  return valid.toSorted((a, b) => {
    const aStart =
      typeof a.start_minute === 'number' && Number.isFinite(a.start_minute)
        ? a.start_minute
        : Number.POSITIVE_INFINITY;
    const bStart =
      typeof b.start_minute === 'number' && Number.isFinite(b.start_minute)
        ? b.start_minute
        : Number.POSITIVE_INFINITY;
    return aStart - bStart;
  });
}

/**
 * Resolve display time label for a revision snapshot or sub-segment.
 * Prefers explicit `time_label`, falling back to `fallbackHour` + `start_minute`/`duration_minutes`.
 */
export function resolveSnapshotTimeLabel(
  snap: ScheduleRevisionSnapshot,
  fallbackHour?: number,
  formatTimeLabel?: (hour: number, startMinute?: number, durationMinutes?: number) => string,
): string | null {
  if (typeof snap.time_label === 'string' && snap.time_label.trim()) {
    return snap.time_label.trim();
  }
  if (
    typeof snap.start_minute === 'number' &&
    Number.isFinite(snap.start_minute) &&
    typeof fallbackHour === 'number' &&
    Number.isFinite(fallbackHour)
  ) {
    const durationMinutes =
      typeof snap.duration_minutes === 'number' && Number.isFinite(snap.duration_minutes)
        ? snap.duration_minutes
        : 60;
    if (formatTimeLabel) {
      return formatTimeLabel(fallbackHour, snap.start_minute, durationMinutes);
    }
    const sm = clampStartMinute(snap.start_minute);
    const maxRemaining = Math.max(15, 60 - sm);
    const dm = Math.max(15, Math.min(maxRemaining, Math.round(durationMinutes / 15) * 15));
    return formatSlotTimeRange({
      hour: fallbackHour,
      start_minute: sm,
      end_minute: Math.min(60, sm + dm),
    });
  }
  return null;
}

/**
 * Format the compact header pill for a multi-segment snapshot card (`segments.length > 1`).
 * Displays `整小时 · N 段` when sub-segments contiguously cover `0..60`,
 * `<HH:MM–HH:MM> · N 段` for a contiguous partial range with `fallbackHour`, or `共 N 段` otherwise.
 */
export function formatSnapshotSegmentsBadge(
  segments: readonly ScheduleRevisionSnapshot[],
  fallbackHour?: number,
): string | null {
  if (segments.length <= 1) return null;

  const intervals: Array<{ start: number; end: number }> = [];
  for (const seg of segments) {
    if (typeof seg.start_minute !== 'number' || !Number.isFinite(seg.start_minute)) {
      return `共 ${segments.length} 段`;
    }
    const sm = clampStartMinute(seg.start_minute);
    const rawDm =
      typeof seg.duration_minutes === 'number' && Number.isFinite(seg.duration_minutes)
        ? Math.floor(seg.duration_minutes)
        : 60 - sm;
    const dm = Math.max(1, Math.min(60 - sm, rawDm));
    intervals.push({ start: sm, end: sm + dm });
  }

  const ordered = intervals.toSorted((a, b) => a.start - b.start || a.end - b.end);
  const minStart = ordered[0].start;
  let maxEnd = ordered[0].end;
  for (let i = 1; i < ordered.length; i += 1) {
    if (ordered[i].start > maxEnd) {
      return `共 ${segments.length} 段`;
    }
    if (ordered[i].end > maxEnd) {
      maxEnd = ordered[i].end;
    }
  }

  if (minStart === 0 && maxEnd === 60) {
    return `整小时 · ${segments.length} 段`;
  }
  if (maxEnd > minStart && typeof fallbackHour === 'number' && Number.isFinite(fallbackHour)) {
    const spanLabel = formatSlotTimeRange({
      hour: fallbackHour,
      start_minute: minStart,
      end_minute: maxEnd,
    });
    return `${spanLabel} · ${segments.length} 段`;
  }

  return `共 ${segments.length} 段`;
}
