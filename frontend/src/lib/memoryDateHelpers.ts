/**
 * Pure, DOM-free date formatting, resolution, and validation helpers for the
 * character memory library (`KnowledgePage.tsx`).
 *
 * Design principles:
 * - Pure `YYYY-MM-DD` strings are location-agnostic calendar dates validated
 *   with Gregorian calendar arithmetic — never passed through `new Date('YYYY-MM-DD')`
 *   (which parses as UTC midnight and shifts backward by one day west of UTC).
 * - ISO-8601 timestamps with explicit timezone offsets (`Z` or `±HH:MM`) are
 *   projected into the requested IANA time zone (or browser local time zone) so
 *   UTC midnight crossovers (e.g. 00:00–08:00 Asia/Shanghai) show the true
 *   local calendar date instead of `.slice(0, 10)`.
 */

export type MemoryDateBadgeKind = 'diary' | 'event' | 'created';

export interface MemoryDateBadge {
  text: string;
  kind: MemoryDateBadgeKind;
  title: string;
}

export interface MemoryDateSource {
  diary_date?: string | null;
  event_time?: string | null;
  created_at?: string | null;
}

export type EventTimeValidationResult =
  | { ok: true; value: string | null }
  | { ok: false; error: string };

const ISO_DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;
const ISO_TIMESTAMP_RE =
  /^(\d{4}-\d{2}-\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?(Z|[+-]\d{2}:?\d{2})?$/i;

export const INVALID_EVENT_TIME_ERROR = '日期标签格式无效，请选择有效日期（YYYY-MM-DD）';

function isLeapYear(year: number): boolean {
  return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
}

function daysInMonth(year: number, month: number): number {
  switch (month) {
    case 2:
      return isLeapYear(year) ? 29 : 28;
    case 4:
    case 6:
    case 9:
    case 11:
      return 30;
    default:
      return 31;
  }
}

/**
 * Strictly validate a `YYYY-MM-DD` string as a real Gregorian calendar date.
 * Rejects non-ISO delimiters (`2026/12/21`), unpadded segments (`2026-1-5`),
 * timestamps, surrounding whitespace, and impossible dates (`2026-02-30`, `2026-13-01`).
 */
export function isValidIsoDateString(value: string): boolean {
  if (typeof value !== 'string') return false;
  const match = ISO_DATE_RE.exec(value);
  if (!match) return false;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (year < 1 || month < 1 || month > 12) return false;
  return day >= 1 && day <= daysInMonth(year, month);
}

function formatDateInLocalTimezone(dt: Date): string {
  const year = String(dt.getFullYear()).padStart(4, '0');
  const month = String(dt.getMonth() + 1).padStart(2, '0');
  const day = String(dt.getDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
}

function formatDateInTimeZone(dt: Date, timeZone?: string): string {
  const tz = typeof timeZone === 'string' ? timeZone.trim() : '';
  if (tz) {
    try {
      const formatter = new Intl.DateTimeFormat('en-CA', {
        timeZone: tz,
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
      });
      const formatted = formatter.format(dt);
      if (isValidIsoDateString(formatted)) {
        return formatted;
      }
      const parts = formatter.formatToParts(dt);
      const y = parts.find((p) => p.type === 'year')?.value.padStart(4, '0') ?? '';
      const m = parts.find((p) => p.type === 'month')?.value.padStart(2, '0') ?? '';
      const d = parts.find((p) => p.type === 'day')?.value.padStart(2, '0') ?? '';
      const combined = `${y}-${m}-${d}`;
      if (isValidIsoDateString(combined)) {
        return combined;
      }
    } catch {
      // Invalid IANA timeZone: gracefully fall back to browser local time zone.
    }
  }
  return formatDateInLocalTimezone(dt);
}

function parseIsoTimestampToInstant(trimmed: string): Date | 'floating' | null {
  const match = ISO_TIMESTAMP_RE.exec(trimmed);
  if (!match) return null;

  const [, datePart, hourStr, minuteStr, secondStr = '00', fracStr, rawTz] = match;
  if (!isValidIsoDateString(datePart)) return null;

  const hour = Number(hourStr);
  const minute = Number(minuteStr);
  const second = Number(secondStr);
  if (hour > 23 || minute > 59 || second > 59) return null;

  if (!rawTz) {
    // Floating wall-clock datetime without timezone designator: preserve its calendar date.
    return 'floating';
  }

  let tzNormalized = rawTz.toUpperCase();
  if (tzNormalized !== 'Z') {
    const sign = tzNormalized[0];
    const digits = tzNormalized.slice(1).replace(':', '');
    const tzHour = Number(digits.slice(0, 2));
    const tzMin = Number(digits.slice(2, 4));
    if (tzHour > 23 || tzMin > 59) return null;
    tzNormalized = `${sign}${digits.slice(0, 2)}:${digits.slice(2, 4)}`;
  }

  const msPart = fracStr ? `.${fracStr.slice(0, 3).padEnd(3, '0')}` : '';
  const iso = `${datePart}T${hourStr}:${minuteStr}:${secondStr}${msPart}${tzNormalized}`;
  const dt = new Date(iso);
  return Number.isNaN(dt.getTime()) ? null : dt;
}

function extractFallbackPrefixDate(trimmed: string): string {
  if (trimmed.length < 10) return '';
  // Guard against extra trailing digits glued onto day (e.g. "2026-12-210")
  if (trimmed.length > 10 && /\d/.test(trimmed[10])) return '';
  const prefix = trimmed.slice(0, 10);
  return isValidIsoDateString(prefix) ? prefix : '';
}

/**
 * Format a memory date string (`YYYY-MM-DD` or ISO-8601 timestamp) into a local `YYYY-MM-DD`.
 *
 * - Empty/whitespace returns `""`.
 * - Pure valid `YYYY-MM-DD` is returned verbatim without `Date` parsing (no west-of-UTC drift).
 * - ISO timestamps with timezone offset (`Z` or `±HH:MM`) are formatted in `timeZone`
 *   (or browser local timezone when `timeZone` is omitted).
 * - Invalid timestamps whose first 10 characters form a valid `YYYY-MM-DD` degrade to
 *   those 10 characters; all other invalid inputs return `""`.
 */
export function formatLocalDateFromIso(
  raw: string | null | undefined,
  timeZone?: string,
): string {
  if (typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  if (!trimmed) return '';

  // Pure YYYY-MM-DD shape: validate strictly so invalid calendar dates never roll over via Date.
  if (ISO_DATE_RE.test(trimmed)) {
    return isValidIsoDateString(trimmed) ? trimmed : '';
  }

  const parsed = parseIsoTimestampToInstant(trimmed);
  if (parsed === 'floating') {
    return trimmed.slice(0, 10);
  }
  if (parsed instanceof Date) {
    return formatDateInTimeZone(parsed, timeZone);
  }

  return extractFallbackPrefixDate(trimmed);
}

/**
 * Resolve the canonical date badge displayed on a memory card, matching
 * backend priority: `diary_date` -> `event_time` -> `created_at`.
 */
export function resolveMemoryDateBadge(
  memory: MemoryDateSource,
  timeZone?: string,
): MemoryDateBadge | null {
  const diaryDate = formatLocalDateFromIso(memory.diary_date, timeZone);
  if (diaryDate) {
    return {
      text: diaryDate,
      kind: 'diary',
      title: `日记日期：${diaryDate}`,
    };
  }

  const eventDate = formatLocalDateFromIso(memory.event_time, timeZone);
  if (eventDate) {
    return {
      text: eventDate,
      kind: 'event',
      title: `事件日期：${eventDate}`,
    };
  }

  const createdDate = formatLocalDateFromIso(memory.created_at, timeZone);
  if (createdDate) {
    return {
      text: createdDate,
      kind: 'created',
      title: `记录日期：${createdDate}`,
    };
  }

  return null;
}

/**
 * Normalize a stored `event_time` (`YYYY-MM-DD` or ISO timestamp) into the
 * `YYYY-MM-DD` value expected by `<input type="date">`, or `""` if empty/invalid.
 */
export function normalizeEventTimeForInput(
  raw: string | null | undefined,
  timeZone?: string,
): string {
  return formatLocalDateFromIso(raw, timeZone);
}

/**
 * Validate user-submitted `event_time` form input before persisting.
 * Blank input normalizes to `null`; valid `YYYY-MM-DD` returns trimmed value;
 * anything else returns a validation error.
 */
export function validateEventTimeInput(raw: string): EventTimeValidationResult {
  const trimmed = typeof raw === 'string' ? raw.trim() : '';
  if (!trimmed) {
    return { ok: true, value: null };
  }
  if (isValidIsoDateString(trimmed)) {
    return { ok: true, value: trimmed };
  }
  return {
    ok: false,
    error: INVALID_EVENT_TIME_ERROR,
  };
}
