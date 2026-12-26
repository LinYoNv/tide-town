import type { CharacterTransit, TransitPhase } from './types';

export const DEFAULT_DRESS_LABEL = '正在整理衣衫';
export const DEFAULT_DRESS_SHORT_LABEL = '整理衣衫中';
export const ENDED_WALK_TOMBSTONE_TTL_MS = 30_000;
export const MAX_RETIRED_TRANSIT_INSTANCE_IDS = 16;

const DRESS_ANCHOR_JITTER_MS = 2_000;
const DURATION_ANCHOR_TOLERANCE_MS = 500;

export type EndedWalkTombstones = Record<string, number>;

export interface TransitCharacterLookup {
  name?: string | null;
}

export interface TransitPhaseLike {
  walk_id?: string | null;
  character_id?: string;
  character_name?: string;
  from_room_id?: string | null;
  to_room_id?: string | null;
  to_room_name?: string | null;
  phase?: TransitPhase | string | null;
  dress_duration_ms?: number | null;
  dress_ends_at?: string | null;
  dress_remaining_ms?: number | null;
  dress_reason?: string | null;
  dress_label?: string | null;
  walk_duration_ms?: number | null;
  timeline_revision?: number | null;
  transit_seq?: number | null;
  owner_token?: string | null;
  transit_instance_id?: string | null;
  arrive_at?: string | null;
  duration_ms?: number | null;
  remaining_ms?: number | null;
}

export interface ParsedTransitPhaseFields {
  phase?: TransitPhase;
  dress_duration_ms?: number;
  dress_ends_at?: string | null;
  dress_remaining_ms?: number;
  dress_reason?: string;
  dress_label?: string;
  walk_duration_ms?: number;
  timeline_revision?: number;
  transit_seq?: number;
  owner_token?: string;
  transit_instance_id?: string;
}

export interface ParseTransitPhaseOptions {
  effectiveNowMs: number;
  localStartMs: number;
  rawStartMs: number;
  serverNowMs: number;
  anchorMode: 'remaining_ms' | 'server_now' | 'raw_timestamps';
}

export interface IncomingTransitEntry {
  name: string;
  transit: TransitPhaseLike;
}

export interface IncomingTransitSummary {
  hasAny: boolean;
  hasDressing: boolean;
  hasWalking: boolean;
  shortAriaLabel: string;
  title: string;
  ariaLabel: string;
}

export interface FloorplanDressingBubble {
  text: string;
  fullText: string;
}

export interface MixedPhaseTransitSummary {
  headline: string;
  etaText: string;
  minEtaSec: number;
  hasDressing: boolean;
  hasWalking: boolean;
}

function asFiniteNumber(val: unknown): number | undefined {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string' && val.trim() !== '') {
    const parsed = Number(val);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function resolveEffectiveNowMs(nowMs?: number): number {
  return typeof nowMs === 'number' && Number.isFinite(nowMs) && nowMs > 0 ? nowMs : Date.now();
}

function normalizeSingleLine(raw: string | null | undefined): string {
  if (typeof raw !== 'string') return '';
  return raw.replace(/\s+/g, ' ').trim();
}

function truncateText(text: string, maxChars: number): string {
  const clean = normalizeSingleLine(text);
  if (!clean || maxChars <= 0) return '';
  const units = Array.from(clean);
  if (units.length <= maxChars) return clean;
  if (maxChars === 1) return '…';
  const head = units.slice(0, maxChars - 1).join('').trimEnd();
  return head ? `${head}…` : '…';
}

function resolveTransitCharName(
  transit: TransitPhaseLike,
  charMap?: ReadonlyMap<string, TransitCharacterLookup>,
): string {
  const fromMap = transit.character_id ? normalizeSingleLine(charMap?.get(transit.character_id)?.name) : '';
  if (fromMap) return fromMap;
  const fromTransit = normalizeSingleLine(transit.character_name);
  return fromTransit || '她';
}

function resolveSharedDressLabel(transits: ReadonlyArray<TransitPhaseLike>): string | null {
  const uniqueLabels = new Set<string>();
  for (const t of transits) {
    uniqueLabels.add(getTransitDressLabel(t));
  }
  return uniqueLabels.size === 1 ? Array.from(uniqueLabels)[0] : null;
}

/**
 * Single authoritative dressing-phase predicate across map, topbar, store, and chat UI.
 * Returns `true` only when `phase === 'dressing'` AND:
 * - if a parseable `dress_ends_at` exists: `nowMs < Date.parse(dress_ends_at)`
 * - otherwise (un-normalized relative-only fallback): `dress_remaining_ms > 0`
 * Note: `parseTransitPhaseFields` synthesizes an absolute `dress_ends_at` at normalization time
 * whenever only `dress_remaining_ms > 0` is supplied, so normalized transits always expire cleanly.
 */
export function isTransitDressing(
  transit: TransitPhaseLike | null | undefined,
  nowMs?: number,
): boolean {
  if (!transit || transit.phase !== 'dressing') return false;
  const effectiveNowMs = resolveEffectiveNowMs(nowMs);
  const rawEndsAt = typeof transit.dress_ends_at === 'string' ? transit.dress_ends_at.trim() : '';
  if (rawEndsAt) {
    const endsAtMs = Date.parse(rawEndsAt);
    if (Number.isFinite(endsAtMs)) {
      return effectiveNowMs < endsAtMs;
    }
  }
  return (
    typeof transit.dress_remaining_ms === 'number' &&
    Number.isFinite(transit.dress_remaining_ms) &&
    transit.dress_remaining_ms > 0
  );
}

/**
 * Return the human-readable dressing action label, defaulting to `"正在整理衣衫"`.
 */
export function getTransitDressLabel(
  transit: Pick<TransitPhaseLike, 'dress_label'> | null | undefined,
  fallback = DEFAULT_DRESS_LABEL,
): string {
  const cleaned = normalizeSingleLine(transit?.dress_label);
  return cleaned || fallback;
}

/**
 * Compact badge/chip label for map pins, floor tabs, and narrow bubbles.
 */
export function getTransitDressShortLabel(
  transit: Pick<TransitPhaseLike, 'dress_label'> | null | undefined,
): string {
  const label = getTransitDressLabel(transit);
  if (label.includes('换外出装') || label.includes('换装') || label.includes('换衣')) {
    return '换装中';
  }
  if (label.includes('穿好衣服') || label.includes('穿衣')) {
    return '穿衣中';
  }
  if (label.includes('整理衣衫') || label.includes('整理衣')) {
    return '整理衣衫中';
  }
  const stripped = label.replace(/^正在/, '').trim();
  if (!stripped) return DEFAULT_DRESS_SHORT_LABEL;
  return stripped.endsWith('中') ? stripped : `${stripped}中`;
}

/**
 * Remaining dressing countdown in whole seconds (>= 1), or `null` when not dressing.
 */
export function getTransitDressRemainingSec(
  transit: TransitPhaseLike | null | undefined,
  nowMs?: number,
): number | null {
  if (!isTransitDressing(transit, nowMs) || !transit) return null;
  const effectiveNowMs = resolveEffectiveNowMs(nowMs);
  const rawEndsAt = typeof transit.dress_ends_at === 'string' ? transit.dress_ends_at.trim() : '';
  if (rawEndsAt) {
    const endsAtMs = Date.parse(rawEndsAt);
    if (Number.isFinite(endsAtMs)) {
      return Math.max(1, Math.ceil((endsAtMs - effectiveNowMs) / 1000));
    }
  }
  if (
    typeof transit.dress_remaining_ms === 'number' &&
    Number.isFinite(transit.dress_remaining_ms) &&
    transit.dress_remaining_ms > 0
  ) {
    return Math.max(1, Math.ceil(transit.dress_remaining_ms / 1000));
  }
  return null;
}

/**
 * Remaining total arrival countdown in whole seconds (>= 1), or `null` if unavailable.
 */
export function getTransitArrivalRemainingSec(
  transit: TransitPhaseLike | null | undefined,
  nowMs?: number,
): number | null {
  if (!transit) return null;
  const effectiveNowMs = resolveEffectiveNowMs(nowMs);
  const rawArriveAt = typeof transit.arrive_at === 'string' ? transit.arrive_at.trim() : '';
  if (rawArriveAt) {
    const arriveMs = Date.parse(rawArriveAt);
    if (Number.isFinite(arriveMs)) {
      return Math.max(1, Math.ceil((arriveMs - effectiveNowMs) / 1000));
    }
  }
  if (
    typeof transit.remaining_ms === 'number' &&
    Number.isFinite(transit.remaining_ms) &&
    transit.remaining_ms > 0
  ) {
    return Math.max(1, Math.ceil(transit.remaining_ms / 1000));
  }
  if (
    typeof transit.duration_ms === 'number' &&
    Number.isFinite(transit.duration_ms) &&
    transit.duration_ms > 0
  ) {
    return Math.max(1, Math.ceil(transit.duration_ms / 1000));
  }
  return null;
}

/**
 * Unified ETA helper (always returns a whole second >= 1) shared by chat room & banners.
 */
export function computeTransitEtaSec(
  transit: TransitPhaseLike | null | undefined,
  nowMs?: number,
): number {
  if (!transit) return 1;
  const effectiveNowMs = resolveEffectiveNowMs(nowMs);

  if (typeof transit.arrive_at === 'string' && transit.arrive_at.trim()) {
    const arriveMs = Date.parse(transit.arrive_at.trim());
    if (Number.isFinite(arriveMs)) {
      return Math.max(1, Math.ceil((arriveMs - effectiveNowMs) / 1000));
    }
  }

  if (typeof transit.dress_ends_at === 'string' && transit.dress_ends_at.trim()) {
    const dressEndsMs = Date.parse(transit.dress_ends_at.trim());
    if (Number.isFinite(dressEndsMs)) {
      return Math.max(1, Math.ceil((dressEndsMs - effectiveNowMs) / 1000));
    }
  }

  if (
    typeof transit.remaining_ms === 'number' &&
    Number.isFinite(transit.remaining_ms) &&
    transit.remaining_ms > 0
  ) {
    return Math.max(1, Math.ceil(transit.remaining_ms / 1000));
  }

  if (
    typeof transit.duration_ms === 'number' &&
    Number.isFinite(transit.duration_ms) &&
    transit.duration_ms > 0
  ) {
    return Math.max(1, Math.ceil(transit.duration_ms / 1000));
  }

  if (
    typeof transit.dress_remaining_ms === 'number' &&
    Number.isFinite(transit.dress_remaining_ms) &&
    transit.dress_remaining_ms > 0
  ) {
    return Math.max(1, Math.ceil(transit.dress_remaining_ms / 1000));
  }

  return 1;
}

/**
 * Format the action headline without character name or countdown:
 * - dressing: `正在整理衣衫，稍后前往 ${destLabel}`
 * - walking:  `正走向 ${destLabel}`
 */
export function formatTransitHeadline(
  transit: TransitPhaseLike | null | undefined,
  destLabel: string,
  nowMs?: number,
): string {
  const cleanDest = normalizeSingleLine(destLabel) || '目的地';
  if (isTransitDressing(transit, nowMs)) {
    return `${getTransitDressLabel(transit)}，稍后前往 ${cleanDest}`;
  }
  return `正走向 ${cleanDest}`;
}

/**
 * Format remaining seconds cleanly for both dressing countdown and total arrival countdown.
 */
export function formatTransitRemainingLabel(
  transit: TransitPhaseLike | null | undefined,
  nowMs?: number,
): string {
  const totalSec = getTransitArrivalRemainingSec(transit, nowMs);
  if (isTransitDressing(transit, nowMs)) {
    const dressSec = getTransitDressRemainingSec(transit, nowMs);
    if (dressSec !== null && totalSec !== null && totalSec > dressSec) {
      return `整理约 ${dressSec} 秒 · 总计约 ${totalSec} 秒`;
    }
    if (dressSec !== null) {
      return `约 ${dressSec} 秒`;
    }
  }
  if (totalSec !== null) {
    return `约 ${totalSec} 秒`;
  }
  return '';
}

/**
 * Format a full single-line transit banner notice:
 * - dressing: `{name} {dress_label}，稍后前往 {dest}（约 X 秒）…`
 * - walking:  `{name} 正走向 {dest}（约 X 秒）…`
 */
export function formatTransitBannerNotice(
  characterName: string,
  transit: TransitPhaseLike | null | undefined,
  destLabel: string,
  nowMs?: number,
): string {
  const name = normalizeSingleLine(characterName) || '她';
  const headline = formatTransitHeadline(transit, destLabel, nowMs);
  const sec =
    getTransitArrivalRemainingSec(transit, nowMs) ??
    getTransitDressRemainingSec(transit, nowMs);
  return sec !== null ? `${name} ${headline}（约 ${sec} 秒）…` : `${name} ${headline}…`;
}

/**
 * Format an L2 floorplan floating bubble for a character currently in the `dressing` phase.
 * Returns `null` when the character is already walking so callers fall back to standard walk bubbles.
 */
export function formatFloorplanDressingBubble(
  transit: TransitPhaseLike | null | undefined,
  destRoomName: string,
  nowMs?: number,
  maxChars = 16,
): FloorplanDressingBubble | null {
  if (!isTransitDressing(transit, nowMs)) return null;
  const shortLabel = getTransitDressShortLabel(transit);
  const dressSec =
    getTransitDressRemainingSec(transit, nowMs) ??
    getTransitArrivalRemainingSec(transit, nowMs) ??
    1;
  const suffix = ` · ${dressSec}s`;
  const rawShort = `${shortLabel}${suffix}`;
  const effectiveLimit = Math.max(8, Math.floor(maxChars));
  const text =
    Array.from(rawShort).length <= effectiveLimit
      ? rawShort
      : `${truncateText(shortLabel, Math.max(3, effectiveLimit - Array.from(suffix).length))}${suffix}`;
  const headline = formatTransitHeadline(transit, destRoomName, nowMs);
  const remaining = formatTransitRemainingLabel(transit, nowMs);
  const fullText = remaining ? `${headline}（${remaining}）` : headline;
  return { text, fullText };
}

/**
 * Summarize incoming characters heading toward the user's current room for Layout / TownMap portals.
 * Preserves the legacy `"有人正走来"` wording verbatim when all incoming characters are walking.
 */
export function formatIncomingTransitSummary(
  entries: ReadonlyArray<IncomingTransitEntry>,
  nowMs?: number,
): IncomingTransitSummary {
  const dressingEntries: Array<{ name: string; label: string; shortLabel: string }> = [];
  const walkingNames: string[] = [];

  for (const entry of entries) {
    const name = normalizeSingleLine(entry.name) || '居民';
    if (isTransitDressing(entry.transit, nowMs)) {
      dressingEntries.push({
        name,
        label: getTransitDressLabel(entry.transit),
        shortLabel: getTransitDressShortLabel(entry.transit),
      });
    } else {
      walkingNames.push(name);
    }
  }

  const hasDressing = dressingEntries.length > 0;
  const hasWalking = walkingNames.length > 0;
  const hasAny = hasDressing || hasWalking;

  if (!hasAny) {
    return {
      hasAny: false,
      hasDressing: false,
      hasWalking: false,
      shortAriaLabel: '有人正走来',
      title: '有人正走来',
      ariaLabel: '',
    };
  }

  if (!hasDressing) {
    const joined = walkingNames.join('、');
    return {
      hasAny: true,
      hasDressing: false,
      hasWalking: true,
      shortAriaLabel: '有人正走来',
      title: `有人正走来：${joined}`,
      ariaLabel: `有人正走来：${joined}`,
    };
  }

  const dressingPart =
    dressingEntries.length === 1
      ? `${dressingEntries[0].name} ${dressingEntries[0].label}，稍后走来`
      : `${dressingEntries.map((d) => `${d.name}（${d.shortLabel}）`).join('、')}，稍后走来`;

  if (!hasWalking) {
    return {
      hasAny: true,
      hasDressing: true,
      hasWalking: false,
      shortAriaLabel:
        dressingEntries.length === 1
          ? `${dressingEntries[0].name}${dressingEntries[0].label}，稍后走来`
          : '有人正在整理衣衫，稍后走来',
      title: dressingPart,
      ariaLabel: dressingPart,
    };
  }

  const combined = `有人正走来：${walkingNames.join('、')}；${dressingPart}`;
  return {
    hasAny: true,
    hasDressing: true,
    hasWalking: true,
    shortAriaLabel: '有人正走来',
    title: combined,
    ariaLabel: combined,
  };
}

// --- Unified Chat Room In-Transit Copy Helpers (Single Source of Truth for ChatRoomPage) ---

/**
 * Formats a single incoming character's activity card text (room scene overview).
 */
export function formatIncomingTransitActivityText(
  transit: TransitPhaseLike,
  nowMs?: number,
): string {
  const etaSec = computeTransitEtaSec(transit, nowMs);
  if (isTransitDressing(transit, nowMs)) {
    const label = getTransitDressLabel(transit);
    return `${label}，稍后走过来（约 ${etaSec} 秒）`;
  }
  return `正在走过来（还剩 ${etaSec} 秒）`;
}

/**
 * Formats a compact incoming/outgoing transit status pill for the chat header.
 */
export function formatIncomingTransitPillHint(
  transit: TransitPhaseLike,
  nowMs?: number,
): string {
  const etaSec = computeTransitEtaSec(transit, nowMs);
  if (isTransitDressing(transit, nowMs)) {
    return `${getTransitDressLabel(transit)} · ${etaSec}s`;
  }
  return `正在走来 · ${etaSec}s`;
}

/**
 * Formats incoming transit headline for empty-room fallback card & compact header chip.
 */
export function formatIncomingTransitsHeadline(
  transits: ReadonlyArray<TransitPhaseLike>,
  charMap?: ReadonlyMap<string, TransitCharacterLookup>,
  nowMs?: number,
  opts?: { includeEta?: boolean },
): string {
  if (transits.length === 0) return '';

  const dressing: TransitPhaseLike[] = [];
  const walking: TransitPhaseLike[] = [];
  for (const t of transits) {
    if (isTransitDressing(t, nowMs)) {
      dressing.push(t);
    } else {
      walking.push(t);
    }
  }

  if (dressing.length === 0) {
    const names = walking.map((t) => resolveTransitCharName(t, charMap)).join('、');
    return `${names} 正在走过来`;
  }

  if (walking.length === 0) {
    const names = dressing.map((t) => resolveTransitCharName(t, charMap)).join('、');
    const sharedLabel = resolveSharedDressLabel(dressing);
    if (opts?.includeEta) {
      const minSec = Math.min(...dressing.map((t) => computeTransitEtaSec(t, nowMs)));
      const etaSuffix =
        dressing.length > 1 ? `（最早约 ${minSec} 秒）` : `（约 ${minSec} 秒）`;
      if (sharedLabel) {
        return `${names} ${sharedLabel}，稍后走过来${etaSuffix}`;
      }
      return `${names} 正在穿衣整理，马上过来${etaSuffix}`;
    }
    if (sharedLabel) {
      return `${names} ${sharedLabel}，马上过来`;
    }
    return `${names} 正在穿衣整理，马上过来`;
  }

  const walkingNames = walking.map((t) => resolveTransitCharName(t, charMap)).join('、');
  const dressingNames = dressing.map((t) => resolveTransitCharName(t, charMap)).join('、');
  const sharedDressLabel = resolveSharedDressLabel(dressing) || '正在穿衣整理';
  return `${walkingNames} 正在走过来，${dressingNames} ${sharedDressLabel}`;
}

/**
 * Formats the non-blocking incoming transit banner above the in-person chat timeline.
 * Distinguishes single-character ETA from multi-character earliest-arrival ETA.
 */
export function formatIncomingTransitsBannerText(
  transits: ReadonlyArray<TransitPhaseLike>,
  charMap?: ReadonlyMap<string, TransitCharacterLookup>,
  nowMs?: number,
): string {
  if (transits.length === 0) return '';

  const dressing: TransitPhaseLike[] = [];
  const walking: TransitPhaseLike[] = [];
  for (const t of transits) {
    if (isTransitDressing(t, nowMs)) {
      dressing.push(t);
    } else {
      walking.push(t);
    }
  }

  const minSec = Math.min(...transits.map((t) => computeTransitEtaSec(t, nowMs)));
  const isMulti = transits.length > 1;
  const pronoun = isMulti ? '她们' : '她';

  if (dressing.length === 0) {
    const names = walking.map((t) => resolveTransitCharName(t, charMap)).join('、');
    const etaText = isMulti ? `最早约 ${minSec} 秒到达` : `还剩 ${minSec} 秒`;
    return `${names} 正在走过来（${etaText}），直接发消息${pronoun}会立刻推门进来～`;
  }

  if (walking.length === 0) {
    const names = dressing.map((t) => resolveTransitCharName(t, charMap)).join('、');
    const sharedLabel = resolveSharedDressLabel(dressing);
    const etaText = isMulti ? `最早约 ${minSec} 秒到达` : `约 ${minSec} 秒`;
    if (sharedLabel) {
      return `${names} ${sharedLabel}，稍后走过来（${etaText}），直接发消息${pronoun}会整理好立刻过来～`;
    }
    return `${names} 正在穿衣整理，马上过来（${etaText}），直接发消息${pronoun}会整理好立刻过来～`;
  }

  const walkingNames = walking.map((t) => resolveTransitCharName(t, charMap)).join('、');
  const dressingNames = dressing.map((t) => resolveTransitCharName(t, charMap)).join('、');
  const sharedDressLabel = resolveSharedDressLabel(dressing) || '正在穿衣整理';
  return `${walkingNames} 正在走过来，${dressingNames} ${sharedDressLabel}（最早约 ${minSec} 秒到达），直接发消息她们会立刻过来～`;
}

/**
 * Formats a group/multi-character outgoing transit summary (e.g. phone group banner)
 * with explicit phase grouping so characters still dressing are NEVER described as walking,
 * and multi-character ETA explicitly clarifies earliest arrival.
 */
export function formatMixedPhaseTransitSummary(
  transits: ReadonlyArray<TransitPhaseLike>,
  targetRoomLabel: string,
  charMap?: ReadonlyMap<string, TransitCharacterLookup>,
  nowMs?: number,
  opts?: {
    walkingVerb?: string;
    isUserRoom?: boolean;
    otherCount?: number;
  },
): MixedPhaseTransitSummary {
  const dest = normalizeSingleLine(targetRoomLabel) || '目的地';
  const walkingVerb = opts?.walkingVerb?.trim() || '正在赶往';
  const userRoomSuffix = opts?.isUserRoom ? '（你所在房间）' : '';
  const otherSuffix =
    typeof opts?.otherCount === 'number' && opts.otherCount > 0
      ? `，另有 ${opts.otherCount} 位在路上`
      : '';

  if (transits.length === 0) {
    return {
      headline: `${walkingVerb} ${dest}${userRoomSuffix}${otherSuffix}`,
      etaText: '',
      minEtaSec: 1,
      hasDressing: false,
      hasWalking: false,
    };
  }

  const dressing: TransitPhaseLike[] = [];
  const walking: TransitPhaseLike[] = [];
  for (const t of transits) {
    if (isTransitDressing(t, nowMs)) {
      dressing.push(t);
    } else {
      walking.push(t);
    }
  }

  const minEtaSec = Math.min(...transits.map((t) => computeTransitEtaSec(t, nowMs)));
  const etaText =
    transits.length > 1
      ? `（最早约 ${minEtaSec} 秒后到达）`
      : `（约 ${minEtaSec} 秒后到达）`;

  if (dressing.length === 0) {
    const names = walking.map((t) => resolveTransitCharName(t, charMap)).join('、');
    return {
      headline: `${names} ${walkingVerb} ${dest}${userRoomSuffix}${otherSuffix}`,
      etaText,
      minEtaSec,
      hasDressing: false,
      hasWalking: true,
    };
  }

  if (walking.length === 0) {
    const names = dressing.map((t) => resolveTransitCharName(t, charMap)).join('、');
    const sharedLabel = resolveSharedDressLabel(dressing) || '正在穿衣整理';
    const laterVerb = walkingVerb.replace(/^正在/, '').replace(/^正/, '') || '前往';
    return {
      headline: `${names} ${sharedLabel}，稍后${laterVerb} ${dest}${userRoomSuffix}${otherSuffix}`,
      etaText,
      minEtaSec,
      hasDressing: true,
      hasWalking: false,
    };
  }

  const sharedDressLabel = resolveSharedDressLabel(dressing);
  const dressPart =
    dressing.length === 1
      ? `${resolveTransitCharName(dressing[0], charMap)} ${getTransitDressLabel(dressing[0])}`
      : sharedDressLabel
        ? `${dressing.map((t) => resolveTransitCharName(t, charMap)).join('、')} ${sharedDressLabel}`
        : dressing
            .map((t) => `${resolveTransitCharName(t, charMap)}（${getTransitDressShortLabel(t)}）`)
            .join('、');
  const walkNames = walking.map((t) => resolveTransitCharName(t, charMap)).join('、');
  return {
    headline: `${dressPart}，${walkNames} ${walkingVerb} ${dest}${userRoomSuffix}${otherSuffix}`,
    etaText,
    minEtaSec,
    hasDressing: true,
    hasWalking: true,
  };
}

/**
 * Formats a concise outgoing transit action verb for a single character (DM phone / follow banner).
 * For multi-character groups that may mix phases, use `formatMixedPhaseTransitSummary`.
 */
export function formatTransitHeadingVerb(
  transits: ReadonlyArray<TransitPhaseLike>,
  targetRoomLabel: string,
  nowMs?: number,
  walkingVerb = '正在赶往',
): string {
  const dest = normalizeSingleLine(targetRoomLabel) || '目的地';
  if (transits.length === 0) return `${walkingVerb} ${dest}`;
  const dressing = transits.filter((t) => isTransitDressing(t, nowMs));
  if (dressing.length === 0) {
    return `${walkingVerb} ${dest}`;
  }
  const laterVerb = walkingVerb.replace(/^正在/, '').replace(/^正/, '') || '前往';
  if (dressing.length === transits.length) {
    const sharedLabel = resolveSharedDressLabel(dressing);
    return `${sharedLabel || '正在穿衣整理'}，稍后${laterVerb} ${dest}`;
  }
  return `部分整理中、其余${walkingVerb} ${dest}`;
}

/**
 * Find the earliest upcoming `dress_ends_at` timestamp (ms) among currently dressing transits
 * so UI components can schedule a single one-shot transition timer with zero idle polling.
 */
export function getNextDressingEndMs(
  transits: ReadonlyArray<TransitPhaseLike | null | undefined>,
  nowMs?: number,
): number | null {
  const effectiveNowMs = resolveEffectiveNowMs(nowMs);
  let earliest: number | null = null;
  for (const transit of transits) {
    if (!isTransitDressing(transit, effectiveNowMs) || !transit) continue;
    const rawEndsAt = typeof transit.dress_ends_at === 'string' ? transit.dress_ends_at.trim() : '';
    if (!rawEndsAt) continue;
    const parsed = Date.parse(rawEndsAt);
    if (!Number.isFinite(parsed) || parsed <= effectiveNowMs) continue;
    if (earliest === null || parsed < earliest) {
      earliest = parsed;
    }
  }
  return earliest;
}

// --- Normalization, Tombstones & Store Synchronization Core ---

/**
 * Safely parse optional dressing-phase & timeline-revision fields from a raw backend transit / WS payload,
 * rebasing `dress_ends_at` into the client clock domain to stay immune to server/client skew.
 * When `phase === 'dressing'` and only relative `dress_remaining_ms > 0` is present without a valid
 * `dress_ends_at`, synthesizes an absolute client-side `dress_ends_at` once at normalization time
 * so UI transitions automatically even if no follow-up WS event arrives.
 */
export function parseTransitPhaseFields(
  obj: Record<string, unknown>,
  opts: ParseTransitPhaseOptions,
): ParsedTransitPhaseFields {
  const out: ParsedTransitPhaseFields = {};

  const rawPhase = typeof obj.phase === 'string' ? obj.phase.trim().toLowerCase() : '';
  const phase: TransitPhase | undefined =
    rawPhase === 'dressing' || rawPhase === 'walking' ? rawPhase : undefined;
  if (phase !== undefined) {
    out.phase = phase;
  }

  const rawDressDuration = asFiniteNumber(obj.dress_duration_ms);
  if (rawDressDuration !== undefined && rawDressDuration >= 0) {
    out.dress_duration_ms = Math.round(rawDressDuration);
  }

  const rawDressRemaining = asFiniteNumber(obj.dress_remaining_ms);
  const normalizedDressRemaining =
    rawDressRemaining !== undefined && rawDressRemaining >= 0
      ? Math.round(rawDressRemaining)
      : undefined;
  if (normalizedDressRemaining !== undefined) {
    out.dress_remaining_ms = normalizedDressRemaining;
  }

  let hasAbsoluteDressEndsAt = false;
  if (typeof obj.dress_ends_at === 'string' && obj.dress_ends_at.trim()) {
    const rawEndsMs = Date.parse(obj.dress_ends_at.trim());
    if (Number.isFinite(rawEndsMs)) {
      let localEndsMs: number;
      if (phase === 'dressing' && normalizedDressRemaining !== undefined) {
        localEndsMs = opts.effectiveNowMs + normalizedDressRemaining;
      } else if (Number.isFinite(opts.serverNowMs)) {
        localEndsMs = rawEndsMs + (opts.effectiveNowMs - opts.serverNowMs);
      } else if (opts.anchorMode === 'remaining_ms') {
        localEndsMs = rawEndsMs + (opts.localStartMs - opts.rawStartMs);
      } else {
        localEndsMs = rawEndsMs;
      }
      out.dress_ends_at = new Date(localEndsMs).toISOString();
      hasAbsoluteDressEndsAt = true;
    }
  }

  if (!hasAbsoluteDressEndsAt) {
    if (phase === 'dressing' && normalizedDressRemaining !== undefined && normalizedDressRemaining > 0) {
      // Synthesize a single absolute deadline from relative dress_remaining_ms so local clocks expire on time.
      out.dress_ends_at = new Date(opts.effectiveNowMs + normalizedDressRemaining).toISOString();
    } else if (obj.dress_ends_at === null) {
      out.dress_ends_at = null;
    }
  }

  const rawDressReason = typeof obj.dress_reason === 'string' ? obj.dress_reason.trim() : '';
  if (rawDressReason) {
    out.dress_reason = rawDressReason;
  }

  const rawDressLabel = typeof obj.dress_label === 'string' ? obj.dress_label.trim() : '';
  if (rawDressLabel) {
    out.dress_label = rawDressLabel;
  }

  const rawWalkDuration = asFiniteNumber(obj.walk_duration_ms);
  if (rawWalkDuration !== undefined && rawWalkDuration >= 0) {
    out.walk_duration_ms = Math.round(rawWalkDuration);
  }

  const rawTimelineRev = asFiniteNumber(obj.timeline_revision);
  if (rawTimelineRev !== undefined && rawTimelineRev >= 1) {
    out.timeline_revision = Math.round(rawTimelineRev);
  }

  const rawTransitSeq = asFiniteNumber(obj.transit_seq);
  if (rawTransitSeq !== undefined && rawTransitSeq >= 1) {
    out.transit_seq = Math.round(rawTransitSeq);
  }

  const rawOwnerToken = typeof obj.owner_token === 'string' ? obj.owner_token.trim() : '';
  if (rawOwnerToken) {
    out.owner_token = rawOwnerToken;
  }

  const rawInstanceId =
    typeof obj.transit_instance_id === 'string' ? obj.transit_instance_id.trim() : '';
  if (rawInstanceId) {
    out.transit_instance_id = rawInstanceId;
  }

  return out;
}

/**
 * Remove expired tombstone entries older than `ttlMs`.
 */
export function pruneEndedWalkTombstones(
  tombstones: EndedWalkTombstones,
  nowMs = Date.now(),
  ttlMs = ENDED_WALK_TOMBSTONE_TTL_MS,
): EndedWalkTombstones {
  const effectiveNowMs = resolveEffectiveNowMs(nowMs);
  let changed = false;
  const next: EndedWalkTombstones = {};
  for (const [walkId, endedAt] of Object.entries(tombstones)) {
    if (Number.isFinite(endedAt) && effectiveNowMs - endedAt <= ttlMs) {
      next[walkId] = endedAt;
    } else {
      changed = true;
    }
  }
  return changed ? next : tombstones;
}

/**
 * Record a completed/cancelled `walk_id` tombstone (pruning expired entries).
 */
export function recordEndedWalkTombstone(
  tombstones: EndedWalkTombstones,
  walkId: string | null | undefined,
  nowMs = Date.now(),
  ttlMs = ENDED_WALK_TOMBSTONE_TTL_MS,
): EndedWalkTombstones {
  const cleaned = typeof walkId === 'string' ? walkId.trim() : '';
  const pruned = pruneEndedWalkTombstones(tombstones, nowMs, ttlMs);
  if (!cleaned) return pruned;
  const effectiveNowMs = resolveEffectiveNowMs(nowMs);
  return {
    ...pruned,
    [cleaned]: effectiveNowMs,
  };
}

/**
 * Check whether a `walk_id` has recently ended/cancelled and must not be resurrected by stale polls.
 */
export function isWalkIdTombstoned(
  tombstones: EndedWalkTombstones | null | undefined,
  walkId: string | null | undefined,
  nowMs = Date.now(),
  ttlMs = ENDED_WALK_TOMBSTONE_TTL_MS,
): boolean {
  if (!tombstones) return false;
  const cleaned = typeof walkId === 'string' ? walkId.trim() : '';
  if (!cleaned) return false;
  const endedAt = tombstones[cleaned];
  if (typeof endedAt !== 'number' || !Number.isFinite(endedAt)) return false;
  const effectiveNowMs = resolveEffectiveNowMs(nowMs);
  return effectiveNowMs - endedAt <= ttlMs;
}

export interface EpochScopedFetchState {
  epoch: number;
  promise: Promise<void>;
}

/**
 * Deduplicate concurrent requests within the SAME `epoch`, start a fresh request
 * whenever `getEpoch()` has advanced, and discard stale responses whose captured
 * `reqEpoch` no longer matches `getEpoch()` on completion (T55).
 */
export function runEpochScopedFetch<T>(
  slot: { current: EpochScopedFetchState | null },
  getEpoch: () => number,
  fetcher: () => Promise<T>,
  onCommit: (data: T) => void,
  hooks?: {
    onStart?: () => void;
    onError?: (err: unknown) => void;
    onFinallyLatest?: () => void;
  },
): Promise<void> {
  const reqEpoch = getEpoch();
  if (slot.current && slot.current.epoch === reqEpoch) {
    return slot.current.promise;
  }
  hooks?.onStart?.();
  let entry: EpochScopedFetchState | null = null;
  const promise = (async () => {
    try {
      const data = await fetcher();
      if (getEpoch() !== reqEpoch) {
        return;
      }
      onCommit(data);
    } catch (err) {
      if (getEpoch() === reqEpoch) {
        hooks?.onError?.(err);
      }
    } finally {
      if (slot.current === entry) {
        slot.current = null;
        hooks?.onFinallyLatest?.();
      }
    }
  })();
  entry = { epoch: reqEpoch, promise };
  slot.current = entry;
  return promise;
}

/**
 * Record an old backend `transit_instance_id` as retired in a bounded FIFO `Set` (T56).
 */
export function retireTransitInstanceIdSet(
  prev: ReadonlySet<string>,
  oldInstanceId: string | null | undefined,
  maxSize = MAX_RETIRED_TRANSIT_INSTANCE_IDS,
): Set<string> {
  const cleaned = typeof oldInstanceId === 'string' ? oldInstanceId.trim() : '';
  if (!cleaned) return prev as Set<string>;
  const next = new Set(prev);
  next.delete(cleaned);
  next.add(cleaned);
  while (next.size > maxSize) {
    const oldest = next.values().next().value;
    if (oldest === undefined) break;
    next.delete(oldest);
  }
  return next;
}

/**
 * Check whether a `transit_instance_id` belongs to a retired backend instance (T56).
 */
export function isTransitInstanceRetired(
  retired: ReadonlySet<string> | readonly string[] | null | undefined,
  instanceId: string | null | undefined,
): boolean {
  if (!retired) return false;
  const cleaned = typeof instanceId === 'string' ? instanceId.trim() : '';
  if (!cleaned) return false;
  return 'has' in retired ? retired.has(cleaned) : retired.includes(cleaned);
}

/**
 * Remove all active transits that do NOT belong to `newInstanceId` when the backend
 * restarts into a new `transit_instance_id` (T67).
 */
export function purgeTransitsFromOtherInstances(
  transits: Record<string, CharacterTransit>,
  newInstanceId: string,
): Record<string, CharacterTransit> {
  const cleanedNew = newInstanceId.trim();
  if (!cleanedNew) return transits;
  let changed = false;
  const next: Record<string, CharacterTransit> = {};
  for (const [charId, transit] of Object.entries(transits)) {
    const inst =
      typeof transit.transit_instance_id === 'string' ? transit.transit_instance_id.trim() : '';
    if (inst === cleanedNew) {
      next[charId] = transit;
    } else {
      changed = true;
    }
  }
  return changed ? next : transits;
}

export interface CharacterTransitSyncLike {
  id?: string;
  character_id?: string;
  transit?: CharacterTransit | null;
}

export interface MergeCharacterTransitsOptions {
  tombstones?: EndedWalkTombstones;
  retiredInstanceIds?: ReadonlySet<string>;
  lastWsEpochByChar?: Readonly<Record<string, number>>;
  lastTransitSeqByChar?: Readonly<Record<string, number>>;
  pollStartEpoch?: number;
  nowMs?: number;
  isExpired: (transit: CharacterTransit, nowMs: number) => boolean;
  onDroppedExpired?: (charId: string, incoming: CharacterTransit) => void;
}

/**
 * Determine whether two `CharacterTransit` snapshots are identical for store deduplication.
 * Includes `phase`, `dress_ends_at`, `dress_label`, `timeline_revision`, `transit_seq`, and `owner_token`
 * so phase transitions, accelerations, and ownership handoffs are never swallowed as no-ops.
 */
export function isSameCharacterTransit(
  a: CharacterTransit | undefined,
  b: CharacterTransit,
): boolean {
  if (!a) return false;
  return (
    a.walk_id === b.walk_id &&
    a.character_id === b.character_id &&
    a.from_room_id === b.from_room_id &&
    a.to_room_id === b.to_room_id &&
    a.started_at === b.started_at &&
    a.arrive_at === b.arrive_at &&
    a.duration_ms === b.duration_ms &&
    a.hops === b.hops &&
    a.waypoints.length === b.waypoints.length &&
    a.phase === b.phase &&
    a.dress_ends_at === b.dress_ends_at &&
    a.dress_label === b.dress_label &&
    a.timeline_revision === b.timeline_revision &&
    a.transit_seq === b.transit_seq &&
    a.owner_token === b.owner_token &&
    a.transit_instance_id === b.transit_instance_id
  );
}

/**
 * Stabilize local clock anchors (`started_at`, `arrive_at`) ONLY for ordinary poll jitter on the
 * exact same `walk_id`, `timeline_revision`, `transit_seq`, `phase`, `duration_ms` (±500ms),
 * `owner_token`, and waypoint count.
 *
 * Guarantees:
 * - P1-08 (cross-walk_id): Rejects an older walk whole when `incoming.transit_seq < existing.transit_seq`,
 *   or (when `transit_seq` is missing on either side) when `Date.parse(incoming.started_at) < Date.parse(existing.started_at)`.
 * - P1-02 (same-walk_id): Any `timeline_revision` / `transit_seq` increment, substantial `duration_ms`
 *   change (fast-summon), waypoint rewrite, or `phase` transition adopts the full incoming timeline
 *   cleanly with zero old/new anchor stitching.
 * - P1-08 (same-walk_id): Rejects stale older `timeline_revision` / `transit_seq` packets whole and
 *   rejects delayed `dressing` packets whole once `existing` has reached `walking` OR local clock
 *   has already crossed `existing.dress_ends_at`.
 */
export function stabilizeCharacterTransitAnchor(
  existing: CharacterTransit | undefined,
  incoming: CharacterTransit,
  nowMs: number,
  isExpired: (transit: CharacterTransit, nowMs: number) => boolean,
): CharacterTransit {
  if (!existing || isExpired(existing, nowMs)) {
    return incoming;
  }

  // T45: Backend restarted with a new transit_instance_id -> always accept the new instance's transit whole.
  const existingInstanceId =
    typeof existing.transit_instance_id === 'string' ? existing.transit_instance_id.trim() : '';
  const incomingInstanceId =
    typeof incoming.transit_instance_id === 'string' ? incoming.transit_instance_id.trim() : '';
  if (existingInstanceId && incomingInstanceId && existingInstanceId !== incomingInstanceId) {
    return incoming;
  }

  const existingSeq =
    typeof existing.transit_seq === 'number' && Number.isFinite(existing.transit_seq)
      ? existing.transit_seq
      : undefined;
  const incomingSeq =
    typeof incoming.transit_seq === 'number' && Number.isFinite(incoming.transit_seq)
      ? incoming.transit_seq
      : undefined;

  // Cross-walk_id stale-order guard (P1-08): never let an older walk overwrite a newer walk.
  if (existing.walk_id && incoming.walk_id && existing.walk_id !== incoming.walk_id) {
    if (existingSeq !== undefined && incomingSeq !== undefined) {
      if (incomingSeq < existingSeq) {
        return existing;
      }
      if (incomingSeq > existingSeq) {
        return incoming;
      }
    }
    const existingStartMs = Date.parse(existing.started_at);
    const incomingStartMs = Date.parse(incoming.started_at);
    if (
      Number.isFinite(existingStartMs) &&
      Number.isFinite(incomingStartMs) &&
      incomingStartMs < existingStartMs
    ) {
      return existing;
    }
    return incoming;
  }

  if (!existing.walk_id || existing.walk_id !== incoming.walk_id) {
    return incoming;
  }

  // Same walk_id Guard 0: Reject stale older transit_seq packet whole.
  if (existingSeq !== undefined && incomingSeq !== undefined && incomingSeq < existingSeq) {
    return existing;
  }

  const existingRev =
    typeof existing.timeline_revision === 'number' && Number.isFinite(existing.timeline_revision)
      ? existing.timeline_revision
      : undefined;
  const incomingRev =
    typeof incoming.timeline_revision === 'number' && Number.isFinite(incoming.timeline_revision)
      ? incoming.timeline_revision
      : undefined;

  // Guard 1: Reject stale older timeline_revision packet whole.
  if (existingRev !== undefined && incomingRev !== undefined && incomingRev < existingRev) {
    return existing;
  }

  // Guard 2: Monotonic phase protection (P1-08).
  // Once we are already in walking OR local clock has crossed existing.dress_ends_at,
  // reject any delayed `dressing` poll packet whole instead of stitching fields or extending deadline.
  const existingAlreadyPastDressing =
    existing.phase === 'walking' ||
    (existing.phase === 'dressing' && !isTransitDressing(existing, nowMs));
  if (existingAlreadyPastDressing && incoming.phase === 'dressing') {
    return existing;
  }

  // Case 3 (P1-02): Timeline revision / seq bump, substantial duration change (fast-summon),
  // waypoint topology change, owner handoff, or phase transition -> adopt the complete incoming timeline.
  const seqAdvanced =
    incomingSeq !== undefined && (existingSeq === undefined || incomingSeq > existingSeq);
  const revisionAdvanced =
    incomingRev !== undefined && (existingRev === undefined || incomingRev > existingRev);
  const durationChanged =
    Math.abs(incoming.duration_ms - existing.duration_ms) > DURATION_ANCHOR_TOLERANCE_MS;
  const waypointsChanged = incoming.waypoints.length !== existing.waypoints.length;
  const phaseChanged = existing.phase !== incoming.phase;
  const ownerChanged = existing.owner_token !== incoming.owner_token;

  if (
    seqAdvanced ||
    revisionAdvanced ||
    durationChanged ||
    waypointsChanged ||
    phaseChanged ||
    ownerChanged
  ) {
    return incoming;
  }

  // Case 4: Same walk_id, same timeline_revision, same transit_seq, same phase, same duration -> ordinary poll jitter.
  // Preserve local started_at/arrive_at and dampen minor dress_ends_at jitter (<= 2s).
  let stableDressEndsAt = incoming.dress_ends_at;
  if (
    typeof existing.dress_ends_at === 'string' &&
    existing.dress_ends_at &&
    typeof incoming.dress_ends_at === 'string' &&
    incoming.dress_ends_at
  ) {
    const existingMs = Date.parse(existing.dress_ends_at);
    const incomingMs = Date.parse(incoming.dress_ends_at);
    if (
      Number.isFinite(existingMs) &&
      Number.isFinite(incomingMs) &&
      Math.abs(existingMs - incomingMs) <= DRESS_ANCHOR_JITTER_MS
    ) {
      stableDressEndsAt = existing.dress_ends_at;
    }
  }

  return {
    ...incoming,
    started_at: existing.started_at,
    arrive_at: existing.arrive_at,
    ...(stableDressEndsAt !== undefined ? { dress_ends_at: stableDressEndsAt } : {}),
  };
}

/**
 * Pure store transit merge used by `appStore.ts` (`syncTransitsFromCharacters`, `refreshWorld`,
 * `loadBootstrap`, `moveUserToRoom`).
 *
 * Guarantees (P1-08 / T12 / T30):
 * - Whenever `pollStartEpoch` is provided and `lastWsEpochByChar[cid] > pollStartEpoch`,
 *   the current store state for `cid` is unconditionally preserved — a stale HTTP poll
 *   carrying old walk A, expired walk A, or `null` can NEVER overwrite or delete newer WS state!
 * - Tombstoned `walk_id`s and lower `transit_seq` snapshots are ignored without touching newer walks.
 * - An expired incoming transit with a DIFFERENT `walk_id` never deletes a newer active walk.
 */
export function mergeCharacterTransits(
  prev: Record<string, CharacterTransit>,
  chars: ReadonlyArray<CharacterTransitSyncLike>,
  opts: MergeCharacterTransitsOptions,
): Record<string, CharacterTransit> {
  const nowMs = resolveEffectiveNowMs(opts.nowMs);
  const tombstones = opts.tombstones ?? {};
  const lastWsEpochByChar = opts.lastWsEpochByChar ?? {};
  const lastTransitSeqByChar = opts.lastTransitSeqByChar ?? {};
  const pollStartEpoch =
    typeof opts.pollStartEpoch === 'number' && Number.isFinite(opts.pollStartEpoch)
      ? opts.pollStartEpoch
      : undefined;

  const next: Record<string, CharacterTransit> = {};
  let changed = false;

  for (const [charId, transit] of Object.entries(prev)) {
    if (
      opts.isExpired(transit, nowMs) ||
      isWalkIdTombstoned(tombstones, transit.walk_id, nowMs)
    ) {
      changed = true;
      continue;
    }
    next[charId] = transit;
  }

  for (const item of chars) {
    if (!item || typeof item !== 'object') continue;
    const charId =
      typeof item.character_id === 'string' && item.character_id.trim()
        ? item.character_id.trim()
        : typeof item.id === 'string' && item.id.trim()
          ? item.id.trim()
          : '';
    if (!charId) continue;

    // P1-08 (T30): If a WS mutation occurred for this character after the HTTP poll started,
    // keep the authoritative store transit (or cleared state) untouched.
    if (
      pollStartEpoch !== undefined &&
      (lastWsEpochByChar[charId] ?? 0) > pollStartEpoch
    ) {
      continue;
    }

    const incoming = item.transit;
    const existing = next[charId];
    const maxKnownSeq = lastTransitSeqByChar[charId];

    if (incoming) {
      if (isTransitInstanceRetired(opts.retiredInstanceIds, incoming.transit_instance_id)) {
        continue;
      }
      if (isWalkIdTombstoned(tombstones, incoming.walk_id, nowMs)) {
        if (existing && (!existing.walk_id || existing.walk_id === incoming.walk_id)) {
          delete next[charId];
          changed = true;
        }
        continue;
      }

      const incomingSeq =
        typeof incoming.transit_seq === 'number' && Number.isFinite(incoming.transit_seq)
          ? incoming.transit_seq
          : undefined;
      if (
        incomingSeq !== undefined &&
        maxKnownSeq !== undefined &&
        incomingSeq < maxKnownSeq
      ) {
        continue;
      }

      if (!opts.isExpired(incoming, nowMs)) {
        const stabilized = stabilizeCharacterTransitAnchor(existing, incoming, nowMs, opts.isExpired);
        if (!isSameCharacterTransit(existing, stabilized)) {
          next[charId] = stabilized;
          changed = true;
        }
      } else {
        opts.onDroppedExpired?.(charId, incoming);
        // Only clear existing if it refers to the same expired walk_id (never let expired A wipe active B).
        if (existing && (!existing.walk_id || !incoming.walk_id || existing.walk_id === incoming.walk_id)) {
          delete next[charId];
          changed = true;
        }
      }
    } else if (charId in next) {
      delete next[charId];
      changed = true;
    }
  }

  return changed ? next : prev;
}
