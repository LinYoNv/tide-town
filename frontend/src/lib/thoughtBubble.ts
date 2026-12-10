export type ThoughtBubbleKind = 'walking' | 'asleep' | 'mood' | 'drowsy' | 'activity';
export type ThoughtBubbleScope = 'l1' | 'l2';
export type ThoughtBubbleVertical = 'top' | 'bottom';
export type ThoughtBubbleHorizontal = 'start' | 'center' | 'end';

export interface ThoughtBubblePlacement {
  vertical: ThoughtBubbleVertical;
  horizontal: ThoughtBubbleHorizontal;
}

export interface ThoughtBubbleTransitInput {
  to_place_id?: string | null;
  to_place_name?: string | null;
  to_room_id?: string | null;
  to_room_name?: string | null;
  arrive_at?: string | null;
  remaining_ms?: number | null;
}

export interface ThoughtBubbleCharacterInput {
  id: string;
  name: string;
  activity_text?: string | null;
  sleep_state?: string | null;
  mood_whisper?: string | null;
  transit?: ThoughtBubbleTransitInput | null;
  enabled?: boolean;
}

export interface SelectThoughtBubbleOptions {
  scope?: ThoughtBubbleScope;
  /** Maximum Unicode code points for displayed text (default: 14) */
  maxChars?: number;
  /** Reference timestamp in ms for transit expiry calculation (default: Date.now()) */
  nowMs?: number;
  /** Optional grace period in ms after arrive_at before treating transit as expired (default: 0) */
  transitGraceMs?: number;
}

export interface ThoughtBubbleItem {
  charId: string;
  charName: string;
  kind: ThoughtBubbleKind;
  /** Display text truncated to fit bubble width */
  text: string;
  /** Untruncated text suitable for host title / aria-label */
  fullText: string;
}

export interface RepresentativeBubbleResult {
  /** Highest-priority bubble (shown first, and statically under prefers-reduced-motion) */
  primary: ThoughtBubbleItem | null;
  /** Priority-ordered candidate list for smooth rotation when multiple characters share a space */
  items: ThoughtBubbleItem[];
}

const DEFAULT_MAX_CHARS = 14;
const ASLEEP_PREFIX = 'zZ ';
const ASLEEP_FALLBACK = '安睡中';
const DROWSY_FALLBACK = '有点困了…';

const BUBBLE_KIND_RANK: Record<ThoughtBubbleKind, number> = {
  walking: 0,
  mood: 1,
  asleep: 2,
  drowsy: 3,
  activity: 4,
};

function normalizeSingleLine(raw: string | null | undefined): string {
  if (typeof raw !== 'string') return '';
  return raw.replace(/\s+/g, ' ').trim();
}

/**
 * Truncate text by Unicode code points (`Array.from`) so surrogate-pair emoji
 * are never split into broken half-surrogates. Appends `…` when truncated.
 */
export function truncateByGrapheme(text: string, maxChars: number): string {
  const normalized = normalizeSingleLine(text);
  if (!normalized || maxChars <= 0) return '';
  const limit = Math.floor(maxChars);
  if (limit <= 0) return '';

  const units = Array.from(normalized);
  if (units.length <= limit) return normalized;
  if (limit === 1) return '…';

  const head = units.slice(0, limit - 1).join('').trimEnd();
  return head ? `${head}…` : '…';
}

function getActiveTransitRemainingMs(
  transit: ThoughtBubbleTransitInput | null | undefined,
  nowMs: number,
  graceMs: number,
): number | null {
  if (!transit) return null;

  const arriveAt = typeof transit.arrive_at === 'string' ? transit.arrive_at.trim() : '';
  if (arriveAt) {
    const arriveMs = Date.parse(arriveAt);
    if (!Number.isFinite(arriveMs)) return null;
    const rawRemaining = arriveMs - nowMs;
    if (graceMs > 0) {
      if (nowMs - arriveMs > graceMs) return null;
      return Math.max(0, rawRemaining);
    }
    return rawRemaining > 0 ? rawRemaining : null;
  }

  if (typeof transit.remaining_ms === 'number' && Number.isFinite(transit.remaining_ms)) {
    return transit.remaining_ms > 0 ? transit.remaining_ms : null;
  }

  return null;
}

function formatWalkingText(
  scope: ThoughtBubbleScope,
  targetName: string,
  remainingSec: number,
  maxChars: number,
): { text: string; fullText: string } {
  const prefix = scope === 'l1' ? '走向 ' : '去往 ';
  const suffix = ` · ${remainingSec}s`;
  const cleanTarget = targetName || (scope === 'l1' ? '前方' : '隔壁');
  const fullText = `${prefix}${cleanTarget}${suffix}`;

  // Preserve the countdown suffix while truncating overly long custom destination names.
  const effectiveLimit = Math.max(10, Math.floor(maxChars));
  if (Array.from(fullText).length <= effectiveLimit) {
    return { text: fullText, fullText };
  }
  const targetBudget = Math.max(
    3,
    effectiveLimit - Array.from(prefix).length - Array.from(suffix).length,
  );
  return {
    text: `${prefix}${truncateByGrapheme(cleanTarget, targetBudget)}${suffix}`,
    fullText,
  };
}

/**
 * Select a single character's thought bubble using a strict 5-tier priority
 * (strictly zero numeric emotion scores):
 *   1. Active unexpired transit -> `walking`
 *   2. `sleep_state === 'asleep'` -> `asleep`
 *   3. Awake / drowsy with non-empty `mood_whisper` -> `mood`
 *   4. Awake with non-empty `activity_text`, or `sleep_state === 'drowsy'` fallback -> `activity` | `drowsy`
 *   5. Empty -> `null` (render nothing)
 */
export function selectThoughtBubble(
  char: ThoughtBubbleCharacterInput | null | undefined,
  opts: SelectThoughtBubbleOptions = {},
): ThoughtBubbleItem | null {
  if (!char || char.enabled === false) return null;

  const scope: ThoughtBubbleScope = opts.scope ?? 'l2';
  const maxChars = opts.maxChars ?? DEFAULT_MAX_CHARS;
  const nowMs = opts.nowMs ?? Date.now();
  const graceMs = Math.max(0, opts.transitGraceMs ?? 0);
  const charName = normalizeSingleLine(char.name);

  // 1. Active transit (walking)
  const remainingMs = getActiveTransitRemainingMs(char.transit, nowMs, graceMs);
  if (remainingMs !== null && char.transit) {
    const sec = Math.max(1, Math.ceil(remainingMs / 1000));
    const dest =
      scope === 'l1'
        ? normalizeSingleLine(char.transit.to_place_name) ||
          normalizeSingleLine(char.transit.to_place_id)
        : normalizeSingleLine(char.transit.to_room_name) ||
          normalizeSingleLine(char.transit.to_room_id);
    const { text, fullText } = formatWalkingText(scope, dest, sec, maxChars);
    return {
      charId: char.id,
      charName,
      kind: 'walking',
      text,
      fullText,
    };
  }

  const sleepState = normalizeSingleLine(char.sleep_state).toLowerCase();
  const activity = normalizeSingleLine(char.activity_text);
  const moodWhisper = normalizeSingleLine(char.mood_whisper);

  // 2. Asleep
  if (sleepState === 'asleep') {
    const cleanActivity = activity.replace(/^zZ\s+/i, '').trim();
    const rawBody = cleanActivity || ASLEEP_FALLBACK;
    const fullText = `${ASLEEP_PREFIX}${rawBody}`;
    const bodyBudget = Math.max(2, Math.floor(maxChars) - ASLEEP_PREFIX.length);
    const truncatedBody = truncateByGrapheme(rawBody, bodyBudget);
    return {
      charId: char.id,
      charName,
      kind: 'asleep',
      text: `${ASLEEP_PREFIX}${truncatedBody}`,
      fullText,
    };
  }

  // 3. Awake (including drowsy) with poetic mood whisper
  if (moodWhisper) {
    return {
      charId: char.id,
      charName,
      kind: 'mood',
      text: truncateByGrapheme(moodWhisper, maxChars),
      fullText: moodWhisper,
    };
  }

  // 4. Activity text or drowsy fallback
  if (sleepState === 'drowsy') {
    const rawText = activity || DROWSY_FALLBACK;
    return {
      charId: char.id,
      charName,
      kind: 'drowsy',
      text: truncateByGrapheme(rawText, maxChars),
      fullText: rawText,
    };
  }

  if (activity) {
    return {
      charId: char.id,
      charName,
      kind: 'activity',
      text: truncateByGrapheme(activity, maxChars),
      fullText: activity,
    };
  }

  // 5. All empty -> do not render placeholder copy
  return null;
}

/**
 * Pick representative bubble candidates for a room (L2) or building (L1).
 * - Orders candidates by `walking > mood > asleep > drowsy > activity` (stable on ties).
 * - Single occupant: returns text without character name prefix.
 * - Multiple occupants (>= 2 present): prefixes each candidate with `${name}：`
 *   so rotating bubbles remain unambiguous with zero horizontal overlap.
 */
export function pickRepresentativeBubble(
  chars: readonly ThoughtBubbleCharacterInput[],
  opts: SelectThoughtBubbleOptions = {},
): RepresentativeBubbleResult {
  const activeChars = chars.filter((ch) => Boolean(ch) && ch.enabled !== false);
  if (activeChars.length === 0) {
    return { primary: null, items: [] };
  }

  const maxChars = opts.maxChars ?? DEFAULT_MAX_CHARS;
  const needsPrefix = activeChars.length >= 2;
  const candidates: Array<{ item: ThoughtBubbleItem; order: number }> = [];

  activeChars.forEach((ch, index) => {
    const rawName = normalizeSingleLine(ch.name);
    if (!needsPrefix || !rawName) {
      const bubble = selectThoughtBubble(ch, opts);
      if (bubble) {
        candidates.push({ item: bubble, order: index });
      }
      return;
    }

    const nameLimit = maxChars <= 10 ? 4 : 6;
    const displayName = truncateByGrapheme(rawName, nameLimit);
    const prefix = `${displayName}：`;
    const prefixLen = Array.from(prefix).length;
    const bodyBudget = Math.max(4, Math.floor(maxChars) - prefixLen);

    const base = selectThoughtBubble(ch, { ...opts, maxChars: bodyBudget });
    if (!base) return;

    candidates.push({
      order: index,
      item: {
        ...base,
        text: `${prefix}${base.text}`,
        fullText: `${rawName}：${base.fullText}`,
      },
    });
  });

  if (candidates.length === 0) {
    return { primary: null, items: [] };
  }

  candidates.sort((a, b) => {
    const rankDiff = BUBBLE_KIND_RANK[a.item.kind] - BUBBLE_KIND_RANK[b.item.kind];
    return rankDiff !== 0 ? rankDiff : a.order - b.order;
  });

  const items = candidates.map((entry) => entry.item);
  return {
    primary: items[0] ?? null,
    items,
  };
}

/**
 * Deterministic edge-aware placement to prevent overflow:hidden clipping
 * on top, left, and right edges of L1 town map and L2 floorplan canvases.
 */
export function computeBubblePlacement(
  xPercent: number,
  yPercent: number,
  scope: ThoughtBubbleScope,
): ThoughtBubblePlacement {
  const safeX = Number.isFinite(xPercent) ? xPercent : 50;
  const safeY = Number.isFinite(yPercent) ? yPercent : 50;
  const topFlipThreshold = scope === 'l1' ? 26 : 32;

  const vertical: ThoughtBubbleVertical = safeY <= topFlipThreshold ? 'bottom' : 'top';
  const horizontal: ThoughtBubbleHorizontal =
    safeX <= 24 ? 'start' : safeX >= 76 ? 'end' : 'center';

  return { vertical, horizontal };
}
