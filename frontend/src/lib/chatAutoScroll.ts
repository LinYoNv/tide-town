/**
 * Pure, DOM-free state predicates and transitions for ChatRoomPage auto-scroll
 * stabilization.
 *
 * Solves initial-entry mid-list stalls caused by asynchronous height growth
 * after first paint (e.g., `content-visibility: auto` items resolving from
 * `contain-intrinsic-size`, lazy `<img>` attachments decoding, `AudioBubble`
 * layout shifts, or deferred gift cards) without ever fighting user-initiated
 * upward scrolling, older-history prepends, or `?highlight_msg=` jumps.
 */

export const DEFAULT_NEAR_BOTTOM_THRESHOLD_PX = 96;
export const INITIAL_PIN_IDLE_TIMEOUT_MS = 1800;
export const INITIAL_PIN_MAX_DURATION_MS = 6000;
export const USER_SCROLL_INTENT_WINDOW_MS = 400;
export const PROGRAMMATIC_AUTO_SCROLL_GRACE_MS = 180;
export const PROGRAMMATIC_SMOOTH_SCROLL_GRACE_MS = 900;
export const SCROLL_UP_EPSILON_PX = 2;
export const TOUCH_SCROLL_UP_THRESHOLD_PX = 6;
export const SNAP_BOTTOM_EPSILON_PX = 1;

export interface ArmInitialBottomPinParams {
  hasHighlightMsg: boolean;
  messageCount: number;
}

export interface DisarmPinOnScrollParams {
  prevScrollTop: number;
  nextScrollTop: number;
  distanceFromBottom: number;
  isProgrammaticScroll: boolean;
  userIntentActive: boolean;
  thresholdPx?: number;
}

export interface SnapOnContentGrowthParams {
  pinActive: boolean;
  isNearBottom: boolean;
  loadingOlderHistory: boolean;
  hasHighlightMsg: boolean;
}

export interface ProgrammaticScrollGuard {
  mode: 'auto' | 'smooth';
  targetTop: number;
  untilMs: number;
}

export interface ProgrammaticScrollCheckParams {
  guard: ProgrammaticScrollGuard | null;
  nowMs: number;
  prevScrollTop: number;
  nextScrollTop: number;
}

export interface ResolveScrollEventParams {
  scrollHeight: number;
  scrollTop: number;
  clientHeight: number;
  prevScrollTop: number;
  prevScrollHeight: number;
  prevClientHeight: number;
  pinActive: boolean;
  wasNearBottom: boolean;
  isProgrammaticScroll: boolean;
  userIntentActive: boolean;
  loadingOlderHistory: boolean;
  hasHighlightMsg: boolean;
  thresholdPx?: number;
}

export interface ScrollEventResolution {
  distanceFromBottom: number;
  nextPinActive: boolean;
  nextIsNearBottom: boolean;
  showScrollBottomBtn: boolean;
  shouldSnapBack: boolean;
}

export interface PinTimeoutDelayParams {
  startedAtMs: number;
  nowMs: number;
  idleTimeoutMs?: number;
  maxDurationMs?: number;
}

export interface UpwardScrollKeyParams {
  key: string;
  shiftKey?: boolean;
  isEditableTarget?: boolean;
}

function normalizeThreshold(thresholdPx: number | undefined): number {
  return typeof thresholdPx === 'number' && Number.isFinite(thresholdPx)
    ? Math.max(0, thresholdPx)
    : DEFAULT_NEAR_BOTTOM_THRESHOLD_PX;
}

/**
 * Computes non-negative pixel distance between the bottom of the viewport and
 * the bottom of the scrollable content, clamping overscroll bounce safely.
 */
export function computeDistanceFromBottom(
  scrollHeight: number,
  scrollTop: number,
  clientHeight: number,
): number {
  if (
    !Number.isFinite(scrollHeight) ||
    !Number.isFinite(scrollTop) ||
    !Number.isFinite(clientHeight)
  ) {
    return 0;
  }
  const safeScrollHeight = Math.max(0, scrollHeight);
  const safeClientHeight = Math.max(0, clientHeight);
  const maxScrollTop = Math.max(0, safeScrollHeight - safeClientHeight);
  if (maxScrollTop <= 0) {
    return 0;
  }
  const clampedScrollTop = Math.min(Math.max(0, scrollTop), maxScrollTop);
  return Math.max(0, maxScrollTop - clampedScrollTop);
}

/**
 * Returns true when the scroll viewport is within `thresholdPx` of the bottom
 * (or when the content does not overflow the viewport).
 */
export function isWithinBottomThreshold(
  scrollHeight: number,
  scrollTop: number,
  clientHeight: number,
  thresholdPx: number = DEFAULT_NEAR_BOTTOM_THRESHOLD_PX,
): boolean {
  const safeThreshold = normalizeThreshold(thresholdPx);
  return computeDistanceFromBottom(scrollHeight, scrollTop, clientHeight) <= safeThreshold;
}

/**
 * Decides whether entering a chat channel should arm the initial bottom-pin
 * stabilization lock.
 *
 * Strictly disabled when jumping to a `?highlight_msg=` anchor or when the
 * channel has no messages yet (so empty-room cards remain anchored at the top).
 */
export function shouldArmInitialBottomPin({
  hasHighlightMsg,
  messageCount,
}: ArmInitialBottomPinParams): boolean {
  if (hasHighlightMsg) {
    return false;
  }
  return Number.isFinite(messageCount) && messageCount > 0;
}

/**
 * Decides whether a `scroll` event during the initial bottom-pin window should
 * disarm the pin.
 *
 * Only disarms on genuine user-initiated upward scrolling beyond the bottom
 * threshold — never on programmatic snaps, `scrollHeight` growth (images /
 * `content-visibility: auto`), browser `overflow-anchor` shifts without user
 * intent, downward scrolling, or rubber-band bounce at the bottom.
 */
export function shouldDisarmPinOnScroll({
  prevScrollTop,
  nextScrollTop,
  distanceFromBottom,
  isProgrammaticScroll,
  userIntentActive,
  thresholdPx = DEFAULT_NEAR_BOTTOM_THRESHOLD_PX,
}: DisarmPinOnScrollParams): boolean {
  if (isProgrammaticScroll || !userIntentActive) {
    return false;
  }
  if (
    !Number.isFinite(prevScrollTop) ||
    !Number.isFinite(nextScrollTop) ||
    !Number.isFinite(distanceFromBottom)
  ) {
    return false;
  }
  const safeThreshold = normalizeThreshold(thresholdPx);
  const movedUpward = nextScrollTop < prevScrollTop - SCROLL_UP_EPSILON_PX;
  if (!movedUpward) {
    return false;
  }
  return distanceFromBottom > safeThreshold;
}

/**
 * Decides whether async content height growth (ResizeObserver / lazy `<img>`
 * load / voice bubble expansion) should immediately snap the viewport to bottom.
 *
 * Never snaps while loading/anchoring older history (prepend) or while a
 * `?highlight_msg=` jump is active.
 */
export function shouldSnapToBottomOnContentGrowth({
  pinActive,
  isNearBottom,
  loadingOlderHistory,
  hasHighlightMsg,
}: SnapOnContentGrowthParams): boolean {
  if (loadingOlderHistory || hasHighlightMsg) {
    return false;
  }
  return pinActive || isNearBottom;
}

/**
 * Determines whether the current scroll event still belongs to a recent
 * programmatic scroll (`auto` instant snap or `smooth` animated scroll).
 */
export function isProgrammaticScrollActive({
  guard,
  nowMs,
  prevScrollTop,
  nextScrollTop,
}: ProgrammaticScrollCheckParams): boolean {
  if (!guard || !Number.isFinite(nowMs) || nowMs > guard.untilMs) {
    return false;
  }
  if (!Number.isFinite(nextScrollTop) || !Number.isFinite(guard.targetTop)) {
    return false;
  }
  if (guard.mode === 'auto') {
    return Math.abs(nextScrollTop - guard.targetTop) <= SCROLL_UP_EPSILON_PX;
  }
  if (!Number.isFinite(prevScrollTop)) {
    return true;
  }
  const scrollingDownTowardTarget = guard.targetTop >= prevScrollTop;
  if (scrollingDownTowardTarget) {
    return nextScrollTop >= prevScrollTop - SCROLL_UP_EPSILON_PX;
  }
  return nextScrollTop <= prevScrollTop + SCROLL_UP_EPSILON_PX;
}

/**
 * Pure state-transition resolver for `onScroll` events on the chat list.
 * Prevents async `scrollHeight` expansion or viewport shrinkage from falsely
 * poisoning `isNearBottom` or flashing the "回到最新" button while still
 * immediately yielding to any genuine upward user scroll.
 */
export function resolveScrollEventState({
  scrollHeight,
  scrollTop,
  clientHeight,
  prevScrollTop,
  prevScrollHeight,
  prevClientHeight,
  pinActive,
  wasNearBottom,
  isProgrammaticScroll,
  userIntentActive,
  loadingOlderHistory,
  hasHighlightMsg,
  thresholdPx = DEFAULT_NEAR_BOTTOM_THRESHOLD_PX,
}: ResolveScrollEventParams): ScrollEventResolution {
  const safeThreshold = normalizeThreshold(thresholdPx);
  const distanceFromBottom = computeDistanceFromBottom(scrollHeight, scrollTop, clientHeight);
  const near = distanceFromBottom <= safeThreshold;

  if (pinActive) {
    const disarmed = shouldDisarmPinOnScroll({
      prevScrollTop,
      nextScrollTop: scrollTop,
      distanceFromBottom,
      isProgrammaticScroll,
      userIntentActive,
      thresholdPx: safeThreshold,
    });
    if (disarmed) {
      return {
        distanceFromBottom,
        nextPinActive: false,
        nextIsNearBottom: near,
        showScrollBottomBtn: !near,
        shouldSnapBack: false,
      };
    }
    return {
      distanceFromBottom,
      nextPinActive: true,
      nextIsNearBottom: true,
      showScrollBottomBtn: false,
      shouldSnapBack:
        distanceFromBottom > SNAP_BOTTOM_EPSILON_PX &&
        shouldSnapToBottomOnContentGrowth({
          pinActive: true,
          isNearBottom: true,
          loadingOlderHistory,
          hasHighlightMsg,
        }),
    };
  }

  if (isProgrammaticScroll) {
    const nextIsNearBottom = near || wasNearBottom;
    return {
      distanceFromBottom,
      nextPinActive: false,
      nextIsNearBottom,
      showScrollBottomBtn: !nextIsNearBottom,
      shouldSnapBack: false,
    };
  }

  const contentOrViewportShifted =
    (Number.isFinite(prevScrollHeight) &&
      Number.isFinite(scrollHeight) &&
      scrollHeight > prevScrollHeight + SNAP_BOTTOM_EPSILON_PX) ||
    (Number.isFinite(prevClientHeight) &&
      Number.isFinite(clientHeight) &&
      prevClientHeight > 0 &&
      clientHeight < prevClientHeight - SNAP_BOTTOM_EPSILON_PX);
  const movedUpward =
    Number.isFinite(prevScrollTop) &&
    Number.isFinite(scrollTop) &&
    scrollTop < prevScrollTop - SCROLL_UP_EPSILON_PX;

  const passiveGrowthDrift =
    !near &&
    wasNearBottom &&
    !userIntentActive &&
    !movedUpward &&
    contentOrViewportShifted &&
    shouldSnapToBottomOnContentGrowth({
      pinActive: false,
      isNearBottom: true,
      loadingOlderHistory,
      hasHighlightMsg,
    });

  if (passiveGrowthDrift) {
    return {
      distanceFromBottom,
      nextPinActive: false,
      nextIsNearBottom: true,
      showScrollBottomBtn: false,
      shouldSnapBack: true,
    };
  }

  return {
    distanceFromBottom,
    nextPinActive: false,
    nextIsNearBottom: near,
    showScrollBottomBtn: !near,
    shouldSnapBack: false,
  };
}

/**
 * Computes the next idle timeout delay (ms) for the initial bottom pin while
 * guaranteeing a hard upper bound (`maxDurationMs`) from pin activation.
 */
export function computeNextPinTimeoutDelayMs({
  startedAtMs,
  nowMs,
  idleTimeoutMs = INITIAL_PIN_IDLE_TIMEOUT_MS,
  maxDurationMs = INITIAL_PIN_MAX_DURATION_MS,
}: PinTimeoutDelayParams): number {
  const safeIdle =
    Number.isFinite(idleTimeoutMs) && idleTimeoutMs > 0
      ? idleTimeoutMs
      : INITIAL_PIN_IDLE_TIMEOUT_MS;
  const safeMax =
    Number.isFinite(maxDurationMs) && maxDurationMs > 0
      ? maxDurationMs
      : INITIAL_PIN_MAX_DURATION_MS;
  if (!Number.isFinite(startedAtMs) || !Number.isFinite(nowMs)) {
    return safeIdle;
  }
  const elapsed = Math.max(0, nowMs - startedAtMs);
  const remaining = Math.max(0, safeMax - elapsed);
  return Math.min(safeIdle, remaining);
}

/**
 * Identifies keyboard navigation keys that intentionally scroll upward through
 * chat history, ignoring keys pressed inside editable form controls.
 */
export function isUpwardScrollKeyEvent({
  key,
  shiftKey = false,
  isEditableTarget = false,
}: UpwardScrollKeyParams): boolean {
  if (isEditableTarget) {
    return false;
  }
  return key === 'PageUp' || key === 'Home' || key === 'ArrowUp' || (key === ' ' && shiftKey);
}
