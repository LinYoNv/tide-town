import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_NEAR_BOTTOM_THRESHOLD_PX,
  INITIAL_PIN_IDLE_TIMEOUT_MS,
  INITIAL_PIN_MAX_DURATION_MS,
  computeDistanceFromBottom,
  computeNextPinTimeoutDelayMs,
  isProgrammaticScrollActive,
  isUpwardScrollKeyEvent,
  isWithinBottomThreshold,
  resolveScrollEventState,
  shouldArmInitialBottomPin,
  shouldDisarmPinOnScroll,
  shouldSnapToBottomOnContentGrowth,
} from './chatAutoScroll.ts';

test('computeDistanceFromBottom and isWithinBottomThreshold handle exact boundaries, short lists, and overscroll', () => {
  assert.equal(DEFAULT_NEAR_BOTTOM_THRESHOLD_PX, 96);

  // Exact bottom
  assert.equal(computeDistanceFromBottom(2000, 1400, 600), 0);
  assert.equal(isWithinBottomThreshold(2000, 1400, 600), true);

  // Exact threshold boundary (96px -> true, 96.5px -> false)
  assert.equal(computeDistanceFromBottom(2000, 1304, 600), 96);
  assert.equal(isWithinBottomThreshold(2000, 1304, 600, 96), true);
  assert.equal(isWithinBottomThreshold(2000, 1303.5, 600, 96), false);

  // Custom threshold
  assert.equal(isWithinBottomThreshold(2000, 1360, 600, 40), true);
  assert.equal(isWithinBottomThreshold(2000, 1359, 600, 40), false);

  // Short list that does not overflow viewport
  assert.equal(computeDistanceFromBottom(320, 0, 600), 0);
  assert.equal(isWithinBottomThreshold(320, 0, 600), true);
  assert.equal(isWithinBottomThreshold(600, 0, 600), true);

  // iOS / macOS rubber-band overscroll past bottom or above top
  assert.equal(computeDistanceFromBottom(2000, 1440, 600), 0);
  assert.equal(isWithinBottomThreshold(2000, 1440, 600), true);
  assert.equal(computeDistanceFromBottom(2000, -30, 600), 1400);
  assert.equal(isWithinBottomThreshold(2000, -30, 600), false);

  // Non-finite defensive inputs never throw or return NaN
  assert.equal(computeDistanceFromBottom(Number.NaN, 100, 600), 0);
  assert.equal(isWithinBottomThreshold(2000, 1350, 600, Number.NaN), true);
});

test('shouldArmInitialBottomPin arms only when messages exist and ?highlight_msg= is absent', () => {
  // Normal room / DM / group entry with messages -> armed
  assert.equal(shouldArmInitialBottomPin({ hasHighlightMsg: false, messageCount: 1 }), true);
  assert.equal(shouldArmInitialBottomPin({ hasHighlightMsg: false, messageCount: 50 }), true);

  // ?highlight_msg= anchor jump -> strictly forbidden even with many messages
  assert.equal(shouldArmInitialBottomPin({ hasHighlightMsg: true, messageCount: 50 }), false);
  assert.equal(shouldArmInitialBottomPin({ hasHighlightMsg: true, messageCount: 1 }), false);

  // Empty room / invalid count -> not armed (preserves empty-room storybook card at top)
  assert.equal(shouldArmInitialBottomPin({ hasHighlightMsg: false, messageCount: 0 }), false);
  assert.equal(shouldArmInitialBottomPin({ hasHighlightMsg: false, messageCount: -1 }), false);
  assert.equal(
    shouldArmInitialBottomPin({ hasHighlightMsg: false, messageCount: Number.NaN }),
    false,
  );
});

test('shouldDisarmPinOnScroll disarms ONLY on active user upward scroll beyond threshold', () => {
  // Positive: user actively scrolls up past threshold
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1400,
      nextScrollTop: 1200,
      distanceFromBottom: 200,
      isProgrammaticScroll: false,
      userIntentActive: true,
      thresholdPx: 96,
    }),
    true,
  );

  // Negative: scrollHeight grew (+300px from lazy image / content-visibility) while scrollTop stayed put
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1400,
      nextScrollTop: 1400,
      distanceFromBottom: 300,
      isProgrammaticScroll: false,
      userIntentActive: false,
      thresholdPx: 96,
    }),
    false,
  );

  // Negative: scrollHeight grew while user happened to tap/click a bubble (userIntentActive true, but scrollTop did not decrease)
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1400,
      nextScrollTop: 1400,
      distanceFromBottom: 300,
      isProgrammaticScroll: false,
      userIntentActive: true,
      thresholdPx: 96,
    }),
    false,
  );

  // Negative: browser overflow-anchor shifted scrollTop upward without user intent while content below grew
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1400,
      nextScrollTop: 1340,
      distanceFromBottom: 240,
      isProgrammaticScroll: false,
      userIntentActive: false,
      thresholdPx: 96,
    }),
    false,
  );

  // Negative: programmatic scroll never disarms pin
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1400,
      nextScrollTop: 1100,
      distanceFromBottom: 300,
      isProgrammaticScroll: true,
      userIntentActive: true,
      thresholdPx: 96,
    }),
    false,
  );

  // Negative: user scrolls downward toward latest messages
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1100,
      nextScrollTop: 1250,
      distanceFromBottom: 150,
      isProgrammaticScroll: false,
      userIntentActive: true,
      thresholdPx: 96,
    }),
    false,
  );

  // Negative: bottom rubber-band bounce back (nextScrollTop < prevScrollTop, but distanceFromBottom === 0 <= threshold)
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1425,
      nextScrollTop: 1400,
      distanceFromBottom: 0,
      isProgrammaticScroll: false,
      userIntentActive: true,
      thresholdPx: 96,
    }),
    false,
  );

  // Negative: sub-pixel / micro jitter (<= 2px) does not disarm even if distanceFromBottom > threshold
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1400,
      nextScrollTop: 1398.5,
      distanceFromBottom: 200,
      isProgrammaticScroll: false,
      userIntentActive: true,
      thresholdPx: 96,
    }),
    false,
  );

  // Exact boundary on distanceFromBottom (<= threshold does not disarm, > threshold disarms)
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1400,
      nextScrollTop: 1304,
      distanceFromBottom: 96,
      isProgrammaticScroll: false,
      userIntentActive: true,
      thresholdPx: 96,
    }),
    false,
  );
  assert.equal(
    shouldDisarmPinOnScroll({
      prevScrollTop: 1400,
      nextScrollTop: 1303,
      distanceFromBottom: 97,
      isProgrammaticScroll: false,
      userIntentActive: true,
      thresholdPx: 96,
    }),
    true,
  );
});

test('shouldSnapToBottomOnContentGrowth enforces complete truth table across pin, nearBottom, olderHistory, and highlightMsg', () => {
  // Initial entry pin active -> snaps even if isNearBottom temporarily dropped due to sudden height jump
  assert.equal(
    shouldSnapToBottomOnContentGrowth({
      pinActive: true,
      isNearBottom: false,
      loadingOlderHistory: false,
      hasHighlightMsg: false,
    }),
    true,
  );

  // Steady state near bottom -> snaps on late image / voice bubble height growth
  assert.equal(
    shouldSnapToBottomOnContentGrowth({
      pinActive: false,
      isNearBottom: true,
      loadingOlderHistory: false,
      hasHighlightMsg: false,
    }),
    true,
  );

  // User scrolled up reading history -> must NOT snap to bottom
  assert.equal(
    shouldSnapToBottomOnContentGrowth({
      pinActive: false,
      isNearBottom: false,
      loadingOlderHistory: false,
      hasHighlightMsg: false,
    }),
    false,
  );

  // Loading older history (prepend) -> strictly NEVER snaps, even if pinActive or isNearBottom were true
  assert.equal(
    shouldSnapToBottomOnContentGrowth({
      pinActive: true,
      isNearBottom: true,
      loadingOlderHistory: true,
      hasHighlightMsg: false,
    }),
    false,
  );
  assert.equal(
    shouldSnapToBottomOnContentGrowth({
      pinActive: false,
      isNearBottom: true,
      loadingOlderHistory: true,
      hasHighlightMsg: false,
    }),
    false,
  );

  // ?highlight_msg= jump active -> strictly NEVER snaps, even if pinActive or isNearBottom were true
  assert.equal(
    shouldSnapToBottomOnContentGrowth({
      pinActive: true,
      isNearBottom: true,
      loadingOlderHistory: false,
      hasHighlightMsg: true,
    }),
    false,
  );
  assert.equal(
    shouldSnapToBottomOnContentGrowth({
      pinActive: false,
      isNearBottom: true,
      loadingOlderHistory: false,
      hasHighlightMsg: true,
    }),
    false,
  );
});

test('resolveScrollEventState simulates end-to-end initial entry, async image growth, user upward scroll, and prepend', () => {
  // 1. Initial entry: pinned at bottom (scrollHeight=2000, clientHeight=600, scrollTop=1400).
  //    Lazy image + content-visibility expand scrollHeight to 2480 (+480px); scroll event fires with unchanged scrollTop.
  const duringInitialGrowth = resolveScrollEventState({
    scrollHeight: 2480,
    scrollTop: 1400,
    clientHeight: 600,
    prevScrollTop: 1400,
    prevScrollHeight: 2000,
    prevClientHeight: 600,
    pinActive: true,
    wasNearBottom: true,
    isProgrammaticScroll: false,
    userIntentActive: false,
    loadingOlderHistory: false,
    hasHighlightMsg: false,
  });
  assert.equal(duringInitialGrowth.nextPinActive, true);
  assert.equal(duringInitialGrowth.nextIsNearBottom, true);
  assert.equal(duringInitialGrowth.showScrollBottomBtn, false);
  assert.equal(duringInitialGrowth.shouldSnapBack, true);

  // 2. During initial pin, user actively scrolls UP to read history -> disarms immediately, shows button, no snap-back
  const userUpDuringPin = resolveScrollEventState({
    scrollHeight: 2480,
    scrollTop: 1500,
    clientHeight: 600,
    prevScrollTop: 1880,
    prevScrollHeight: 2480,
    prevClientHeight: 600,
    pinActive: true,
    wasNearBottom: true,
    isProgrammaticScroll: false,
    userIntentActive: true,
    loadingOlderHistory: false,
    hasHighlightMsg: false,
  });
  assert.equal(userUpDuringPin.nextPinActive, false);
  assert.equal(userUpDuringPin.nextIsNearBottom, false);
  assert.equal(userUpDuringPin.showScrollBottomBtn, true);
  assert.equal(userUpDuringPin.shouldSnapBack, false);

  // 3. Steady state (pin already handed off): user is at bottom, late image grows height (+240px) without user scroll
  const steadyLateImageGrowth = resolveScrollEventState({
    scrollHeight: 2720,
    scrollTop: 1880,
    clientHeight: 600,
    prevScrollTop: 1880,
    prevScrollHeight: 2480,
    prevClientHeight: 600,
    pinActive: false,
    wasNearBottom: true,
    isProgrammaticScroll: false,
    userIntentActive: false,
    loadingOlderHistory: false,
    hasHighlightMsg: false,
  });
  assert.equal(steadyLateImageGrowth.nextIsNearBottom, true);
  assert.equal(steadyLateImageGrowth.showScrollBottomBtn, false);
  assert.equal(steadyLateImageGrowth.shouldSnapBack, true);

  // 4. Steady state: user scrolls up directly (even without prior wheel/touch intent, e.g. external scrollTop change)
  const steadyDirectUpScroll = resolveScrollEventState({
    scrollHeight: 2720,
    scrollTop: 1200,
    clientHeight: 600,
    prevScrollTop: 2120,
    prevScrollHeight: 2720,
    prevClientHeight: 600,
    pinActive: false,
    wasNearBottom: true,
    isProgrammaticScroll: false,
    userIntentActive: false,
    loadingOlderHistory: false,
    hasHighlightMsg: false,
  });
  assert.equal(steadyDirectUpScroll.nextIsNearBottom, false);
  assert.equal(steadyDirectUpScroll.showScrollBottomBtn, true);
  assert.equal(steadyDirectUpScroll.shouldSnapBack, false);

  // 5. Older history prepend grows scrollHeight while loadingOlderHistory=true -> MUST NOT snap back
  const olderPrepend = resolveScrollEventState({
    scrollHeight: 5200,
    scrollTop: 2480,
    clientHeight: 600,
    prevScrollTop: 0,
    prevScrollHeight: 2720,
    prevClientHeight: 600,
    pinActive: false,
    wasNearBottom: true,
    isProgrammaticScroll: false,
    userIntentActive: false,
    loadingOlderHistory: true,
    hasHighlightMsg: false,
  });
  assert.equal(olderPrepend.shouldSnapBack, false);
  assert.equal(olderPrepend.nextIsNearBottom, false);
  assert.equal(olderPrepend.showScrollBottomBtn, true);

  // 6. Programmatic smooth scroll toward bottom (clicking "回到最新") does not flicker button back on mid-flight
  const smoothScrollMidFlight = resolveScrollEventState({
    scrollHeight: 2720,
    scrollTop: 1450,
    clientHeight: 600,
    prevScrollTop: 1200,
    prevScrollHeight: 2720,
    prevClientHeight: 600,
    pinActive: false,
    wasNearBottom: true,
    isProgrammaticScroll: true,
    userIntentActive: false,
    loadingOlderHistory: false,
    hasHighlightMsg: false,
  });
  assert.equal(smoothScrollMidFlight.nextIsNearBottom, true);
  assert.equal(smoothScrollMidFlight.showScrollBottomBtn, false);
  assert.equal(smoothScrollMidFlight.shouldSnapBack, false);
});

test('isProgrammaticScrollActive distinguishes auto snap, smooth scroll, expiry, and user interruption', () => {
  // Auto snap matches landed targetTop within epsilon
  assert.equal(
    isProgrammaticScrollActive({
      guard: { mode: 'auto', targetTop: 1400, untilMs: 1180 },
      nowMs: 1050,
      prevScrollTop: 1400,
      nextScrollTop: 1400.5,
    }),
    true,
  );
  // Auto snap does NOT match if user dragged scrollbar far away before timeout
  assert.equal(
    isProgrammaticScrollActive({
      guard: { mode: 'auto', targetTop: 1400, untilMs: 1180 },
      nowMs: 1050,
      prevScrollTop: 1400,
      nextScrollTop: 1100,
    }),
    false,
  );
  // Expired guard is inactive
  assert.equal(
    isProgrammaticScrollActive({
      guard: { mode: 'auto', targetTop: 1400, untilMs: 1180 },
      nowMs: 1181,
      prevScrollTop: 1400,
      nextScrollTop: 1400,
    }),
    false,
  );

  // Smooth scroll downward toward bottom stays active while moving down, immediately yields on upward interruption
  assert.equal(
    isProgrammaticScrollActive({
      guard: { mode: 'smooth', targetTop: 2000, untilMs: 1900 },
      nowMs: 1200,
      prevScrollTop: 600,
      nextScrollTop: 950,
    }),
    true,
  );
  assert.equal(
    isProgrammaticScrollActive({
      guard: { mode: 'smooth', targetTop: 2000, untilMs: 1900 },
      nowMs: 1200,
      prevScrollTop: 950,
      nextScrollTop: 900,
    }),
    false,
  );

  // Smooth scroll upward (highlight jump to older message) stays active while moving up
  assert.equal(
    isProgrammaticScrollActive({
      guard: { mode: 'smooth', targetTop: 300, untilMs: 1900 },
      nowMs: 1200,
      prevScrollTop: 1500,
      nextScrollTop: 900,
    }),
    true,
  );
});

test('computeNextPinTimeoutDelayMs refreshes idle window while enforcing hard upper bound', () => {
  assert.equal(INITIAL_PIN_IDLE_TIMEOUT_MS, 1800);
  assert.equal(INITIAL_PIN_MAX_DURATION_MS, 6000);

  // Just started -> full idle timeout
  assert.equal(computeNextPinTimeoutDelayMs({ startedAtMs: 1000, nowMs: 1000 }), 1800);

  // 1200ms elapsed -> remaining max is 4800ms > 1800ms -> still 1800ms
  assert.equal(computeNextPinTimeoutDelayMs({ startedAtMs: 1000, nowMs: 2200 }), 1800);

  // 5000ms elapsed -> remaining max is 1000ms < 1800ms -> clamped to 1000ms
  assert.equal(computeNextPinTimeoutDelayMs({ startedAtMs: 1000, nowMs: 6000 }), 1000);

  // Past max duration -> 0ms (immediate handoff)
  assert.equal(computeNextPinTimeoutDelayMs({ startedAtMs: 1000, nowMs: 7500 }), 0);
});

test('isUpwardScrollKeyEvent detects history-scroll keys and ignores editable inputs', () => {
  assert.equal(isUpwardScrollKeyEvent({ key: 'PageUp' }), true);
  assert.equal(isUpwardScrollKeyEvent({ key: 'Home' }), true);
  assert.equal(isUpwardScrollKeyEvent({ key: 'ArrowUp' }), true);
  assert.equal(isUpwardScrollKeyEvent({ key: ' ', shiftKey: true }), true);

  assert.equal(isUpwardScrollKeyEvent({ key: ' ', shiftKey: false }), false);
  assert.equal(isUpwardScrollKeyEvent({ key: 'ArrowDown' }), false);
  assert.equal(isUpwardScrollKeyEvent({ key: 'PageDown' }), false);
  assert.equal(isUpwardScrollKeyEvent({ key: 'ArrowUp', isEditableTarget: true }), false);
  assert.equal(isUpwardScrollKeyEvent({ key: 'PageUp', isEditableTarget: true }), false);
});
