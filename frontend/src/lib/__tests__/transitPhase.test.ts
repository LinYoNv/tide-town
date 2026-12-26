import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import {
  DEFAULT_DRESS_LABEL,
  ENDED_WALK_TOMBSTONE_TTL_MS,
  computeTransitEtaSec,
  formatFloorplanDressingBubble,
  formatIncomingTransitActivityText,
  formatIncomingTransitPillHint,
  formatIncomingTransitSummary,
  formatIncomingTransitsBannerText,
  formatIncomingTransitsHeadline,
  formatMixedPhaseTransitSummary,
  formatTransitBannerNotice,
  formatTransitHeadingVerb,
  formatTransitHeadline,
  formatTransitRemainingLabel,
  getNextDressingEndMs,
  getTransitArrivalRemainingSec,
  getTransitDressLabel,
  getTransitDressRemainingSec,
  getTransitDressShortLabel,
  isSameCharacterTransit,
  isTransitDressing,
  isTransitInstanceRetired,
  isWalkIdTombstoned,
  mergeCharacterTransits,
  parseTransitPhaseFields,
  pruneEndedWalkTombstones,
  recordEndedWalkTombstone,
  retireTransitInstanceIdSet,
  runEpochScopedFetch,
  stabilizeCharacterTransitAnchor,
  type EpochScopedFetchState,
} from '../transitPhase.ts';
import type { CharacterTransit, WorldSummary } from '../types';

function makeTransit(overrides: Partial<CharacterTransit> = {}): CharacterTransit {
  return {
    walk_id: 'walk_1',
    character_id: 'char_a',
    character_name: '林汐',
    from_room_id: 'home_bedroom',
    from_room_name: '卧室',
    from_place_id: 'home',
    from_place_name: '温馨小家',
    from_floor_id: '2f',
    to_room_id: 'home_living',
    to_room_name: '客厅',
    to_place_id: 'home',
    to_place_name: '温馨小家',
    to_floor_id: '1f',
    started_at: '2026-06-01T10:00:00.000Z',
    arrive_at: '2026-06-01T10:00:25.000Z',
    duration_ms: 25_000,
    hops: 1,
    waypoints: [
      {
        scope: 'floor',
        place_id: 'home',
        floor_id: '2f',
        from_x: 30,
        from_y: 40,
        to_x: 30,
        to_y: 40,
        t_start: 0,
        t_end: 0.4,
      },
      {
        scope: 'floor',
        place_id: 'home',
        floor_id: '1f',
        from_x: 30,
        from_y: 40,
        to_x: 70,
        to_y: 60,
        t_start: 0.4,
        t_end: 1,
      },
    ],
    ...overrides,
  };
}

function sampleProgressAndX(transit: CharacterTransit, nowMs: number): { progress: number; x: number } {
  const startedMs = Date.parse(transit.started_at);
  const arriveMs = Date.parse(transit.arrive_at);
  const durationMs =
    Number.isFinite(transit.duration_ms) && transit.duration_ms > 0
      ? transit.duration_ms
      : Math.max(1, arriveMs - startedMs);
  const progress = Math.max(0, Math.min(1, (nowMs - startedMs) / durationMs));
  let seg = transit.waypoints.find((s) => s.t_start <= progress && progress <= s.t_end);
  if (!seg) {
    seg =
      progress <= transit.waypoints[0].t_start
        ? transit.waypoints[0]
        : transit.waypoints[transit.waypoints.length - 1];
  }
  const span = seg.t_end - seg.t_start;
  const localT = span > 1e-9 ? Math.max(0, Math.min(1, (progress - seg.t_start) / span)) : 1;
  return {
    progress,
    x: seg.from_x + (seg.to_x - seg.from_x) * localT,
  };
}

test('isTransitDressing respects phase and dress_ends_at expiry boundary', () => {
  const dressEndsAt = '2026-06-01T10:00:10.000Z';
  const endsMs = Date.parse(dressEndsAt);
  const transit = makeTransit({
    phase: 'dressing',
    dress_ends_at: dressEndsAt,
    dress_remaining_ms: 10_000,
  });

  // 1ms before expiry -> dressing
  assert.equal(isTransitDressing(transit, endsMs - 1), true);
  // Exact expiry boundary -> no longer dressing even if snapshot still carries dress_remaining_ms > 0
  assert.equal(isTransitDressing(transit, endsMs), false);
  assert.equal(isTransitDressing(transit, endsMs + 500), false);

  // Non-dressing / legacy / nullish inputs
  assert.equal(isTransitDressing(null, endsMs - 5_000), false);
  assert.equal(isTransitDressing(undefined, endsMs - 5_000), false);
  assert.equal(isTransitDressing(makeTransit(), endsMs - 5_000), false);
  assert.equal(
    isTransitDressing(makeTransit({ phase: 'walking', dress_ends_at: dressEndsAt }), endsMs - 5_000),
    false,
  );
  // Missing deadline and missing dress_remaining_ms -> strictly false (P2-01 single contract)
  assert.equal(
    isTransitDressing({ phase: 'dressing', arrive_at: '2026-06-01T10:00:25.000Z' }, endsMs - 5_000),
    false,
  );
});

test('isTransitDressing falls back to dress_remaining_ms when un-normalized dress_ends_at is absent', () => {
  const nowMs = Date.parse('2026-06-01T10:00:05.000Z');
  assert.equal(
    isTransitDressing({ phase: 'dressing', dress_ends_at: null, dress_remaining_ms: 4_000 }, nowMs),
    true,
  );
  assert.equal(
    isTransitDressing(
      { phase: 'dressing', dress_ends_at: 'not-a-timestamp', dress_remaining_ms: 1 },
      nowMs,
    ),
    true,
  );
  assert.equal(
    isTransitDressing({ phase: 'dressing', dress_ends_at: null, dress_remaining_ms: 0 }, nowMs),
    false,
  );
  assert.equal(isTransitDressing({ phase: 'dressing' }, nowMs), false);
});

test('T13: parseTransitPhaseFields synthesizes absolute dress_ends_at from relative-only dress_remaining_ms so UI switches automatically without follow-up WS', () => {
  const t0 = Date.parse('2026-06-01T10:00:00.000Z');
  const parsed = parseTransitPhaseFields(
    {
      phase: 'dressing',
      dress_remaining_ms: 8_000,
      dress_label: '正在整理衣衫',
    },
    {
      effectiveNowMs: t0,
      localStartMs: t0,
      rawStartMs: t0,
      serverNowMs: Number.NaN,
      anchorMode: 'raw_timestamps',
    },
  );

  // Absolute deadline synthesized once at normalization time
  assert.equal(parsed.dress_ends_at, '2026-06-01T10:00:08.000Z');
  assert.equal(isTransitDressing(parsed, t0 + 3_000), true);
  // One-shot timer scheduler receives the synthesized deadline
  assert.equal(getNextDressingEndMs([parsed], t0 + 3_000), t0 + 8_000);
  // After 8s elapse with ZERO follow-up WS events, flips cleanly to walking
  assert.equal(isTransitDressing(parsed, t0 + 8_000), false);
  assert.equal(isTransitDressing(parsed, t0 + 15_000), false);
  assert.equal(getNextDressingEndMs([parsed], t0 + 8_000), null);

  // Same behavior when dress_ends_at is explicitly null alongside positive dress_remaining_ms
  const parsedNullEnds = parseTransitPhaseFields(
    {
      phase: 'dressing',
      dress_ends_at: null,
      dress_remaining_ms: 5_000,
    },
    {
      effectiveNowMs: t0,
      localStartMs: t0,
      rawStartMs: t0,
      serverNowMs: Number.NaN,
      anchorMode: 'raw_timestamps',
    },
  );
  assert.equal(parsedNullEnds.dress_ends_at, '2026-06-01T10:00:05.000Z');
  assert.equal(isTransitDressing(parsedNullEnds, t0 + 5_000), false);
});

test('getTransitDressLabel and getTransitDressShortLabel format built-in and custom labels', () => {
  assert.equal(getTransitDressLabel(null), DEFAULT_DRESS_LABEL);
  assert.equal(getTransitDressLabel({ dress_label: '   ' }), DEFAULT_DRESS_LABEL);
  assert.equal(getTransitDressLabel({ dress_label: '' }, '正在换衣'), '正在换衣');
  assert.equal(getTransitDressLabel({ dress_label: '  正在换外出装  ' }), '正在换外出装');

  assert.equal(getTransitDressShortLabel({ dress_label: '正在整理衣衫' }), '整理衣衫中');
  assert.equal(getTransitDressShortLabel({ dress_label: '正在穿好衣服' }), '穿衣中');
  assert.equal(getTransitDressShortLabel({ dress_label: '正在换外出装' }), '换装中');
  assert.equal(getTransitDressShortLabel({ dress_label: '正在系围巾' }), '系围巾中');
  assert.equal(getTransitDressShortLabel({ dress_label: '整理发型中' }), '整理发型中');
  assert.equal(getTransitDressShortLabel(undefined), '整理衣衫中');
});

test('formatTransitHeadline, formatTransitBannerNotice, and computeTransitEtaSec switch seamlessly between dressing and walking', () => {
  const dressEndsAt = '2026-06-01T10:00:10.000Z';
  const transit = makeTransit({
    phase: 'dressing',
    dress_ends_at: dressEndsAt,
    dress_label: '正在换外出装',
    arrive_at: '2026-06-01T10:00:25.000Z',
  });

  const beforeEnd = Date.parse('2026-06-01T10:00:04.200Z');
  assert.equal(computeTransitEtaSec(transit, beforeEnd), 21);
  assert.equal(
    formatTransitHeadline(transit, '街角咖啡馆', beforeEnd),
    '正在换外出装，稍后前往 街角咖啡馆',
  );
  assert.equal(
    formatTransitBannerNotice('林汐', transit, '街角咖啡馆', beforeEnd),
    '林汐 正在换外出装，稍后前往 街角咖啡馆（约 21 秒）…',
  );

  // Once dress_ends_at elapses, seamlessly falls back to walking headline without waiting for WS
  const afterEnd = Date.parse('2026-06-01T10:00:12.000Z');
  assert.equal(formatTransitHeadline(transit, '街角咖啡馆', afterEnd), '正走向 街角咖啡馆');
  assert.equal(
    formatTransitBannerNotice('林汐', transit, '街角咖啡馆', afterEnd),
    '林汐 正走向 街角咖啡馆（约 13 秒）…',
  );

  // Default label fallback when dress_label is missing
  assert.equal(
    formatTransitHeadline({ phase: 'dressing', dress_ends_at: dressEndsAt }, '客厅', beforeEnd),
    '正在整理衣衫，稍后前往 客厅',
  );
});

test('formatTransitRemainingLabel formats dressing + total arrival countdowns cleanly', () => {
  const nowMs = Date.parse('2026-06-01T10:00:02.000Z');
  const dressingTransit = makeTransit({
    phase: 'dressing',
    dress_ends_at: '2026-06-01T10:00:10.000Z', // 8s
    arrive_at: '2026-06-01T10:00:25.000Z', // 23s
  });

  assert.equal(getTransitDressRemainingSec(dressingTransit, nowMs), 8);
  assert.equal(getTransitArrivalRemainingSec(dressingTransit, nowMs), 23);
  assert.equal(
    formatTransitRemainingLabel(dressingTransit, nowMs),
    '整理约 8 秒 · 总计约 23 秒',
  );

  const afterDressMs = Date.parse('2026-06-01T10:00:19.400Z');
  assert.equal(getTransitDressRemainingSec(dressingTransit, afterDressMs), null);
  assert.equal(formatTransitRemainingLabel(dressingTransit, afterDressMs), '约 6 秒');

  const almostDoneMs = Date.parse('2026-06-01T10:00:24.800Z');
  assert.equal(formatTransitRemainingLabel(dressingTransit, almostDoneMs), '约 1 秒');

  assert.equal(formatTransitRemainingLabel({ phase: 'walking' }, nowMs), '');
});

test('formatFloorplanDressingBubble, formatIncomingTransitSummary, and chat incoming helpers stay consistent', () => {
  const nowMs = Date.parse('2026-06-01T10:00:02.000Z');
  const dressingA = makeTransit({
    character_id: 'char_a',
    character_name: '林汐',
    phase: 'dressing',
    dress_ends_at: '2026-06-01T10:00:10.000Z',
    dress_label: '正在换外出装',
    arrive_at: '2026-06-01T10:00:25.000Z',
  });
  const walkingB = makeTransit({
    walk_id: 'walk_2',
    character_id: 'char_b',
    character_name: '苏晚',
    phase: 'walking',
    dress_ends_at: null,
    arrive_at: '2026-06-01T10:00:18.000Z',
  });

  const bubble = formatFloorplanDressingBubble(dressingA, '客厅', nowMs, 12);
  assert.ok(bubble);
  assert.equal(bubble.text, '换装中 · 8s');
  assert.ok(bubble.fullText.includes('正在换外出装，稍后前往 客厅'));
  assert.equal(formatFloorplanDressingBubble(walkingB, '客厅', nowMs, 12), null);

  // Portal incoming summaries
  const walkingSummary = formatIncomingTransitSummary([{ name: '苏晚', transit: walkingB }], nowMs);
  assert.equal(walkingSummary.shortAriaLabel, '有人正走来');
  assert.equal(walkingSummary.title, '有人正走来：苏晚');

  const dressingSummary = formatIncomingTransitSummary([{ name: '林汐', transit: dressingA }], nowMs);
  assert.equal(dressingSummary.title, '林汐 正在换外出装，稍后走来');

  const mixedPortalSummary = formatIncomingTransitSummary(
    [
      { name: '苏晚', transit: walkingB },
      { name: '林汐', transit: dressingA },
    ],
    nowMs,
  );
  assert.equal(mixedPortalSummary.title, '有人正走来：苏晚；林汐 正在换外出装，稍后走来');

  // Unified chat-room helpers (P2-01 single source)
  assert.equal(
    formatIncomingTransitActivityText(dressingA, nowMs),
    '正在换外出装，稍后走过来（约 23 秒）',
  );
  assert.equal(formatIncomingTransitActivityText(walkingB, nowMs), '正在走过来（还剩 16 秒）');
  assert.equal(formatIncomingTransitPillHint(dressingA, nowMs), '正在换外出装 · 23s');
  assert.equal(formatIncomingTransitPillHint(walkingB, nowMs), '正在走来 · 16s');
  assert.equal(
    formatIncomingTransitsHeadline([walkingB, dressingA], undefined, nowMs),
    '苏晚 正在走过来，林汐 正在换外出装',
  );
  assert.equal(
    formatIncomingTransitsBannerText([walkingB, dressingA], undefined, nowMs),
    '苏晚 正在走过来，林汐 正在换外出装（最早约 16 秒到达），直接发消息她们会立刻过来～',
  );
});

test('P2-05: formatMixedPhaseTransitSummary groups dressing vs walking characters accurately and clarifies earliest ETA', () => {
  const nowMs = Date.parse('2026-06-01T10:00:02.000Z');
  const charMap = new Map([
    ['char_a', { name: '林汐' }],
    ['char_b', { name: '苏晚' }],
    ['char_c', { name: '米娅' }],
  ]);

  const dressingA = makeTransit({
    walk_id: 'w_a',
    character_id: 'char_a',
    character_name: '林汐',
    phase: 'dressing',
    dress_ends_at: '2026-06-01T10:00:12.000Z',
    dress_label: '正在换外出装',
    arrive_at: '2026-06-01T10:00:26.000Z', // 24s
  });
  const walkingB = makeTransit({
    walk_id: 'w_b',
    character_id: 'char_b',
    character_name: '苏晚',
    phase: 'walking',
    dress_ends_at: null,
    arrive_at: '2026-06-01T10:00:10.000Z', // 8s
  });
  const dressingC = makeTransit({
    walk_id: 'w_c',
    character_id: 'char_c',
    character_name: '米娅',
    phase: 'dressing',
    dress_ends_at: '2026-06-01T10:00:09.000Z',
    dress_label: '正在整理衣衫',
    arrive_at: '2026-06-01T10:00:20.000Z', // 18s
  });

  // Mixed A (dressing) + B (walking): NEVER describes A as walking!
  const mixed = formatMixedPhaseTransitSummary([dressingA, walkingB], '客厅', charMap, nowMs, {
    walkingVerb: '正赶往',
    isUserRoom: true,
    otherCount: 1,
  });
  assert.equal(mixed.hasDressing, true);
  assert.equal(mixed.hasWalking, true);
  assert.equal(mixed.minEtaSec, 8);
  assert.equal(
    mixed.headline,
    '林汐 正在换外出装，苏晚 正赶往 客厅（你所在房间），另有 1 位在路上',
  );
  assert.equal(mixed.etaText, '（最早约 8 秒后到达）');

  // Mixed with multiple dressers carrying distinct labels + walker
  const mixedThree = formatMixedPhaseTransitSummary(
    [dressingA, dressingC, walkingB],
    '客厅',
    charMap,
    nowMs,
  );
  assert.equal(mixedThree.headline, '林汐（换装中）、米娅（整理衣衫中），苏晚 正在赶往 客厅');
  assert.equal(mixedThree.etaText, '（最早约 8 秒后到达）');

  // All dressing (single)
  const singleDress = formatMixedPhaseTransitSummary([dressingA], '咖啡馆', charMap, nowMs);
  assert.equal(singleDress.headline, '林汐 正在换外出装，稍后赶往 咖啡馆');
  assert.equal(singleDress.etaText, '（约 24 秒后到达）');

  // All walking (single)
  const singleWalk = formatMixedPhaseTransitSummary([walkingB], '客厅', charMap, nowMs);
  assert.equal(singleWalk.headline, '苏晚 正在赶往 客厅');
  assert.equal(singleWalk.etaText, '（约 8 秒后到达）');

  // formatTransitHeadingVerb never claims everyone is walking on mixed input
  assert.equal(
    formatTransitHeadingVerb([dressingA, walkingB], '客厅', nowMs, '正在赶往'),
    '部分整理中、其余正在赶往 客厅',
  );
});

test('parseTransitPhaseFields parses timeline_revision, transit_seq, owner_token, clock skew, legacy payloads, and ignores invalid values', () => {
  const clientNowMs = Date.parse('2026-06-01T10:01:00.000Z');
  const serverNowMs = Date.parse('2026-06-01T10:00:00.000Z');
  const rawStartMs = Date.parse('2026-06-01T10:00:00.000Z');

  const parsedFull = parseTransitPhaseFields(
    {
      phase: 'dressing',
      dress_duration_ms: 10_000,
      dress_ends_at: '2026-06-01T10:00:10.000Z',
      dress_remaining_ms: 9_500,
      dress_reason: 'disheveled',
      dress_label: ' 正在整理衣衫 ',
      walk_duration_ms: 15_000,
      timeline_revision: 2,
      transit_seq: 7,
      owner_token: ' own_abc123 ',
      transit_instance_id: ' inst_9a8b7c6d ',
    },
    {
      effectiveNowMs: clientNowMs,
      localStartMs: clientNowMs,
      rawStartMs,
      serverNowMs,
      anchorMode: 'remaining_ms',
    },
  );
  assert.deepEqual(parsedFull, {
    phase: 'dressing',
    dress_duration_ms: 10_000,
    dress_ends_at: new Date(clientNowMs + 9_500).toISOString(),
    dress_remaining_ms: 9_500,
    dress_reason: 'disheveled',
    dress_label: '正在整理衣衫',
    walk_duration_ms: 15_000,
    timeline_revision: 2,
    transit_seq: 7,
    owner_token: 'own_abc123',
    transit_instance_id: 'inst_9a8b7c6d',
  });

  // Legacy payload without any phase fields returns empty object
  assert.deepEqual(
    parseTransitPhaseFields(
      { walk_id: 'old_walk', hops: 2 },
      {
        effectiveNowMs: clientNowMs,
        localStartMs: clientNowMs,
        rawStartMs,
        serverNowMs: Number.NaN,
        anchorMode: 'raw_timestamps',
      },
    ),
    {},
  );

  // Invalid values safely ignored
  assert.deepEqual(
    parseTransitPhaseFields(
      {
        phase: 'teleporting',
        dress_duration_ms: -100,
        dress_remaining_ms: 'NaN',
        dress_ends_at: 'invalid-date',
        dress_reason: '   ',
        dress_label: 42,
        walk_duration_ms: Number.POSITIVE_INFINITY,
        timeline_revision: 0,
        transit_seq: -3,
        owner_token: '   ',
      },
      {
        effectiveNowMs: clientNowMs,
        localStartMs: clientNowMs,
        rawStartMs,
        serverNowMs: Number.NaN,
        anchorMode: 'raw_timestamps',
      },
    ),
    {},
  );
});

test('T08-FE: fast-summon acceleration on same walk_id adopts new timeline without teleporting progress to 1.0', () => {
  const isExpired = (t: CharacterTransit, ts: number) => ts - Date.parse(t.arrive_at) > 5_000;
  // Walk started at t=0s: 10s dressing + 5s walking (total 15s), x from 0 -> 100
  const baseMs = Date.parse('2026-06-01T10:00:00.000Z');
  const original = makeTransit({
    walk_id: 'walk_accel',
    started_at: new Date(baseMs).toISOString(),
    arrive_at: new Date(baseMs + 15_000).toISOString(),
    duration_ms: 15_000,
    phase: 'walking',
    dress_duration_ms: 10_000,
    dress_ends_at: new Date(baseMs + 10_000).toISOString(),
    walk_duration_ms: 5_000,
    timeline_revision: 1,
    waypoints: [
      {
        scope: 'floor',
        place_id: 'home',
        floor_id: '1f',
        from_x: 0,
        from_y: 50,
        to_x: 0,
        to_y: 50,
        t_start: 0,
        t_end: 10 / 15,
      },
      {
        scope: 'floor',
        place_id: 'home',
        floor_id: '1f',
        from_x: 0,
        from_y: 50,
        to_x: 100,
        to_y: 50,
        t_start: 10 / 15,
        t_end: 1,
      },
    ],
  });

  // At t=12s (40% of 5s walk -> x=40), backend fast-summon shortens remaining walk to 1.2s
  const accelAtMs = baseMs + 12_000;
  const beforePos = sampleProgressAndX(original, accelAtMs);
  assert.ok(Math.abs(beforePos.x - 40) < 0.05);

  const accelerated = makeTransit({
    walk_id: 'walk_accel',
    started_at: new Date(accelAtMs).toISOString(),
    arrive_at: new Date(accelAtMs + 1_200).toISOString(),
    duration_ms: 1_200,
    phase: 'walking',
    dress_duration_ms: 0,
    dress_ends_at: null,
    walk_duration_ms: 1_200,
    timeline_revision: 2,
    waypoints: [
      {
        scope: 'floor',
        place_id: 'home',
        floor_id: '1f',
        from_x: 40,
        from_y: 50,
        to_x: 100,
        to_y: 50,
        t_start: 0,
        t_end: 1,
      },
    ],
  });

  const stabilized = stabilizeCharacterTransitAnchor(original, accelerated, accelAtMs, isExpired);
  // Must adopt new accelerated timeline completely (NOT keep old started_at=0s)
  assert.equal(stabilized.started_at, accelerated.started_at);
  assert.equal(stabilized.arrive_at, accelerated.arrive_at);
  assert.equal(stabilized.duration_ms, 1_200);
  assert.equal(stabilized.timeline_revision, 2);
  assert.equal(isSameCharacterTransit(original, stabilized), false);

  // Instantaneous position at t=12s stays smoothly at x=40 (progress=0), NOT jumping to 1.0/100!
  const afterPos = sampleProgressAndX(stabilized, accelAtMs);
  assert.equal(afterPos.progress, 0);
  assert.equal(afterPos.x, 40);

  // Halfway through remaining 1.2s (t=12.6s) -> progress=0.5, x=70
  const midPos = sampleProgressAndX(stabilized, accelAtMs + 600);
  assert.equal(midPos.progress, 0.5);
  assert.equal(midPos.x, 70);

  // Also works if backend omitted timeline_revision (fallback via duration_ms shortening)
  const acceleratedNoRev = { ...accelerated, timeline_revision: undefined };
  const originalNoRev = { ...original, timeline_revision: undefined };
  const stabilizedNoRev = stabilizeCharacterTransitAnchor(
    originalNoRev,
    acceleratedNoRev,
    accelAtMs,
    isExpired,
  );
  assert.equal(stabilizedNoRev.started_at, acceleratedNoRev.started_at);
  assert.equal(sampleProgressAndX(stabilizedNoRev, accelAtMs).progress, 0);

  // Stale older timeline_revision (rev=1) arriving after rev=2 is rejected whole
  const staleRev1 = stabilizeCharacterTransitAnchor(stabilized, original, accelAtMs + 200, isExpired);
  assert.equal(staleRev1, stabilized);
});

test('T11: delayed dressing poll arriving after local dress_ends_at deadline must NOT regress UI back into dressing', () => {
  const isExpired = (t: CharacterTransit, ts: number) => ts - Date.parse(t.arrive_at) > 5_000;
  const baseMs = Date.parse('2026-06-01T10:00:00.000Z');
  const existingDressing = makeTransit({
    walk_id: 'walk_t11',
    started_at: new Date(baseMs).toISOString(),
    arrive_at: new Date(baseMs + 25_000).toISOString(),
    duration_ms: 25_000,
    phase: 'dressing',
    dress_ends_at: new Date(baseMs + 10_000).toISOString(), // expired at t=10s
    dress_remaining_ms: 10_000,
    dress_label: '正在整理衣衫',
  });

  // At t=11s, local clock has already crossed dress_ends_at -> UI is already in walking!
  const nowMs = baseMs + 11_000;
  assert.equal(isTransitDressing(existingDressing, nowMs), false);

  // Delayed HTTP poll arrives with a stale dressing packet re-normalized to dress_ends_at = t+14s
  const delayedStalePoll = makeTransit({
    walk_id: 'walk_t11',
    started_at: new Date(baseMs + 4_000).toISOString(),
    arrive_at: new Date(baseMs + 29_000).toISOString(),
    duration_ms: 25_000,
    phase: 'dressing',
    dress_ends_at: new Date(baseMs + 14_000).toISOString(),
    dress_remaining_ms: 3_000,
    dress_label: '正在整理衣衫',
  });

  const result = stabilizeCharacterTransitAnchor(existingDressing, delayedStalePoll, nowMs, isExpired);
  // Entire delayed dressing packet rejected -> stays existing, NOT dressing!
  assert.equal(result, existingDressing);
  assert.equal(isTransitDressing(result, nowMs), false);
  assert.equal(isSameCharacterTransit(existingDressing, result), true);

  // Subsequent authoritative walking packet IS accepted cleanly
  const walkingPacket = makeTransit({
    walk_id: 'walk_t11',
    started_at: new Date(baseMs).toISOString(),
    arrive_at: new Date(baseMs + 25_000).toISOString(),
    duration_ms: 25_000,
    phase: 'walking',
    dress_ends_at: new Date(baseMs + 10_000).toISOString(),
    dress_remaining_ms: 0,
    dress_label: '正在整理衣衫',
  });
  const transitioned = stabilizeCharacterTransitAnchor(
    existingDressing,
    walkingPacket,
    nowMs,
    isExpired,
  );
  assert.equal(transitioned.phase, 'walking');
  assert.equal(isSameCharacterTransit(existingDressing, transitioned), false);

  // And after entering explicit walking, stale dressing packet is also rejected whole (no field stitching!)
  const guardedAfterWalk = stabilizeCharacterTransitAnchor(
    transitioned,
    delayedStalePoll,
    nowMs + 100,
    isExpired,
  );
  assert.equal(guardedAfterWalk, transitioned);
});

test('T12 (unit): ended-walk tombstone registry blocks stale walk_id resurrection within TTL and prunes after TTL', () => {
  const t0 = Date.parse('2026-06-01T10:00:00.000Z');
  let tombstones = recordEndedWalkTombstone({}, 'walk_done_1', t0);
  assert.equal(isWalkIdTombstoned(tombstones, 'walk_done_1', t0 + 1_000), true);
  assert.equal(isWalkIdTombstoned(tombstones, 'walk_newer_2', t0 + 1_000), false);
  assert.equal(isWalkIdTombstoned(tombstones, 'walk_done_1', t0 + ENDED_WALK_TOMBSTONE_TTL_MS), true);
  assert.equal(
    isWalkIdTombstoned(tombstones, 'walk_done_1', t0 + ENDED_WALK_TOMBSTONE_TTL_MS + 1),
    false,
  );

  tombstones = pruneEndedWalkTombstones(tombstones, t0 + ENDED_WALK_TOMBSTONE_TTL_MS + 1);
  assert.deepEqual(tombstones, {});
});

test('T30 (unit): cross-walk_id ordering and pollStartEpoch protect newer walk B against stale A, expired A, and null', () => {
  const baseMs = Date.parse('2026-06-01T10:00:00.000Z');
  const nowMs = baseMs + 8_000;
  const isExpired = (t: CharacterTransit, ts: number) => ts - Date.parse(t.arrive_at) > 5_000;

  const walkA = makeTransit({
    walk_id: 'walk_A',
    started_at: new Date(baseMs).toISOString(),
    arrive_at: new Date(baseMs + 25_000).toISOString(),
    transit_seq: 1,
    phase: 'dressing',
    dress_ends_at: new Date(baseMs + 10_000).toISOString(),
  });
  const expiredWalkA = makeTransit({
    walk_id: 'walk_A',
    started_at: new Date(baseMs - 30_000).toISOString(),
    arrive_at: new Date(baseMs - 5_000).toISOString(),
    transit_seq: 1,
    phase: 'walking',
  });
  const walkB = makeTransit({
    walk_id: 'walk_B',
    to_room_id: 'cafe_window',
    to_room_name: '窗边卡座',
    started_at: new Date(baseMs + 5_000).toISOString(),
    arrive_at: new Date(baseMs + 30_000).toISOString(),
    transit_seq: 2,
    phase: 'walking',
  });

  // 1. Direct cross-walk_id anchor check with transit_seq
  assert.equal(stabilizeCharacterTransitAnchor(walkB, walkA, nowMs, isExpired), walkB);
  assert.equal(stabilizeCharacterTransitAnchor(walkA, walkB, nowMs, isExpired), walkB);

  // 2. Cross-walk_id anchor check WITHOUT transit_seq falls back to started_at
  const walkANoSeq = { ...walkA, transit_seq: undefined };
  const walkBNoSeq = { ...walkB, transit_seq: undefined };
  assert.equal(stabilizeCharacterTransitAnchor(walkBNoSeq, walkANoSeq, nowMs, isExpired), walkBNoSeq);
  assert.equal(stabilizeCharacterTransitAnchor(walkANoSeq, walkBNoSeq, nowMs, isExpired), walkBNoSeq);

  // 3. mergeCharacterTransits with pollStartEpoch < lastWsEpochByChar[cid]:
  // delayed poll with old A, expired A, or null MUST NOT overwrite or delete B
  const prev = { char_a: walkB };
  const mergeOpts = {
    lastWsEpochByChar: { char_a: 3 },
    lastTransitSeqByChar: { char_a: 2 },
    pollStartEpoch: 2,
    nowMs,
    isExpired,
  };
  assert.equal(mergeCharacterTransits(prev, [{ id: 'char_a', transit: walkA }], mergeOpts).char_a.walk_id, 'walk_B');
  assert.equal(
    mergeCharacterTransits(prev, [{ id: 'char_a', transit: expiredWalkA }], mergeOpts).char_a.walk_id,
    'walk_B',
  );
  assert.equal(mergeCharacterTransits(prev, [{ id: 'char_a', transit: null }], mergeOpts).char_a.walk_id, 'walk_B');

  // 4. Even without pollStartEpoch, stale walkA and expiredWalkA still cannot overwrite/delete walkB
  const noEpochOpts = { lastTransitSeqByChar: { char_a: 2 }, nowMs, isExpired };
  assert.equal(mergeCharacterTransits(prev, [{ id: 'char_a', transit: walkA }], noEpochOpts).char_a.walk_id, 'walk_B');
  assert.equal(
    mergeCharacterTransits(prev, [{ id: 'char_a', transit: expiredWalkA }], noEpochOpts).char_a.walk_id,
    'walk_B',
  );
});

test('T12 + T30 (real useAppStore): full store pipeline blocks stale polls and old walk_id resurrection across WS and HTTP sync', async () => {
  const frontendRoot = fileURLToPath(new URL('../../../', import.meta.url));
  const server = await createServer({
    root: frontendRoot,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { middlewareMode: true, hmr: false },
  });

  try {
    const { normalizeCharacterTransit } = (await server.ssrLoadModule('/src/lib/api.ts')) as {
      normalizeCharacterTransit: (raw: unknown, nowMs?: number) => CharacterTransit | null;
    };
    const { useAppStore } = (await server.ssrLoadModule('/src/stores/appStore.ts')) as {
      useAppStore: typeof import('../../stores/appStore').useAppStore;
    };

    const nowMs = Date.now();
    const wp = [
      {
        scope: 'floor',
        place_id: 'home',
        floor_id: '1f',
        from_x: 20,
        from_y: 30,
        to_x: 70,
        to_y: 50,
        t_start: 0,
        t_end: 1,
      },
    ];

    const walkA = normalizeCharacterTransit(
      {
        walk_id: 'store_walk_A',
        character_id: 'char_store',
        character_name: '林汐',
        from_room_id: 'r1',
        to_room_id: 'r2',
        started_at: new Date(nowMs - 4_000).toISOString(),
        arrive_at: new Date(nowMs + 20_000).toISOString(),
        duration_ms: 24_000,
        phase: 'dressing',
        dress_ends_at: new Date(nowMs + 6_000).toISOString(),
        dress_label: '正在整理衣衫',
        transit_seq: 1,
        owner_token: 'own_a',
        hops: 1,
        waypoints: wp,
      },
      nowMs,
    );
    assert.ok(walkA);
    assert.equal(walkA.transit_seq, 1);
    assert.equal(walkA.owner_token, 'own_a');

    const walkB = normalizeCharacterTransit(
      {
        walk_id: 'store_walk_B',
        character_id: 'char_store',
        character_name: '林汐',
        from_room_id: 'r1',
        to_room_id: 'r3',
        started_at: new Date(nowMs).toISOString(),
        arrive_at: new Date(nowMs + 18_000).toISOString(),
        duration_ms: 18_000,
        phase: 'walking',
        transit_seq: 2,
        owner_token: 'own_b',
        hops: 1,
        waypoints: wp,
      },
      nowMs,
    );
    assert.ok(walkB);

    const expiredWalkA: CharacterTransit = {
      ...walkA,
      started_at: new Date(nowMs - 40_000).toISOString(),
      arrive_at: new Date(nowMs - 10_000).toISOString(),
    };

    // Reset relevant store slice cleanly
    useAppStore.setState({
      transitsByChar: {},
      endedWalkTombstones: {},
      lastWsTransitEpochByChar: {},
      lastTransitSeqByChar: {},
      characters: [
        {
          id: 'char_store',
          name: '林汐',
          aliases: [],
          avatar_url: null,
          short_bio: '',
          persona_text: '',
          room_id: 'r1',
          room_name: '卧室',
          place_id: 'home',
          place_name: '家',
          activity_text: '',
          same_room_as_user: false,
          enabled: true,
          transit: walkA,
        },
      ],
    });

    const store = useAppStore.getState();

    // --- T30 in real store ---
    // Poll starts BEFORE WS creates walkB
    const pollStartEpochBeforeB = useAppStore.getState().transitMutationEpoch;
    store.setCharacterTransit(walkB);
    assert.equal(useAppStore.getState().transitsByChar['char_store']?.walk_id, 'store_walk_B');

    // Delayed poll returns old walkA -> MUST NOT overwrite walkB
    store.syncTransitsFromCharacters([{ id: 'char_store', transit: walkA }], {
      pollStartEpoch: pollStartEpochBeforeB,
    });
    assert.equal(useAppStore.getState().transitsByChar['char_store']?.walk_id, 'store_walk_B');

    // Delayed poll returns expired walkA -> MUST NOT delete walkB
    store.syncTransitsFromCharacters([{ id: 'char_store', transit: expiredWalkA }], {
      pollStartEpoch: pollStartEpochBeforeB,
    });
    assert.equal(useAppStore.getState().transitsByChar['char_store']?.walk_id, 'store_walk_B');

    // Delayed poll returns null -> MUST NOT delete walkB
    store.syncTransitsFromCharacters([{ id: 'char_store', transit: null }], {
      pollStartEpoch: pollStartEpochBeforeB,
    });
    assert.equal(useAppStore.getState().transitsByChar['char_store']?.walk_id, 'store_walk_B');

    // Late WS packet for older walkA -> MUST NOT overwrite walkB
    store.setCharacterTransit(walkA);
    assert.equal(useAppStore.getState().transitsByChar['char_store']?.walk_id, 'store_walk_B');

    // Late WS walk_cancelled for older walkA (transitSeq=1) -> MUST NOT clear walkB
    store.clearCharacterTransit('char_store', { walkId: 'store_walk_A', transitSeq: 1 });
    assert.equal(useAppStore.getState().transitsByChar['char_store']?.walk_id, 'store_walk_B');
    // Still cleared stale walkA on characters[] snapshot
    assert.equal(useAppStore.getState().characters[0].transit, null);

    // --- T12 in real store ---
    // Poll starts while walkB is active, then WS delivers character.moved for walkB (transitSeq=3)
    const pollStartEpochDuringB = useAppStore.getState().transitMutationEpoch;
    useAppStore.setState((prev) => ({
      characters: prev.characters.map((c) => (c.id === 'char_store' ? { ...c, transit: walkB } : c)),
    }));
    store.clearCharacterTransit('char_store', { walkId: 'store_walk_B', transitSeq: 3 });
    assert.equal(useAppStore.getState().transitsByChar['char_store'], undefined);
    assert.equal(useAppStore.getState().characters[0].transit, null);

    // Delayed poll returning walkB (both with pollStartEpoch and without) MUST NOT resurrect walkB
    store.syncTransitsFromCharacters([{ id: 'char_store', transit: walkB }], {
      pollStartEpoch: pollStartEpochDuringB,
    });
    assert.equal(useAppStore.getState().transitsByChar['char_store'], undefined);
    store.syncTransitsFromCharacters([{ id: 'char_store', transit: walkB }]);
    assert.equal(useAppStore.getState().transitsByChar['char_store'], undefined);

    // Late WS character.walking with stale walkB MUST NOT resurrect
    store.setCharacterTransit(walkB);
    assert.equal(useAppStore.getState().transitsByChar['char_store'], undefined);

    // Brand-new walkC (transit_seq=4) IS accepted cleanly
    const walkC: CharacterTransit = {
      ...walkB,
      walk_id: 'store_walk_C',
      transit_seq: 4,
      owner_token: 'own_c',
      started_at: new Date(nowMs + 1_000).toISOString(),
      arrive_at: new Date(nowMs + 19_000).toISOString(),
    };
    store.setCharacterTransit(walkC);
    assert.equal(useAppStore.getState().transitsByChar['char_store']?.walk_id, 'store_walk_C');

    // --- T44 (real useAppStore.refreshWorld() in-flight across world.switched) ---
    const { api } = (await server.ssrLoadModule('/src/lib/api.ts')) as {
      api: typeof import('../api').api;
    };
    const origGetPlaces = api.getPlaces;
    const origGetCharacters = api.getCharacters;

    const world1: WorldSummary = {
      id: 'world_old',
      name: '旧世界',
      badge_char: '旧',
      subtitle: '',
      genre_style: 'slice_of_life',
      theme_key: 'coastal_warm' as WorldSummary['theme_key'],
      visual_style_prompt: '',
      default_spawn_room_id: 'w1_r1',
      user_bedroom_room_id: 'w1_r1',
      home_place_id: 'p_old',
      is_builtin: true,
      is_active: true,
      sort_order: 1,
    };
    const world2: WorldSummary = {
      id: 'world_new',
      name: '新世界',
      badge_char: '新',
      subtitle: '',
      genre_style: 'slice_of_life',
      theme_key: 'coastal_warm' as WorldSummary['theme_key'],
      visual_style_prompt: '',
      default_spawn_room_id: 'w2_r1',
      user_bedroom_room_id: 'w2_r1',
      home_place_id: 'p_new',
      is_builtin: false,
      is_active: true,
      sort_order: 2,
    };
    const world1Place = {
      id: 'p_old',
      world_id: 'world_old',
      name: '旧家',
      description: '',
      category: 'residential',
      rooms: [{ id: 'w1_r1', place_id: 'p_old', name: '旧卧室', description: '' }],
    };
    const world2Place = {
      id: 'p_new',
      world_id: 'world_new',
      name: '新家',
      description: '',
      category: 'residential',
      rooms: [{ id: 'w2_r1', place_id: 'p_new', name: '新客厅', description: '' }],
    };
    const world1Char = {
      id: 'char_old_world',
      name: '旧居民',
      aliases: [],
      avatar_url: null,
      short_bio: '',
      persona_text: '',
      room_id: 'w1_r1',
      room_name: '旧卧室',
      place_id: 'p_old',
      place_name: '旧家',
      activity_text: '',
      same_room_as_user: true,
      enabled: true,
      transit: { ...walkA, walk_id: 'old_world_walk', character_id: 'char_old_world' },
    };

    let releaseOldPlaces!: (val: { user_room_id: string | null; places: typeof world1Place[] }) => void;
    let releaseOldChars!: (val: typeof world1Char[]) => void;

    try {
      api.getPlaces = () =>
        new Promise((resolve) => {
          releaseOldPlaces = resolve;
        });
      api.getCharacters = () =>
        new Promise((resolve) => {
          releaseOldChars = resolve;
        });

      useAppStore.setState({
        authStatus: 'authenticated',
        activeWorld: world1,
        worlds: [world1, world2],
        places: [world1Place],
        userRoomId: 'w1_r1',
        characters: [],
        transitsByChar: {},
        endedWalkTombstones: {},
        lastWsTransitEpochByChar: {},
        lastTransitSeqByChar: {},
      });

      const epochBeforeSwitch = useAppStore.getState().worldStateEpoch;
      const inflightOldRefresh = useAppStore.getState().refreshWorld({ immediate: true });

      // World switches while World 1 refreshWorld() HTTP requests are still pending
      useAppStore.getState().handleWorldSwitched({ world: world2, userRoomId: 'w2_r1' });
      useAppStore.setState({ places: [world2Place], characters: [] });
      assert.ok(useAppStore.getState().worldStateEpoch > epochBeforeSwitch);

      // Delayed World 1 HTTP response resolves AFTER world switch -> MUST be discarded whole!
      releaseOldPlaces({ user_room_id: 'w1_r1', places: [world1Place] });
      releaseOldChars([world1Char]);
      await inflightOldRefresh;

      const afterStaleWorld1 = useAppStore.getState();
      assert.equal(afterStaleWorld1.activeWorld?.id, 'world_new');
      assert.equal(afterStaleWorld1.userRoomId, 'w2_r1');
      assert.deepEqual(
        afterStaleWorld1.places.map((p) => p.id),
        ['p_new'],
      );
      assert.equal(afterStaleWorld1.characters.length, 0);
      assert.deepEqual(afterStaleWorld1.transitsByChar, {});
    } finally {
      api.getPlaces = origGetPlaces;
      api.getCharacters = origGetCharacters;
    }

    // --- T45 (backend restart new transit_instance_id & reconnect watermark reset) ---
    // 1. High watermark from old backend instance (`seq=5`, `inst_old`) + tombstoned walk_id
    useAppStore.setState({
      transitsByChar: {},
      endedWalkTombstones: { walk_reused: nowMs },
      lastWsTransitEpochByChar: {},
      lastTransitSeqByChar: { char_restart: 5 },
      lastTransitInstanceId: 'inst_old',
    });

    // WS packet from restarted backend (`inst_new`, `transit_seq=1`) MUST be accepted immediately
    const restartedWsWalk = normalizeCharacterTransit(
      {
        walk_id: 'walk_reused',
        character_id: 'char_restart',
        character_name: '林汐',
        from_room_id: 'r1',
        to_room_id: 'r2',
        started_at: new Date(nowMs).toISOString(),
        arrive_at: new Date(nowMs + 15_000).toISOString(),
        duration_ms: 15_000,
        phase: 'walking',
        transit_seq: 1,
        transit_instance_id: 'inst_new',
        hops: 1,
        waypoints: wp,
      },
      nowMs,
    );
    assert.ok(restartedWsWalk);
    assert.equal(restartedWsWalk.transit_instance_id, 'inst_new');
    useAppStore.getState().setCharacterTransit(restartedWsWalk);
    assert.equal(useAppStore.getState().transitsByChar['char_restart']?.walk_id, 'walk_reused');
    assert.equal(useAppStore.getState().lastTransitSeqByChar['char_restart'], 1);
    assert.equal(useAppStore.getState().lastTransitInstanceId, 'inst_new');

    // 2. HTTP sync from another restarted instance (`inst_new_2`, `transit_seq=1`) resets seq watermark too
    useAppStore.setState({
      transitsByChar: {},
      endedWalkTombstones: { walk_http_restart: nowMs },
      lastWsTransitEpochByChar: {},
      lastTransitSeqByChar: { char_restart_http: 9 },
      lastTransitInstanceId: 'inst_new',
    });
    const restartedHttpWalk: CharacterTransit = {
      ...restartedWsWalk,
      walk_id: 'walk_http_restart',
      character_id: 'char_restart_http',
      transit_seq: 1,
      transit_instance_id: 'inst_new_2',
    };
    useAppStore.getState().syncTransitsFromCharacters([
      { id: 'char_restart_http', transit: restartedHttpWalk },
    ]);
    assert.equal(
      useAppStore.getState().transitsByChar['char_restart_http']?.walk_id,
      'walk_http_restart',
    );
    assert.equal(useAppStore.getState().lastTransitSeqByChar['char_restart_http'], 1);
    assert.equal(useAppStore.getState().lastTransitInstanceId, 'inst_new_2');

    // 3. Legacy payload without transit_instance_id: reconnect reset clears high watermark so seq=1 recovers
    useAppStore.setState({
      transitsByChar: {},
      endedWalkTombstones: { walk_reconnect_1: nowMs },
      lastWsTransitEpochByChar: {},
      lastTransitSeqByChar: { char_reconn: 5 },
      lastTransitInstanceId: null,
    });
    useAppStore.getState().resetTransitSeqWatermarksOnReconnect();
    const reconnectWalkNoInst: CharacterTransit = {
      ...restartedWsWalk,
      walk_id: 'walk_reconnect_1',
      character_id: 'char_reconn',
      transit_seq: 1,
      transit_instance_id: undefined,
    };
    useAppStore.getState().setCharacterTransit(reconnectWalkNoInst);
    assert.equal(useAppStore.getState().transitsByChar['char_reconn']?.walk_id, 'walk_reconnect_1');
    assert.equal(useAppStore.getState().lastTransitSeqByChar['char_reconn'], 1);

    // --- T54 (loadWorlds() cross-world epoch guard) ---
    const origFetch = globalThis.fetch;
    let releaseOldWorldsFetch!: (res: Response) => void;
    try {
      globalThis.fetch = (() =>
        new Promise<Response>((resolve) => {
          releaseOldWorldsFetch = resolve;
        })) as typeof globalThis.fetch;

      useAppStore.setState({
        authStatus: 'authenticated',
        activeWorld: world1,
        worlds: [world1],
      });

      const oldLoadWorldsPromise = useAppStore.getState().loadWorlds();
      // World switches to world2 while World 1 listWorlds() HTTP request is in flight
      useAppStore.getState().handleWorldSwitched({ world: world2, userRoomId: 'w2_r1' });
      assert.equal(useAppStore.getState().activeWorld?.id, 'world_new');

      // Delayed World 1 listWorlds() response resolves -> MUST be discarded whole!
      releaseOldWorldsFetch(
        new Response(
          JSON.stringify({
            active_world_id: 'world_old',
            worlds: [world1],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      );
      await oldLoadWorldsPromise;

      assert.equal(useAppStore.getState().activeWorld?.id, 'world_new');
      assert.ok(useAppStore.getState().worlds.some((w) => w.id === 'world_new'));
    } finally {
      globalThis.fetch = origFetch;
    }

    // --- T55 (TownMapPage fetchTownMap epoch-scoped guard + no cross-epoch promise reuse) ---
    {
      const mapSlot: { current: EpochScopedFetchState | null } = { current: null };
      let committedPlaceIds: string[] = ['p_old'];
      let releaseOldMap!: (val: { places: { id: string }[]; world: WorldSummary }) => void;
      let fetchCalls = 0;

      useAppStore.setState({
        authStatus: 'authenticated',
        activeWorld: world1,
        worlds: [world1, world2],
        transitsByChar: {},
      });

      // Start World 1 fetchTownMap
      const w1Promise = runEpochScopedFetch(
        mapSlot,
        () => useAppStore.getState().worldStateEpoch,
        () => {
          fetchCalls += 1;
          return new Promise<{ places: { id: string }[]; world: WorldSummary }>((resolve) => {
            releaseOldMap = resolve;
          });
        },
        (res) => {
          committedPlaceIds = res.places.map((p) => p.id);
          const cur = useAppStore.getState().activeWorld;
          if (!cur || cur.id !== res.world.id) {
            useAppStore.getState().setActiveWorld(res.world);
          }
        },
      );

      // Same-epoch duplicate call reuses the in-flight promise
      const w1Dup = runEpochScopedFetch(
        mapSlot,
        () => useAppStore.getState().worldStateEpoch,
        () => {
          fetchCalls += 1;
          return Promise.resolve({ places: [{ id: 'unexpected' }], world: world1 });
        },
        () => {},
      );
      assert.equal(w1Dup, w1Promise);
      assert.equal(fetchCalls, 1);

      // Switch to World 2 and start an active World 2 transit
      useAppStore.getState().handleWorldSwitched({ world: world2, userRoomId: 'w2_r1' });
      const world2Walk: CharacterTransit = {
        ...restartedWsWalk,
        walk_id: 'w2_active_walk',
        character_id: 'char_w2',
        transit_seq: 1,
        transit_instance_id: 'inst_w2',
      };
      useAppStore.getState().setCharacterTransit(world2Walk);

      // New-epoch fetchTownMap MUST NOT reuse World 1's stale in-flight promise
      const w2Promise = runEpochScopedFetch(
        mapSlot,
        () => useAppStore.getState().worldStateEpoch,
        () => {
          fetchCalls += 1;
          return Promise.resolve({ places: [{ id: 'p_new' }], world: world2 });
        },
        (res) => {
          committedPlaceIds = res.places.map((p) => p.id);
          const cur = useAppStore.getState().activeWorld;
          if (!cur || cur.id !== res.world.id) {
            useAppStore.getState().setActiveWorld(res.world);
          }
        },
      );
      assert.equal(fetchCalls, 2);
      await w2Promise;
      assert.deepEqual(committedPlaceIds, ['p_new']);

      // Delayed World 1 map response resolves AFTER World 2 -> MUST be discarded whole
      // (neither restoring old map places nor calling setActiveWorld(world1) to wipe world2Walk!)
      releaseOldMap({ places: [{ id: 'p_old' }], world: world1 });
      await w1Promise;
      assert.deepEqual(committedPlaceIds, ['p_new']);
      assert.equal(useAppStore.getState().activeWorld?.id, 'world_new');
      assert.equal(useAppStore.getState().transitsByChar['char_w2']?.walk_id, 'w2_active_walk');
    }

    // --- T56 (backend instance lifecycle isolation: I1 HTTP in-flight -> reconnect -> I2 WS char B -> late I1 HTTP char A rejected) ---
    {
      const walkI1CharA = normalizeCharacterTransit(
        {
          walk_id: 'walk_i1_a',
          character_id: 'char_A',
          character_name: '林汐',
          from_room_id: 'r1',
          to_room_id: 'r2',
          started_at: new Date(nowMs).toISOString(),
          arrive_at: new Date(nowMs + 20_000).toISOString(),
          duration_ms: 20_000,
          phase: 'walking',
          transit_seq: 2,
          transit_instance_id: 'inst_I1',
          hops: 1,
          waypoints: wp,
        },
        nowMs,
      );
      const walkI2CharB = normalizeCharacterTransit(
        {
          walk_id: 'walk_i2_b',
          character_id: 'char_B',
          character_name: '苏晚',
          from_room_id: 'r1',
          to_room_id: 'r3',
          started_at: new Date(nowMs).toISOString(),
          arrive_at: new Date(nowMs + 20_000).toISOString(),
          duration_ms: 20_000,
          phase: 'walking',
          transit_seq: 4,
          transit_instance_id: 'inst_I2',
          hops: 1,
          waypoints: wp,
        },
        nowMs,
      );
      assert.ok(walkI1CharA && walkI2CharB);

      let releaseI1Places!: (val: { user_room_id: string | null; places: typeof world2Place[] }) => void;
      let releaseI1Chars!: (val: typeof world1Char[]) => void;

      try {
        api.getPlaces = () =>
          new Promise((resolve) => {
            releaseI1Places = resolve;
          });
        api.getCharacters = () =>
          new Promise((resolve) => {
            releaseI1Chars = resolve;
          });

        useAppStore.setState({
          authStatus: 'authenticated',
          activeWorld: world2,
          worlds: [world2],
          places: [world2Place],
          userRoomId: 'w2_r1',
          characters: [],
          transitsByChar: {},
          endedWalkTombstones: {},
          lastWsTransitEpochByChar: {},
          lastTransitSeqByChar: { char_A: 2 },
          lastTransitInstanceId: 'inst_I1',
          retiredTransitInstanceIds: new Set<string>(),
        });

        // 1. Instance I1 HTTP poll starts
        const i1Refresh = useAppStore.getState().refreshWorld({ immediate: true });

        // 2. Reconnect occurs -> bumps transitInstanceEpoch without retiring still-live I1 (T66)
        useAppStore.getState().resetTransitSeqWatermarksOnReconnect();
        assert.equal(
          isTransitInstanceRetired(useAppStore.getState().retiredTransitInstanceIds, 'inst_I1'),
          false,
        );
        assert.equal(useAppStore.getState().lastTransitInstanceId, 'inst_I1');

        // 3. New instance I2 pushes char_B via WS (`transit_seq=4`) -> NOW retires I1!
        useAppStore.getState().setCharacterTransit(walkI2CharB);
        assert.equal(
          isTransitInstanceRetired(useAppStore.getState().retiredTransitInstanceIds, 'inst_I1'),
          true,
        );
        assert.equal(useAppStore.getState().lastTransitInstanceId, 'inst_I2');
        assert.equal(useAppStore.getState().lastTransitSeqByChar['char_B'], 4);
        assert.equal(useAppStore.getState().transitsByChar['char_B']?.walk_id, 'walk_i2_b');

        // 4. Delayed I1 HTTP poll returns with char_A (walk_i1_a, inst_I1) and char_B (transit: null)
        releaseI1Places({ user_room_id: 'w2_r1', places: [world2Place] });
        releaseI1Chars([
          { ...world1Char, id: 'char_A', transit: walkI1CharA },
          { ...world1Char, id: 'char_B', transit: null as unknown as CharacterTransit },
        ]);
        await i1Refresh;

        // Assertions: instance remains I2, char_B watermark & walk intact, char_A NOT resurrected!
        const afterI1LateHttp = useAppStore.getState();
        assert.equal(afterI1LateHttp.lastTransitInstanceId, 'inst_I2');
        assert.equal(afterI1LateHttp.lastTransitSeqByChar['char_B'], 4);
        assert.equal(afterI1LateHttp.transitsByChar['char_B']?.walk_id, 'walk_i2_b');
        assert.equal(afterI1LateHttp.transitsByChar['char_A'], undefined);
        assert.equal(
          afterI1LateHttp.characters.find((c) => c.id === 'char_A')?.transit ?? null,
          null,
        );

        // 5. Direct un-epoched WS or sync call carrying retired I1 is also rejected whole!
        useAppStore.getState().setCharacterTransit(walkI1CharA);
        useAppStore.getState().syncTransitsFromCharacters([{ id: 'char_A', transit: walkI1CharA }]);
        assert.equal(useAppStore.getState().lastTransitInstanceId, 'inst_I2');
        assert.equal(useAppStore.getState().lastTransitSeqByChar['char_B'], 4);
        assert.equal(useAppStore.getState().transitsByChar['char_A'], undefined);

        // 6. Bounded FIFO cap on retiredTransitInstanceIds
        let retired = new Set<string>();
        for (let i = 0; i < 20; i += 1) {
          retired = retireTransitInstanceIdSet(retired, `inst_${i}`);
        }
        assert.equal(retired.size, 16);
        assert.equal(retired.has('inst_0'), false);
        assert.equal(retired.has('inst_19'), true);
      } finally {
        api.getPlaces = origGetPlaces;
        api.getCharacters = origGetCharacters;
      }
    }

    // --- T64 (interleaved loadWorlds: call #2 discovers world2, late call #1 with world1 is rejected) ---
    {
      let callCount = 0;
      let releaseWorldsA!: (res: Response) => void;
      let releaseWorldsB!: (res: Response) => void;
      try {
        globalThis.fetch = (() => {
          callCount += 1;
          if (callCount === 1) {
            return new Promise<Response>((resolve) => {
              releaseWorldsA = resolve;
            });
          }
          return new Promise<Response>((resolve) => {
            releaseWorldsB = resolve;
          });
        }) as typeof globalThis.fetch;

        useAppStore.setState({
          authStatus: 'authenticated',
          activeWorld: world1,
          worlds: [world1],
          transitsByChar: { char_old: walkA },
        });
        const epochBefore = useAppStore.getState().worldStateEpoch;

        const pA = useAppStore.getState().loadWorlds();
        const pB = useAppStore.getState().loadWorlds();

        // Second call resolves first and discovers world2 -> bumps worldStateEpoch & clears old transits
        releaseWorldsB(
          new Response(
            JSON.stringify({ active_world_id: 'world_new', worlds: [world1, world2] }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          ),
        );
        await pB;
        assert.equal(useAppStore.getState().activeWorld?.id, 'world_new');
        assert.ok(useAppStore.getState().worldStateEpoch > epochBefore);
        assert.deepEqual(useAppStore.getState().transitsByChar, {});

        // Late first call resolves with world1 -> MUST be discarded whole!
        releaseWorldsA(
          new Response(
            JSON.stringify({ active_world_id: 'world_old', worlds: [world1] }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          ),
        );
        await pA;
        assert.equal(useAppStore.getState().activeWorld?.id, 'world_new');
        assert.ok(useAppStore.getState().worlds.some((w) => w.id === 'world_new'));
      } finally {
        globalThis.fetch = origFetch;
      }
    }

    // --- T65 (in-flight fetchTownMap(A) + loadWorlds discovers B -> late map A discarded, B's walk preserved) ---
    {
      const mapSlot: { current: EpochScopedFetchState | null } = { current: null };
      let committedPlaceIds: string[] = ['p_old'];
      let releaseMapA!: (val: { places: { id: string }[]; world: WorldSummary }) => void;
      try {
        globalThis.fetch = (() =>
          Promise.resolve(
            new Response(
              JSON.stringify({ active_world_id: 'world_new', worlds: [world1, world2] }),
              { status: 200, headers: { 'content-type': 'application/json' } },
            ),
          )) as typeof globalThis.fetch;

        useAppStore.setState({
          authStatus: 'authenticated',
          activeWorld: world1,
          worlds: [world1],
          transitsByChar: {},
        });

        const mapAPromise = runEpochScopedFetch(
          mapSlot,
          () => useAppStore.getState().worldStateEpoch,
          () =>
            new Promise<{ places: { id: string }[]; world: WorldSummary }>((resolve) => {
              releaseMapA = resolve;
            }),
          (res) => {
            committedPlaceIds = res.places.map((p) => p.id);
            const cur = useAppStore.getState().activeWorld;
            if (!cur || cur.id !== res.world.id) {
              useAppStore.getState().setActiveWorld(res.world);
            }
          },
        );

        // loadWorlds() discovers world2 (advances worldStateEpoch!)
        await useAppStore.getState().loadWorlds();
        assert.equal(useAppStore.getState().activeWorld?.id, 'world_new');
        committedPlaceIds = ['p_new'];

        const walkInWorld2: CharacterTransit = {
          ...restartedWsWalk,
          walk_id: 'walk_t65_b',
          character_id: 'char_t65',
          transit_seq: 1,
          transit_instance_id: 'inst_t65',
        };
        useAppStore.getState().setCharacterTransit(walkInWorld2);

        // Late map A resolves -> discarded whole; neither overwrites places nor wipes walkInWorld2!
        releaseMapA({ places: [{ id: 'p_old' }], world: world1 });
        await mapAPromise;
        assert.deepEqual(committedPlaceIds, ['p_new']);
        assert.equal(useAppStore.getState().activeWorld?.id, 'world_new');
        assert.equal(useAppStore.getState().transitsByChar['char_t65']?.walk_id, 'walk_t65_b');
      } finally {
        globalThis.fetch = origFetch;
      }
    }

    // --- T66 (ordinary WS reconnect while backend is STILL same instance I1: both new WS & post-reconnect HTTP succeed) ---
    {
      useAppStore.setState({
        authStatus: 'authenticated',
        transitsByChar: {},
        endedWalkTombstones: {},
        lastWsTransitEpochByChar: {},
        lastTransitSeqByChar: { char_t66: 3 },
        lastTransitInstanceId: 'inst_same_I1',
        retiredTransitInstanceIds: new Set<string>(),
      });

      // Ordinary network blip reconnect
      useAppStore.getState().resetTransitSeqWatermarksOnReconnect();
      assert.equal(
        isTransitInstanceRetired(useAppStore.getState().retiredTransitInstanceIds, 'inst_same_I1'),
        false,
      );
      assert.equal(useAppStore.getState().lastTransitInstanceId, 'inst_same_I1');

      // New WS walk from the SAME still-running I1 MUST be accepted
      const sameInstWsWalk: CharacterTransit = {
        ...restartedWsWalk,
        walk_id: 'walk_t66_ws',
        character_id: 'char_t66',
        transit_seq: 4,
        transit_instance_id: 'inst_same_I1',
      };
      useAppStore.getState().setCharacterTransit(sameInstWsWalk);
      assert.equal(useAppStore.getState().transitsByChar['char_t66']?.walk_id, 'walk_t66_ws');

      // New HTTP poll started AFTER reconnect from the SAME I1 MUST also be accepted
      const postReconnectInstanceEpoch = useAppStore.getState().transitInstanceEpoch;
      const sameInstHttpWalk: CharacterTransit = {
        ...restartedWsWalk,
        walk_id: 'walk_t66_http',
        character_id: 'char_t66_other',
        transit_seq: 2,
        transit_instance_id: 'inst_same_I1',
      };
      useAppStore.getState().syncTransitsFromCharacters(
        [{ id: 'char_t66_other', transit: sameInstHttpWalk }],
        { pollInstanceEpoch: postReconnectInstanceEpoch },
      );
      assert.equal(
        useAppStore.getState().transitsByChar['char_t66_other']?.walk_id,
        'walk_t66_http',
      );
    }

    // --- T67 (Store holds I1's walk A -> reconnect -> I2 pushes walk B -> A atomically purged, zero mix) ---
    {
      const walkI1A: CharacterTransit = {
        ...restartedWsWalk,
        walk_id: 'walk_t67_i1_a',
        character_id: 'char_A',
        transit_seq: 2,
        transit_instance_id: 'inst_T67_I1',
      };
      const walkI2B: CharacterTransit = {
        ...restartedWsWalk,
        walk_id: 'walk_t67_i2_b',
        character_id: 'char_B',
        transit_seq: 1,
        transit_instance_id: 'inst_T67_I2',
      };

      useAppStore.setState({
        authStatus: 'authenticated',
        transitsByChar: { char_A: walkI1A },
        characters: [{ ...world1Char, id: 'char_A', transit: walkI1A }],
        movedNotice: {
          character_id: 'char_A',
          character_name: '林汐',
          to_room_id: 'r2',
          walk_id: 'walk_t67_i1_a',
          is_walking: true,
          transit_instance_id: 'inst_T67_I1',
        },
        endedWalkTombstones: {},
        lastWsTransitEpochByChar: { char_A: 1 },
        lastTransitSeqByChar: { char_A: 2 },
        lastTransitInstanceId: 'inst_T67_I1',
        retiredTransitInstanceIds: new Set<string>(),
      });

      // Reconnect after backend restart, then I2 pushes char_B
      useAppStore.getState().resetTransitSeqWatermarksOnReconnect();
      useAppStore.getState().setCharacterTransit(walkI2B);

      const state = useAppStore.getState();
      assert.equal(state.lastTransitInstanceId, 'inst_T67_I2');
      assert.equal(isTransitInstanceRetired(state.retiredTransitInstanceIds, 'inst_T67_I1'), true);
      assert.deepEqual(Object.keys(state.transitsByChar), ['char_B']);
      assert.equal(state.transitsByChar['char_B']?.walk_id, 'walk_t67_i2_b');
      assert.equal(state.transitsByChar['char_A'], undefined);
      assert.equal(state.characters[0].transit, null);
      assert.equal(state.movedNotice, null);
    }
  } finally {
    await server.close();
  }
});
