import assert from 'node:assert/strict';
import test from 'node:test';
import {
  classifySlotMood,
  formatHourMinute,
  formatShortDate,
  formatSlotTimeRange,
  formatSnapshotSegmentsBadge,
  getLocalTodayStr,
  getRevisionSnapshotSegments,
  getSlotEndMinutes,
  getSlotStartMinutes,
  getTimePeriod,
  groupHoursByPeriod,
  isSlotFutureOrCurrent,
  isSlotNow,
  isSlotPast,
  pickCurrentAndNextSlot,
  resolveSlotSleepBadge,
  resolveSnapshotTimeLabel,
  shiftDateStr,
} from './scheduleHelpers.ts';

test('getLocalTodayStr formats local calendar date with zero-padding', () => {
  assert.equal(getLocalTodayStr(new Date(2026, 0, 5, 0, 15, 0)), '2026-01-05');
  assert.equal(getLocalTodayStr(new Date(2026, 11, 9, 23, 59, 59)), '2026-12-09');
  assert.match(getLocalTodayStr(), /^\d{4}-\d{2}-\d{2}$/);
  assert.match(getLocalTodayStr(new Date('invalid')), /^\d{4}-\d{2}-\d{2}$/);
});

test('shiftDateStr handles month/year boundaries, leap years, and invalid input', () => {
  assert.equal(shiftDateStr('2026-12-09', 0), '2026-12-09');
  assert.equal(shiftDateStr('2026-12-09', 1), '2026-12-10');
  assert.equal(shiftDateStr('2026-12-09', -1), '2026-12-08');
  assert.equal(shiftDateStr('2026-12-31', 1), '2027-01-01');
  assert.equal(shiftDateStr('2026-01-01', -1), '2025-12-31');
  assert.equal(shiftDateStr('2024-02-28', 1), '2024-02-29');
  assert.equal(shiftDateStr('2025-02-28', 1), '2025-03-01');
  // Invalid calendar dates return original string unchanged
  assert.equal(shiftDateStr('2025-02-29', 1), '2025-02-29');
  assert.equal(shiftDateStr('not-a-date', 1), 'not-a-date');
});

test('formatShortDate formats MM/DD + Chinese weekday accurately', () => {
  assert.equal(formatShortDate('2026-12-09'), '12/09 周三');
  assert.equal(formatShortDate('2026-12-13'), '12/13 周日');
  assert.equal(formatShortDate('2026-01-05'), '01/05 周一');
  assert.equal(formatShortDate('2026-02-30'), '2026-02-30');
  assert.equal(formatShortDate('invalid'), 'invalid');
});

test('formatHourMinute pads HH:MM and handles minute rollover / bounds', () => {
  assert.equal(formatHourMinute(0), '00:00');
  assert.equal(formatHourMinute(9, 5), '09:05');
  assert.equal(formatHourMinute(11, 30), '11:30');
  assert.equal(formatHourMinute(23, 45), '23:45');
  assert.equal(formatHourMinute(11, 60), '12:00');
  assert.equal(formatHourMinute(23, 60), '24:00');
  assert.equal(formatHourMinute(24, 0), '24:00');
  assert.equal(formatHourMinute(-3, -10), '00:00');
});

test('formatSlotTimeRange distinguishes full hours from 15-minute sub-slots', () => {
  assert.equal(formatSlotTimeRange({ hour: 11 }), '11:00');
  assert.equal(formatSlotTimeRange({ hour: 11, start_minute: 0, end_minute: 60 }), '11:00');
  assert.equal(formatSlotTimeRange({ hour: 0, start_minute: 0, end_minute: 60 }), '00:00');
  assert.equal(formatSlotTimeRange({ hour: 11, start_minute: 0, end_minute: 30 }), '11:00–11:30');
  assert.equal(formatSlotTimeRange({ hour: 11, start_minute: 15, end_minute: 30 }), '11:15–11:30');
  assert.equal(formatSlotTimeRange({ hour: 11, start_minute: 45, end_minute: 60 }), '11:45–12:00');
  assert.equal(formatSlotTimeRange({ hour: 23, start_minute: 45, end_minute: 60 }), '23:45–24:00');
});

test('getSlotStartMinutes and getSlotEndMinutes compute exact offsets', () => {
  assert.equal(getSlotStartMinutes({ hour: 0 }), 0);
  assert.equal(getSlotEndMinutes({ hour: 0 }), 60);
  assert.equal(getSlotStartMinutes({ hour: 11, start_minute: 15 }), 675);
  assert.equal(getSlotEndMinutes({ hour: 11, start_minute: 15, end_minute: 30 }), 690);
  assert.equal(getSlotEndMinutes({ hour: 23, start_minute: 45, end_minute: 60 }), 1440);
  assert.equal(getSlotEndMinutes({ hour: 11, start_minute: 30 }), 720);
});

test('isSlotNow, isSlotPast, and isSlotFutureOrCurrent agree across boundaries', () => {
  const fullHour = { hour: 11, start_minute: 0, end_minute: 60 };
  const subSlotA = { hour: 11, start_minute: 0, end_minute: 15 };
  const subSlotB = { hour: 11, start_minute: 15, end_minute: 30 };

  // At 11:15 (675 min) today
  assert.equal(isSlotNow(fullHour, 675, true), true);
  assert.equal(isSlotNow(subSlotA, 675, true), false);
  assert.equal(isSlotNow(subSlotB, 675, true), true);
  assert.equal(isSlotNow(subSlotB, 689, true), true);
  assert.equal(isSlotNow(subSlotB, 690, true), false);

  assert.equal(isSlotPast(subSlotA, 675, true), true);
  assert.equal(isSlotPast(subSlotB, 675, true), false);
  assert.equal(isSlotPast(fullHour, 719, true), false);
  assert.equal(isSlotPast(fullHour, 720, true), true);

  // Non-today never matches isSlotNow / isSlotPast
  assert.equal(isSlotNow(fullHour, 675, false), false);
  assert.equal(isSlotPast(subSlotA, 675, false), false);

  // isSlotFutureOrCurrent: today, future date, and past date
  const today = '2026-12-09';
  assert.equal(isSlotFutureOrCurrent(subSlotA, 675, true, today, today), false);
  assert.equal(isSlotFutureOrCurrent(subSlotB, 675, true, today, today), true);
  assert.equal(isSlotFutureOrCurrent({ hour: 0 }, 675, false, '2026-12-10', today), true);
  assert.equal(isSlotFutureOrCurrent({ hour: 23 }, 675, false, '2026-12-08', today), false);
});

test('classifySlotMood prioritizes sleep keywords over outing and defaults to home', () => {
  assert.equal(classifySlotMood('在卧室睡觉', 'home'), 'sleep');
  assert.equal(classifySlotMood('深度睡眠中', 'hotel'), 'sleep');
  assert.equal(classifySlotMood('午睡半小时', 'cafe'), 'sleep');
  assert.equal(classifySlotMood('周末补眠', null), 'sleep');
  assert.equal(classifySlotMood('熄灯安睡', 'home'), 'sleep');
  assert.equal(classifySlotMood('听雨入睡', 'home'), 'sleep');
  assert.equal(classifySlotMood('熟睡', undefined), 'sleep');

  // Non-sleep outing vs home
  assert.equal(classifySlotMood('喝手冲咖啡', 'cafe'), 'outing');
  assert.equal(classifySlotMood('散步看夕阳', 'park'), 'outing');
  assert.equal(classifySlotMood('准备睡觉', 'home'), 'home');
  assert.equal(classifySlotMood('洗漱准备上床睡觉', 'home'), 'home');
  assert.equal(classifySlotMood('准备去睡觉', 'hotel'), 'outing');
  assert.equal(classifySlotMood('睡前护肤看书', 'home'), 'home');
  assert.equal(classifySlotMood('睡前看书再睡觉', 'home'), 'home');
  assert.equal(classifySlotMood('刚睡醒伸懒腰', 'home'), 'home');
  assert.equal(classifySlotMood('失眠睡不着听雨', 'home'), 'home');
  assert.equal(classifySlotMood('整理书桌', null), 'home');
  assert.equal(classifySlotMood('整理书桌', 'HOME'), 'home');
  assert.equal(classifySlotMood('', ''), 'home');
});

test('classifySlotMood respects authoritative sleepState over text heuristics and keeps homePlaceId fallback', () => {
  // Authoritative asleep always wins regardless of activity text or outing place
  assert.equal(classifySlotMood('在书房听白噪音', 'cafe', 'asleep'), 'sleep');
  assert.equal(classifySlotMood('准备睡觉', 'home', 'asleep'), 'sleep');

  // Authoritative drowsy / awake NEVER misclassifies as sleep even if text contains sleep words
  assert.equal(classifySlotMood('在卧室睡觉', 'home', 'drowsy'), 'home');
  assert.equal(classifySlotMood('准备睡觉', 'home', 'drowsy'), 'home');
  assert.equal(classifySlotMood('午睡半小时', 'cafe', 'drowsy'), 'outing');
  assert.equal(classifySlotMood('深度睡眠中', 'home', 'awake'), 'home');
  assert.equal(classifySlotMood('午睡', 'park', 'awake'), 'outing');

  // Legacy 3rd-arg homePlaceId remains backwards-compatible
  assert.equal(classifySlotMood('整理书桌', 'villa', 'villa'), 'home');
  assert.equal(classifySlotMood('喝咖啡', 'cafe', 'villa'), 'outing');
  assert.equal(classifySlotMood('准备睡觉', 'villa', 'drowsy', 'villa'), 'home');
});

test('resolveSlotSleepBadge prioritizes authoritative sleep_state, then is_sleep, then safe fallback', () => {
  // Authoritative sleep_state wins over both activity text and is_sleep
  assert.equal(
    resolveSlotSleepBadge({ activity: '喝咖啡', sleep_state: 'asleep', is_sleep: false }),
    'asleep',
  );
  assert.equal(
    resolveSlotSleepBadge({ activity: '在卧室睡觉', sleep_state: 'drowsy', is_sleep: true }),
    'drowsy',
  );
  assert.equal(
    resolveSlotSleepBadge({ activity: '在卧室睡觉', sleep_state: 'awake', is_sleep: true }),
    null,
  );
  assert.equal(
    resolveSlotSleepBadge({ activity: '准备睡觉', sleep_state: 'awake', is_sleep: false }),
    null,
  );

  // Secondary priority: is_sleep when sleep_state is omitted
  assert.equal(resolveSlotSleepBadge({ activity: '闭目养神', is_sleep: true }), 'asleep');
  assert.equal(resolveSlotSleepBadge({ activity: '在卧室睡觉', is_sleep: false }), null);

  // Safe text fallback when both sleep_state and is_sleep are absent
  assert.equal(resolveSlotSleepBadge({ activity: '在卧室熟睡' }), 'asleep');
  assert.equal(resolveSlotSleepBadge({ activity: '午睡半小时' }), 'asleep');
  assert.equal(resolveSlotSleepBadge({ activity: '准备睡觉' }), 'drowsy');
  assert.equal(resolveSlotSleepBadge({ activity: '洗漱准备上床睡觉' }), 'drowsy');
  assert.equal(resolveSlotSleepBadge({ activity: '睡前护肤看书' }), 'drowsy');
  assert.equal(resolveSlotSleepBadge({ activity: '有点犯困打哈欠' }), 'drowsy');

  // Non-sleep / non-drowsy activities must return null (no false positives)
  assert.equal(resolveSlotSleepBadge({ activity: '刚睡醒伸懒腰' }), null);
  assert.equal(resolveSlotSleepBadge({ activity: '喝手冲咖啡' }), null);
  assert.equal(resolveSlotSleepBadge({ activity: '一起解决困难' }), null);
  assert.equal(resolveSlotSleepBadge({ activity: '' }), null);
});

test('getTimePeriod covers all 24 hours across 5 storybook periods', () => {
  assert.deepEqual(getTimePeriod(0), { key: 'dawn', label: '凌晨', rangeLabel: '00:00–06:00' });
  assert.equal(getTimePeriod(5).key, 'dawn');
  assert.deepEqual(getTimePeriod(6), { key: 'morning', label: '晨间', rangeLabel: '06:00–12:00' });
  assert.equal(getTimePeriod(11).key, 'morning');
  assert.deepEqual(getTimePeriod(12), {
    key: 'afternoon',
    label: '午后',
    rangeLabel: '12:00–18:00',
  });
  assert.equal(getTimePeriod(17).key, 'afternoon');
  assert.deepEqual(getTimePeriod(18), { key: 'evening', label: '傍晚', rangeLabel: '18:00–22:00' });
  assert.equal(getTimePeriod(21).key, 'evening');
  assert.deepEqual(getTimePeriod(22), { key: 'night', label: '夜间', rangeLabel: '22:00–24:00' });
  assert.equal(getTimePeriod(23).key, 'night');
});

test('groupHoursByPeriod buckets chronologically and omits empty periods', () => {
  assert.deepEqual(groupHoursByPeriod([]), []);

  const input = [
    { hour: 22, tag: 'night-a' },
    { hour: 14, tag: 'aft-b' },
    { hour: 8, tag: 'morn-a' },
    { hour: 12, tag: 'aft-a' },
    { hour: 8, tag: 'morn-b' },
  ];
  const groups = groupHoursByPeriod(input);
  assert.deepEqual(
    groups.map((g) => g.meta.key),
    ['morning', 'afternoon', 'night'],
  );
  assert.deepEqual(
    groups[0].items.map((x) => x.tag),
    ['morn-a', 'morn-b'],
  );
  assert.deepEqual(
    groups[1].items.map((x) => x.tag),
    ['aft-a', 'aft-b'],
  );
  assert.deepEqual(
    groups[2].items.map((x) => x.tag),
    ['night-a'],
  );
});

test('pickCurrentAndNextSlot handles split sub-slots, gaps, end-of-day, and non-today', () => {
  const slots = [
    { id: 1, hour: 10, start_minute: 0, end_minute: 60 },
    { id: 2, hour: 11, start_minute: 0, end_minute: 15 },
    { id: 3, hour: 11, start_minute: 15, end_minute: 30 },
    { id: 4, hour: 11, start_minute: 30, end_minute: 60 },
    { id: 5, hour: 14, start_minute: 0, end_minute: 60 },
    { id: 6, hour: 23, start_minute: 0, end_minute: 60 },
  ];

  // Unsorted input still resolves accurately
  const shuffled = [slots[5], slots[3], slots[1], slots[4], slots[2], slots[0]];

  // Inside 11:15–11:30 sub-slot (11:20 = 680)
  const midSplit = pickCurrentAndNextSlot(shuffled, 680, true);
  assert.equal(midSplit.current?.id, 3);
  assert.equal(midSplit.next?.id, 4);

  // Inside gap between 12:00 and 14:00 (13:05 = 785)
  const inGap = pickCurrentAndNextSlot(shuffled, 785, true);
  assert.equal(inGap.current, null);
  assert.equal(inGap.next?.id, 5);

  // Last slot of day (23:30 = 1410)
  const endOfDay = pickCurrentAndNextSlot(shuffled, 1410, true);
  assert.equal(endOfDay.current?.id, 6);
  assert.equal(endOfDay.next, null);

  // Before first slot (00:00 = 0)
  const beforeFirst = pickCurrentAndNextSlot(shuffled, 0, true);
  assert.equal(beforeFirst.current, null);
  assert.equal(beforeFirst.next?.id, 1);

  // Midnight active slot (00:00 = 0)
  const atMidnight = pickCurrentAndNextSlot(
    [
      { id: 10, hour: 0, start_minute: 0, end_minute: 60 },
      { id: 11, hour: 1, start_minute: 0, end_minute: 60 },
    ],
    0,
    true,
  );
  assert.equal(atMidnight.current?.id, 10);
  assert.equal(atMidnight.next?.id, 11);

  // Non-today returns null/null
  const nonToday = pickCurrentAndNextSlot(shuffled, 680, false);
  assert.deepEqual(nonToday, { current: null, next: null });

  // Empty list returns null/null
  assert.deepEqual(pickCurrentAndNextSlot([], 680, true), { current: null, next: null });
});

test('getRevisionSnapshotSegments filters invalid items and sorts chronologically without mutating input', () => {
  assert.deepEqual(getRevisionSnapshotSegments(null), []);
  assert.deepEqual(getRevisionSnapshotSegments({}), []);
  assert.deepEqual(getRevisionSnapshotSegments({ segments: [] }), []);

  const single = {
    room_id: 'home_study',
    activity: '看书',
    segments: [{ start_minute: 0, duration_minutes: 60, room_id: 'home_study', activity: '看书' }],
  };
  assert.equal(getRevisionSnapshotSegments(single).length, 1);

  const rawSegments = [
    { start_minute: 30, duration_minutes: 30, room_id: 'cafe_window', activity: '喝咖啡' },
    null as unknown as Record<string, unknown>,
    { start_minute: 0, duration_minutes: 15, room_id: 'home_study', activity: '整理笔记' },
    { start_minute: 15, duration_minutes: 15, room_id: 'home_kitchen', activity: '热牛奶' },
    { room_id: 'park_lake', activity: '未标注分钟段' },
  ];
  const snap = { segments: rawSegments };
  const extracted = getRevisionSnapshotSegments(snap);
  assert.deepEqual(
    extracted.map((s) => s.activity),
    ['整理笔记', '热牛奶', '喝咖啡', '未标注分钟段'],
  );
  // Input array must not be mutated
  assert.equal((rawSegments[0] as { activity: string }).activity, '喝咖啡');
});

test('resolveSnapshotTimeLabel prefers explicit time_label and falls back to hour/minute formatting', () => {
  assert.equal(
    resolveSnapshotTimeLabel({ time_label: ' 11:15–11:45 ', start_minute: 0, duration_minutes: 60 }, 11),
    '11:15–11:45',
  );
  assert.equal(resolveSnapshotTimeLabel({ start_minute: 0, duration_minutes: 60 }, 9), '09:00');
  assert.equal(resolveSnapshotTimeLabel({ start_minute: 0, duration_minutes: 30 }, 11), '11:00–11:30');
  assert.equal(resolveSnapshotTimeLabel({ start_minute: 30, duration_minutes: 30 }, 11), '11:30–12:00');
  assert.equal(resolveSnapshotTimeLabel({ start_minute: 45, duration_minutes: 15 }, 23), '23:45–24:00');
  assert.equal(resolveSnapshotTimeLabel({ start_minute: 30 }, 11), '11:30–12:00');
  assert.equal(resolveSnapshotTimeLabel({ start_minute: 15, duration_minutes: 15 }, undefined), null);
  assert.equal(resolveSnapshotTimeLabel({ room_id: 'home_study' }, 11), null);

  // Custom formatter delegation (e.g. api.ts formatScheduleTimeLabel)
  const calls: Array<[number, number | undefined, number | undefined]> = [];
  const label = resolveSnapshotTimeLabel(
    { start_minute: 15, duration_minutes: 30 },
    14,
    (h, sm, dm) => {
      calls.push([h, sm, dm]);
      return `custom:${h}:${sm}+${dm}`;
    },
  );
  assert.equal(label, 'custom:14:15+30');
  assert.deepEqual(calls, [[14, 15, 30]]);
});

test('formatSnapshotSegmentsBadge distinguishes full-hour, partial-range, and unlabelled multi-segment snapshots', () => {
  assert.equal(formatSnapshotSegmentsBadge([], 11), null);
  assert.equal(
    formatSnapshotSegmentsBadge([{ start_minute: 0, duration_minutes: 60 }], 11),
    null,
  );

  // Full hour 2-segment split and 4-quarter split
  assert.equal(
    formatSnapshotSegmentsBadge(
      [
        { start_minute: 0, duration_minutes: 30 },
        { start_minute: 30, duration_minutes: 30 },
      ],
      11,
    ),
    '整小时 · 2 段',
  );
  assert.equal(
    formatSnapshotSegmentsBadge(
      [
        { start_minute: 0, duration_minutes: 15 },
        { start_minute: 15, duration_minutes: 15 },
        { start_minute: 30, duration_minutes: 15 },
        { start_minute: 45, duration_minutes: 15 },
      ],
      23,
    ),
    '整小时 · 4 段',
  );

  // Partial overlap range (does not falsely claim 整小时)
  assert.equal(
    formatSnapshotSegmentsBadge(
      [
        { start_minute: 0, duration_minutes: 30 },
        { start_minute: 30, duration_minutes: 15 },
      ],
      11,
    ),
    '11:00–11:45 · 2 段',
  );
  assert.equal(
    formatSnapshotSegmentsBadge(
      [
        { start_minute: 15, duration_minutes: 15 },
        { start_minute: 30, duration_minutes: 30 },
      ],
      23,
    ),
    '23:15–24:00 · 2 段',
  );

  // Non-contiguous segments fall back cleanly to count rather than misreporting a contiguous range
  assert.equal(
    formatSnapshotSegmentsBadge(
      [
        { start_minute: 0, duration_minutes: 15 },
        { start_minute: 45, duration_minutes: 15 },
      ],
      11,
    ),
    '共 2 段',
  );

  // Missing fallbackHour or missing start_minute falls back cleanly to count
  assert.equal(
    formatSnapshotSegmentsBadge(
      [
        { start_minute: 0, duration_minutes: 30 },
        { start_minute: 30, duration_minutes: 15 },
      ],
      undefined,
    ),
    '共 2 段',
  );
  assert.equal(
    formatSnapshotSegmentsBadge(
      [{ time_label: '11:00–11:30' }, { time_label: '11:30–12:00' }],
      11,
    ),
    '共 2 段',
  );
});
