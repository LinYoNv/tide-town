import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeBubblePlacement,
  pickRepresentativeBubble,
  selectThoughtBubble,
  truncateByGrapheme,
} from './thoughtBubble.ts';

test('truncateByGrapheme preserves short text and trims/collapses whitespace', () => {
  assert.equal(truncateByGrapheme('  泡一杯热红茶  ', 14), '泡一杯热红茶');
  assert.equal(truncateByGrapheme('微风\n  轻拂窗帘', 14), '微风 轻拂窗帘');
  const exact14 = '正好十四个字的诗意心声轻语呀';
  assert.equal(Array.from(exact14).length, 14);
  assert.equal(truncateByGrapheme(exact14, 14), exact14);
  assert.equal(truncateByGrapheme(`${exact14}！`, 14), '正好十四个字的诗意心声轻语…');
});

function hasLoneSurrogate(text: string): boolean {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = text.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        i += 1;
        continue;
      }
      return true;
    }
    if (code >= 0xdc00 && code <= 0xdfff) {
      return true;
    }
  }
  return false;
}

test('truncateByGrapheme truncates by Unicode code points without splitting emoji surrogates', () => {
  const withEmoji = '今天喝了☕🍵🌸✨🐱好开心呀';
  const truncated = truncateByGrapheme(withEmoji, 8);
  assert.equal(truncated, '今天喝了☕🍵🌸…');
  assert.equal(Array.from(truncated).length, 8);
  assert.equal(hasLoneSurrogate(truncated), false);

  const astralOnly = '🌙⭐🌸🍵🐱🎉✨';
  const astralCut = truncateByGrapheme(astralOnly, 4);
  assert.equal(astralCut, '🌙⭐🌸…');
  assert.equal(hasLoneSurrogate(astralCut), false);
});

test('truncateByGrapheme handles edge limits and trailing space cleanly', () => {
  assert.equal(truncateByGrapheme('', 10), '');
  assert.equal(truncateByGrapheme('   ', 10), '');
  assert.equal(truncateByGrapheme('你好世界', 0), '');
  assert.equal(truncateByGrapheme('你好世界', -5), '');
  assert.equal(truncateByGrapheme('你好世界', 1), '…');
  assert.equal(truncateByGrapheme('hello world', 7), 'hello…');
});

test('selectThoughtBubble tier 1: active transit beats sleep, mood, and activity on L1 and L2', () => {
  const nowMs = Date.parse('2026-06-01T10:00:00.000Z');
  const arriveAt = '2026-06-01T10:00:07.200Z'; // 7.2s -> ceil = 8s

  const char = {
    id: 'linxi',
    name: '林汐',
    sleep_state: 'asleep',
    mood_whisper: '心里暖洋洋的',
    activity_text: '在窗边看书',
    transit: {
      to_place_id: 'cafe',
      to_place_name: '街角咖啡馆',
      to_room_id: 'cafe_window',
      to_room_name: '窗边卡座',
      arrive_at: arriveAt,
    },
  };

  const l1 = selectThoughtBubble(char, { scope: 'l1', nowMs });
  assert.ok(l1);
  assert.equal(l1.kind, 'walking');
  assert.equal(l1.text, '走向 街角咖啡馆 · 8s');
  assert.equal(l1.fullText, '走向 街角咖啡馆 · 8s');

  const l2 = selectThoughtBubble(char, { scope: 'l2', nowMs });
  assert.ok(l2);
  assert.equal(l2.kind, 'walking');
  assert.equal(l2.text, '去往 窗边卡座 · 8s');
  assert.equal(l2.fullText, '去往 窗边卡座 · 8s');

  // Sub-second remaining clamps to minimum 1s
  const subSec = selectThoughtBubble(
    {
      ...char,
      transit: { ...char.transit, arrive_at: '2026-06-01T10:00:00.150Z' },
    },
    { scope: 'l2', nowMs },
  );
  assert.equal(subSec?.text, '去往 窗边卡座 · 1s');
});

test('selectThoughtBubble preserves countdown suffix when destination name is very long', () => {
  const nowMs = Date.parse('2026-06-01T10:00:00.000Z');
  const res = selectThoughtBubble(
    {
      id: 'c1',
      name: '米娅',
      transit: {
        to_place_name: '海边山顶玻璃花房观景咖啡小馆',
        arrive_at: '2026-06-01T10:00:05.000Z',
      },
    },
    { scope: 'l1', nowMs, maxChars: 14 },
  );
  assert.ok(res);
  assert.equal(res.kind, 'walking');
  assert.ok(res.text.endsWith(' · 5s'));
  assert.ok(res.text.includes('…'));
  assert.equal(Array.from(res.text).length <= 14, true);
  assert.equal(res.fullText, '走向 海边山顶玻璃花房观景咖啡小馆 · 5s');

  // 390px narrow screen L2 walking bubble (maxChars=12) truncates 6-char room name without cutting off ` · 12s`
  const narrowL2 = selectThoughtBubble(
    {
      id: 'c2',
      name: '林汐',
      transit: {
        to_room_name: '角色A的卧室',
        arrive_at: '2026-06-01T10:00:12.000Z',
      },
    },
    { scope: 'l2', nowMs, maxChars: 12 },
  );
  assert.ok(narrowL2);
  assert.equal(narrowL2.kind, 'walking');
  assert.equal(narrowL2.text, '去往 角色… · 12s');
  assert.equal(Array.from(narrowL2.text).length <= 12, true);
  assert.equal(narrowL2.fullText, '去往 角色A的卧室 · 12s');
});

test('selectThoughtBubble falls through when transit is expired unless within graceMs', () => {
  const arriveAt = '2026-06-01T10:00:00.000Z';
  const char = {
    id: 'linxi',
    name: '林汐',
    mood_whisper: '刚刚走到这里，微风正好',
    activity_text: '整理围巾',
    transit: {
      to_room_name: '客厅',
      arrive_at: arriveAt,
    },
  };

  // Expired by 2s with default graceMs = 0 -> falls through to mood
  const fallen = selectThoughtBubble(char, {
    scope: 'l2',
    nowMs: Date.parse('2026-06-01T10:00:02.000Z'),
  });
  assert.equal(fallen?.kind, 'mood');
  assert.equal(fallen?.text, '刚刚走到这里，微风正好');

  // Within 5s graceMs -> still walking with clamped 1s
  const graced = selectThoughtBubble(char, {
    scope: 'l2',
    nowMs: Date.parse('2026-06-01T10:00:02.000Z'),
    transitGraceMs: 5_000,
  });
  assert.equal(graced?.kind, 'walking');
  assert.equal(graced?.text, '去往 客厅 · 1s');

  // Past 5s graceMs -> falls through to mood
  const pastGrace = selectThoughtBubble(char, {
    scope: 'l2',
    nowMs: Date.parse('2026-06-01T10:00:06.000Z'),
    transitGraceMs: 5_000,
  });
  assert.equal(pastGrace?.kind, 'mood');
});

test('selectThoughtBubble tier 2: asleep beats mood_whisper and formats zZ copy cleanly', () => {
  const asleepWithActivity = selectThoughtBubble(
    {
      id: 'c1',
      name: '苏晚',
      sleep_state: 'asleep',
      mood_whisper: '睡前还在想你',
      activity_text: '蜷在软被子里听雨声慢慢入梦',
    },
    { maxChars: 14 },
  );
  assert.ok(asleepWithActivity);
  assert.equal(asleepWithActivity.kind, 'asleep');
  assert.ok(asleepWithActivity.text.startsWith('zZ '));
  assert.equal(Array.from(asleepWithActivity.text).length, 14);
  assert.equal(asleepWithActivity.fullText, 'zZ 蜷在软被子里听雨声慢慢入梦');

  const asleepFallback = selectThoughtBubble({
    id: 'c2',
    name: '苏晚',
    sleep_state: 'asleep',
    activity_text: '   ',
  });
  assert.equal(asleepFallback?.kind, 'asleep');
  assert.equal(asleepFallback?.text, 'zZ 安睡中');

  // Avoid doubling existing zZ prefix
  const noDoubleZ = selectThoughtBubble({
    id: 'c3',
    name: '苏晚',
    sleep_state: 'asleep',
    activity_text: 'zZ 浅眠中',
  });
  assert.equal(noDoubleZ?.text, 'zZ 浅眠中');
});

test('selectThoughtBubble tier 3 & 4: mood > activity/drowsy and zero numeric emotion leakage', () => {
  const moodWins = selectThoughtBubble(
    {
      id: 'c1',
      name: '林汐',
      sleep_state: 'awake',
      mood_whisper: '午后阳光照得人很安心',
      activity_text: '冲泡手冲咖啡',
      // Extra fields that might exist on API payload must never surface as numbers
      ...({ mood_joy: 8.7, energy: 72 } as Record<string, unknown>),
    },
    { maxChars: 14 },
  );
  assert.equal(moodWins?.kind, 'mood');
  assert.equal(moodWins?.text, '午后阳光照得人很安心');
  assert.equal(/\d/.test(moodWins?.text ?? ''), false);

  // Drowsy with mood_whisper still surfaces mood (tier 3)
  const drowsyWithMood = selectThoughtBubble({
    id: 'c2',
    name: '林汐',
    sleep_state: 'drowsy',
    mood_whisper: '有点想靠着歇会儿',
    activity_text: '翻绘本',
  });
  assert.equal(drowsyWithMood?.kind, 'mood');

  // Drowsy without mood uses activity_text or drowsy fallback (tier 4)
  const drowsyWithActivity = selectThoughtBubble({
    id: 'c3',
    name: '林汐',
    sleep_state: 'drowsy',
    activity_text: '揉着眼睛收拾书桌',
  });
  assert.equal(drowsyWithActivity?.kind, 'drowsy');
  assert.equal(drowsyWithActivity?.text, '揉着眼睛收拾书桌');

  const drowsyFallback = selectThoughtBubble({
    id: 'c4',
    name: '林汐',
    sleep_state: 'drowsy',
    activity_text: '',
  });
  assert.equal(drowsyFallback?.kind, 'drowsy');
  assert.equal(drowsyFallback?.text, '有点困了…');

  // Awake without mood uses activity_text (tier 4)
  const activityOnly = selectThoughtBubble({
    id: 'c5',
    name: '林汐',
    sleep_state: 'awake',
    mood_whisper: null,
    activity_text: '在窗台给绿萝浇水',
  });
  assert.equal(activityOnly?.kind, 'activity');
  assert.equal(activityOnly?.text, '在窗台给绿萝浇水');
});

test('selectThoughtBubble tier 5: empty/whitespace/disabled returns null (never placeholder)', () => {
  assert.equal(
    selectThoughtBubble({
      id: 'empty',
      name: '林溪',
      sleep_state: 'awake',
      mood_whisper: '   ',
      activity_text: '',
      transit: null,
    }),
    null,
  );
  assert.equal(
    selectThoughtBubble({
      id: 'disabled',
      name: '林溪',
      mood_whisper: '看不见我',
      enabled: false,
    }),
    null,
  );
  assert.equal(selectThoughtBubble(null), null);
});

test('pickRepresentativeBubble handles empty, single (no prefix), and multi-character priority ordering', () => {
  assert.deepEqual(pickRepresentativeBubble([]), { primary: null, items: [] });
  assert.deepEqual(
    pickRepresentativeBubble([
      { id: 'a', name: '甲', activity_text: '' },
      { id: 'b', name: '乙', mood_whisper: null },
    ]),
    { primary: null, items: [] },
  );

  // Single active character -> no name prefix (disabled companions don't count)
  const single = pickRepresentativeBubble([
    { id: 'a', name: '林汐', mood_whisper: '想喝热可可' },
    { id: 'b', name: '离线角色', activity_text: '不在', enabled: false },
  ]);
  assert.equal(single.items.length, 1);
  assert.equal(single.primary?.text, '想喝热可可');
  assert.equal(single.primary?.text.includes('：'), false);

  // Multiple characters -> sorted mood > asleep > drowsy > activity with character name prefix
  const multi = pickRepresentativeBubble(
    [
      { id: 'c_act', name: '林溪', activity_text: '擦拭咖啡杯' },
      { id: 'c_drowsy', name: '安宁', sleep_state: 'drowsy' },
      { id: 'c_asleep', name: '苏晚', sleep_state: 'asleep', activity_text: '午后小憩' },
      { id: 'c_mood', name: '林汐', mood_whisper: '今天微风带着桂花香真好闻' },
      { id: 'c_empty', name: '路人', activity_text: '' },
    ],
    { maxChars: 14 },
  );

  assert.deepEqual(
    multi.items.map((it) => `${it.charId}:${it.kind}`),
    ['c_mood:mood', 'c_asleep:asleep', 'c_drowsy:drowsy', 'c_act:activity'],
  );
  assert.equal(multi.primary?.charId, 'c_mood');
  assert.ok(multi.primary?.text.startsWith('林汐：'));
  assert.ok(Array.from(multi.primary?.text ?? '').length <= 14);
  assert.equal(multi.primary?.fullText, '林汐：今天微风带着桂花香真好闻');
  assert.equal(multi.items[1]?.text, '苏晚：zZ 午后小憩');
  assert.equal(multi.items[2]?.text, '安宁：有点困了…');
  assert.equal(multi.items[3]?.text, '林溪：擦拭咖啡杯');

  // Even if only 1 of 2 present characters has copy, prefix identifies who is thinking it
  const twoPresentOneThought = pickRepresentativeBubble([
    { id: 'a', name: '林汐', mood_whisper: '窗边很暖和' },
    { id: 'b', name: '苏晚', activity_text: '' },
  ]);
  assert.equal(twoPresentOneThought.items.length, 1);
  assert.equal(twoPresentOneThought.primary?.text, '林汐：窗边很暖和');

  // Mobile maxChars=10 keeps prefixed text strictly <= 10 code points & preserves tie order
  const mobileMulti = pickRepresentativeBubble(
    [
      { id: 'first', name: '林汐', mood_whisper: '窗外的风轻轻吹着心情很平静' },
      { id: 'second', name: '苏晚', mood_whisper: '想泡一壶花草茶' },
      { id: 'third', name: '米娅', sleep_state: 'asleep' },
    ],
    { maxChars: 10 },
  );
  assert.deepEqual(
    mobileMulti.items.map((it) => it.charId),
    ['first', 'second', 'third'],
  );
  for (const it of mobileMulti.items) {
    assert.ok(Array.from(it.text).length <= 10, `Expected <= 10 chars, got "${it.text}"`);
  }
  assert.equal(mobileMulti.items[2]?.text, '米娅：zZ 安睡中');
});

test('selectThoughtBubble supports remaining_ms transit fallback when arrive_at is omitted', () => {
  const active = selectThoughtBubble(
    {
      id: 'c1',
      name: '林溪',
      transit: { to_room_name: '书房', remaining_ms: 2300 },
    },
    { scope: 'l2' },
  );
  assert.equal(active?.kind, 'walking');
  assert.equal(active?.text, '去往 书房 · 3s');

  const expired = selectThoughtBubble(
    {
      id: 'c1',
      name: '林溪',
      activity_text: '翻书',
      transit: { to_room_name: '书房', remaining_ms: 0 },
    },
    { scope: 'l2' },
  );
  assert.equal(expired?.kind, 'activity');
  assert.equal(expired?.text, '翻书');
});

test('computeBubblePlacement handles L1/L2 top flip and horizontal edge alignment', () => {
  // L1 defaults: home (10.5, 22), cafe (89.5, 21), park (83.5, 52), bookstore (44.5, 80)
  assert.deepEqual(computeBubblePlacement(10.5, 22, 'l1'), {
    vertical: 'bottom',
    horizontal: 'start',
  });
  assert.deepEqual(computeBubblePlacement(89.5, 21, 'l1'), {
    vertical: 'bottom',
    horizontal: 'end',
  });
  assert.deepEqual(computeBubblePlacement(83.5, 52, 'l1'), {
    vertical: 'top',
    horizontal: 'end',
  });
  assert.deepEqual(computeBubblePlacement(44.5, 80, 'l1'), {
    vertical: 'top',
    horizontal: 'center',
  });

  // L1 exact vertical threshold y <= 26
  assert.equal(computeBubblePlacement(50, 26, 'l1').vertical, 'bottom');
  assert.equal(computeBubblePlacement(50, 26.1, 'l1').vertical, 'top');

  // L2 home 2f bedrooms (y = 28) & kitchen (y = 30) flip downward; living (y = 52) stays upward
  assert.deepEqual(computeBubblePlacement(34, 28, 'l2'), {
    vertical: 'bottom',
    horizontal: 'center',
  });
  assert.deepEqual(computeBubblePlacement(73, 28, 'l2'), {
    vertical: 'bottom',
    horizontal: 'center',
  });
  assert.deepEqual(computeBubblePlacement(73, 30, 'l2'), {
    vertical: 'bottom',
    horizontal: 'center',
  });
  assert.deepEqual(computeBubblePlacement(27, 52, 'l2'), {
    vertical: 'top',
    horizontal: 'center',
  });

  // L2 exact vertical threshold y <= 32 & horizontal thresholds x <= 24 / x >= 76
  assert.equal(computeBubblePlacement(50, 32, 'l2').vertical, 'bottom');
  assert.equal(computeBubblePlacement(50, 32.1, 'l2').vertical, 'top');
  assert.equal(computeBubblePlacement(24, 50, 'l2').horizontal, 'start');
  assert.equal(computeBubblePlacement(24.1, 50, 'l2').horizontal, 'center');
  assert.equal(computeBubblePlacement(75.9, 50, 'l2').horizontal, 'center');
  assert.equal(computeBubblePlacement(76, 50, 'l2').horizontal, 'end');

  // Non-finite fallback
  assert.deepEqual(computeBubblePlacement(Number.NaN, Number.POSITIVE_INFINITY, 'l2'), {
    vertical: 'top',
    horizontal: 'center',
  });
});
