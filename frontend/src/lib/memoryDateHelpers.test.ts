import assert from 'node:assert/strict';
import test from 'node:test';
import {
  formatLocalDateFromIso,
  isValidIsoDateString,
  normalizeEventTimeForInput,
  resolveMemoryDateBadge,
  validateEventTimeInput,
} from './memoryDateHelpers.ts';

test('isValidIsoDateString accepts real Gregorian YYYY-MM-DD dates and rejects invalid dates/formats', () => {
  assert.equal(isValidIsoDateString('2026-12-21'), true);
  assert.equal(isValidIsoDateString('2024-02-29'), true);
  assert.equal(isValidIsoDateString('2000-02-29'), true);
  assert.equal(isValidIsoDateString('2026-04-30'), true);

  // Impossible calendar dates (must not roll over like Date)
  assert.equal(isValidIsoDateString('2026-02-29'), false);
  assert.equal(isValidIsoDateString('1900-02-29'), false);
  assert.equal(isValidIsoDateString('2026-02-30'), false);
  assert.equal(isValidIsoDateString('2026-04-31'), false);
  assert.equal(isValidIsoDateString('2026-13-01'), false);
  assert.equal(isValidIsoDateString('2026-00-10'), false);
  assert.equal(isValidIsoDateString('2026-12-00'), false);
  assert.equal(isValidIsoDateString('0000-01-01'), false);

  // Non-ISO / padded / timestamp shapes
  assert.equal(isValidIsoDateString('2026/12/21'), false);
  assert.equal(isValidIsoDateString('2026-1-5'), false);
  assert.equal(isValidIsoDateString(' 2026-12-21 '), false);
  assert.equal(isValidIsoDateString('2026-12-21T00:00:00Z'), false);
  assert.equal(isValidIsoDateString(''), false);
});

test('formatLocalDateFromIso converts UTC midnight-crossover timestamps accurately per timeZone', () => {
  // 2026-12-20T18:30:00Z is 2026-12-21 02:30:00 in Asia/Shanghai (UTC+8)
  assert.equal(formatLocalDateFromIso('2026-12-20T18:30:00Z', 'Asia/Shanghai'), '2026-12-21');
  assert.equal(formatLocalDateFromIso('2026-12-20T18:30:00Z', 'UTC'), '2026-12-20');
  assert.equal(formatLocalDateFromIso('2026-12-20T18:30:00.123456Z', 'Asia/Shanghai'), '2026-12-21');
  assert.equal(formatLocalDateFromIso('2026-12-20T18:30:00+00:00', 'Asia/Shanghai'), '2026-12-21');

  // Explicit positive offset converted back to UTC / west-of-UTC zones
  assert.equal(formatLocalDateFromIso('2026-12-21T02:30:00+08:00', 'UTC'), '2026-12-20');
  assert.equal(formatLocalDateFromIso('2026-12-21T02:30:00+08:00', 'America/Los_Angeles'), '2026-12-20');
  assert.equal(formatLocalDateFromIso('2026-12-21T02:30:00+08:00', 'Asia/Shanghai'), '2026-12-21');

  // Default runtime local timezone matches local Date getters
  const sampleIso = '2026-12-20T18:30:00Z';
  const dt = new Date(sampleIso);
  const expectedLocal = `${String(dt.getFullYear()).padStart(4, '0')}-${String(dt.getMonth() + 1).padStart(2, '0')}-${String(dt.getDate()).padStart(2, '0')}`;
  assert.equal(formatLocalDateFromIso(sampleIso), expectedLocal);
});

test('formatLocalDateFromIso preserves pure YYYY-MM-DD without west-of-UTC drift and handles fallbacks/invalid values', () => {
  // Pure calendar dates must never shift backward in western time zones
  assert.equal(formatLocalDateFromIso('2026-12-21', 'America/Los_Angeles'), '2026-12-21');
  assert.equal(formatLocalDateFromIso('2026-12-21', 'Pacific/Honolulu'), '2026-12-21');
  assert.equal(formatLocalDateFromIso('  2026-12-21  ', 'America/New_York'), '2026-12-21');

  // Floating wall-clock datetime without timezone offset keeps its date
  assert.equal(formatLocalDateFromIso('2026-12-21T01:30:00', 'America/Los_Angeles'), '2026-12-21');

  // Invalid timestamp with valid YYYY-MM-DD prefix degrades to prefix
  assert.equal(formatLocalDateFromIso('2026-12-21T99:99:99Z', 'Asia/Shanghai'), '2026-12-21');
  assert.equal(formatLocalDateFromIso('2026-12-21 (上午)', 'Asia/Shanghai'), '2026-12-21');

  // Empty, whitespace, invalid calendar dates, and non-ISO formats return ""
  assert.equal(formatLocalDateFromIso(null), '');
  assert.equal(formatLocalDateFromIso(undefined), '');
  assert.equal(formatLocalDateFromIso(''), '');
  assert.equal(formatLocalDateFromIso('   '), '');
  assert.equal(formatLocalDateFromIso('2026-02-30', 'Asia/Shanghai'), '');
  assert.equal(formatLocalDateFromIso('2026-02-30T10:00:00Z', 'Asia/Shanghai'), '');
  assert.equal(formatLocalDateFromIso('2026/12/21', 'Asia/Shanghai'), '');
  assert.equal(formatLocalDateFromIso('2026-12-210', 'Asia/Shanghai'), '');
  assert.equal(formatLocalDateFromIso('not-a-date', 'Asia/Shanghai'), '');
});

test('resolveMemoryDateBadge enforces diary_date > event_time > created_at priority and falls back across blank values', () => {
  // diary_date takes highest priority
  assert.deepEqual(
    resolveMemoryDateBadge(
      {
        diary_date: '2026-12-19',
        event_time: '2026-12-20',
        created_at: '2026-12-20T18:30:00Z',
      },
      'Asia/Shanghai',
    ),
    {
      text: '2026-12-19',
      kind: 'diary',
      title: '日记日期：2026-12-19',
    },
  );

  // event_time beats created_at and handles ISO timestamps
  assert.deepEqual(
    resolveMemoryDateBadge(
      {
        diary_date: null,
        event_time: '2026-12-20T18:30:00Z',
        created_at: '2026-12-18T00:00:00Z',
      },
      'Asia/Shanghai',
    ),
    {
      text: '2026-12-21',
      kind: 'event',
      title: '事件日期：2026-12-21',
    },
  );

  // Whitespace-only event_time falls back to created_at (formatted in local TZ, fixing UTC 00:00-08:00 off-by-one)
  assert.deepEqual(
    resolveMemoryDateBadge(
      {
        diary_date: '   ',
        event_time: '   ',
        created_at: '2026-12-20T18:30:00Z',
      },
      'Asia/Shanghai',
    ),
    {
      text: '2026-12-21',
      kind: 'created',
      title: '记录日期：2026-12-21',
    },
  );

  // Same UTC timestamp under UTC stays 2026-12-20
  assert.deepEqual(
    resolveMemoryDateBadge(
      {
        event_time: '',
        created_at: '2026-12-20T18:30:00Z',
      },
      'UTC',
    ),
    {
      text: '2026-12-20',
      kind: 'created',
      title: '记录日期：2026-12-20',
    },
  );

  // All missing or invalid returns null
  assert.equal(
    resolveMemoryDateBadge(
      { diary_date: null, event_time: '2026-02-30', created_at: 'invalid' },
      'Asia/Shanghai',
    ),
    null,
  );
});

test('normalizeEventTimeForInput formats valid YYYY-MM-DD and ISO timestamps for <input type="date">', () => {
  assert.equal(normalizeEventTimeForInput('2026-12-21', 'America/Los_Angeles'), '2026-12-21');
  assert.equal(normalizeEventTimeForInput('2026-12-20T18:30:00Z', 'Asia/Shanghai'), '2026-12-21');
  assert.equal(normalizeEventTimeForInput('2026-12-20T18:30:00Z', 'UTC'), '2026-12-20');
  assert.equal(normalizeEventTimeForInput(null), '');
  assert.equal(normalizeEventTimeForInput(undefined), '');
  assert.equal(normalizeEventTimeForInput('   '), '');
  assert.equal(normalizeEventTimeForInput('2026-02-30'), '');
  assert.equal(normalizeEventTimeForInput('2026/12/21'), '');
  assert.equal(normalizeEventTimeForInput('下周三'), '');
});

test('validateEventTimeInput normalizes blank to null, accepts valid YYYY-MM-DD, and rejects invalid dates', () => {
  assert.deepEqual(validateEventTimeInput(''), { ok: true, value: null });
  assert.deepEqual(validateEventTimeInput('   '), { ok: true, value: null });
  assert.deepEqual(validateEventTimeInput('2026-12-21'), { ok: true, value: '2026-12-21' });
  assert.deepEqual(validateEventTimeInput(' 2024-02-29 '), { ok: true, value: '2024-02-29' });

  for (const invalid of [
    '2026-02-30',
    '2026-02-29',
    '2026-13-01',
    '2026/12/21',
    '2026-1-5',
    '2026-12-21T10:00:00Z',
    '昨天',
  ]) {
    const res = validateEventTimeInput(invalid);
    assert.equal(res.ok, false, `expected ${invalid} to be rejected`);
    if (!res.ok) {
      assert.equal(res.error, '日期标签格式无效，请选择有效日期（YYYY-MM-DD）');
    }
  }
});
