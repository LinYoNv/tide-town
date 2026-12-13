import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildContactPreview,
  formatContactLocation,
  hasContactAttention,
  normalizeUnreadCount,
  parsePhoneTimestampMs,
  pickLatestPhoneTimestamp,
  resolveGroupSectionPlacement,
  sortPhoneContacts,
  type PhoneContactSortEntry,
} from './phoneListHelpers.ts';

test('parsePhoneTimestampMs parses valid ISO timestamps across timezones and rejects invalid inputs', () => {
  const utcMs = parsePhoneTimestampMs('2026-12-13T00:35:00Z');
  const cnMs = parsePhoneTimestampMs('2026-12-13T08:35:00+08:00');
  const cnNoColonMs = parsePhoneTimestampMs('2026-12-13T08:35:00+0800');
  const microMs = parsePhoneTimestampMs('2026-12-13T00:35:00.000000z');

  assert.equal(typeof utcMs, 'number');
  assert.equal(cnMs, utcMs);
  assert.equal(cnNoColonMs, utcMs);
  assert.equal(microMs, utcMs);

  assert.notEqual(parsePhoneTimestampMs('2026-12-13 08:35:00'), null);
  assert.notEqual(parsePhoneTimestampMs('2026-12-13'), null);
  assert.notEqual(parsePhoneTimestampMs('2024-02-29T12:00:00Z'), null);

  // Invalid / malformed / calendar-rollover / out-of-range cases
  assert.equal(parsePhoneTimestampMs(null), null);
  assert.equal(parsePhoneTimestampMs(undefined), null);
  assert.equal(parsePhoneTimestampMs(''), null);
  assert.equal(parsePhoneTimestampMs('   '), null);
  assert.equal(parsePhoneTimestampMs('not-a-timestamp'), null);
  assert.equal(parsePhoneTimestampMs('2026-02-30T10:00:00Z'), null);
  assert.equal(parsePhoneTimestampMs('2025-02-29T10:00:00Z'), null);
  assert.equal(parsePhoneTimestampMs('2026-13-01T00:00:00Z'), null);
  assert.equal(parsePhoneTimestampMs('2026-12-13T24:00:00Z'), null);
  assert.equal(parsePhoneTimestampMs('2026-12-13T10:60:00Z'), null);
  assert.equal(parsePhoneTimestampMs('2026-12-13T10:00:00+25:00'), null);
  assert.equal(parsePhoneTimestampMs('1734000000'), null);
});

test('pickLatestPhoneTimestamp returns the latest valid instant and ignores invalid candidates', () => {
  assert.equal(
    pickLatestPhoneTimestamp('2026-12-12T14:46:00+08:00', '2026-12-13T08:35:00+08:00'),
    '2026-12-13T08:35:00+08:00',
  );
  assert.equal(
    pickLatestPhoneTimestamp('2026-12-13T08:35:00+08:00', '2026-12-13T00:10:00Z'),
    '2026-12-13T08:35:00+08:00',
  );
  assert.equal(
    pickLatestPhoneTimestamp('not-valid', null, undefined, ' 2026-12-13T08:35:00Z '),
    '2026-12-13T08:35:00Z',
  );
  assert.equal(pickLatestPhoneTimestamp(null, undefined, '', '2026-02-30T00:00:00Z'), null);
});

test('sortPhoneContacts puts unread and remote proactive contacts first, then sorts by recency and original order', () => {
  const input: PhoneContactSortEntry<string>[] = [
    {
      item: 'char_read_yesterday',
      unreadCount: 0,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: '2026-12-12T14:46:00+08:00',
    },
    {
      item: 'char_no_msg_first',
      unreadCount: 0,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: null,
    },
    {
      item: 'char_unread_today',
      unreadCount: 1,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: '2026-12-13T08:35:00+08:00',
    },
    {
      item: 'char_read_today_newer',
      unreadCount: 0,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: '2026-12-13T09:10:00+08:00',
    },
    {
      item: 'char_unread_older',
      unreadCount: 3,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: '2026-12-11T22:00:00+08:00',
    },
    {
      item: 'char_proactive_remote',
      unreadCount: 0,
      hasProactiveHint: true,
      sameRoom: false,
      lastMessageAt: '2026-12-13T08:50:00+08:00',
    },
    {
      item: 'char_no_msg_second',
      unreadCount: 0,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: 'invalid-date',
    },
  ];

  const snapshot = [...input];
  const sorted = sortPhoneContacts(input);

  // Input array must never be mutated
  assert.deepEqual(
    input.map((e) => e.item),
    snapshot.map((e) => e.item),
  );

  // Expected order:
  // Attention tier (sorted by timestamp desc):
  //   1. char_proactive_remote (08:50)
  //   2. char_unread_today (08:35)
  //   3. char_unread_older (12-11 22:00)
  // Regular tier (sorted by timestamp desc, then no-message in original order):
  //   4. char_read_today_newer (09:10)
  //   5. char_read_yesterday (12-12 14:46)
  //   6. char_no_msg_first (null, original index 1)
  //   7. char_no_msg_second (invalid-date -> null, original index 6)
  assert.deepEqual(
    sorted.map((e) => e.item),
    [
      'char_proactive_remote',
      'char_unread_today',
      'char_unread_older',
      'char_read_today_newer',
      'char_read_yesterday',
      'char_no_msg_first',
      'char_no_msg_second',
    ],
  );
});

test('sortPhoneContacts handles same-room boundaries, missing/invalid timestamps, and negative/NaN unread counts', () => {
  const input: PhoneContactSortEntry<string>[] = [
    {
      item: 'same_room_stale_proactive',
      unreadCount: 0,
      hasProactiveHint: true, // ignored because sameRoom is true
      sameRoom: true,
      lastMessageAt: '2026-12-12T10:00:00Z',
    },
    {
      item: 'same_room_with_unread',
      unreadCount: 2, // still prioritized so unread badge is never buried
      hasProactiveHint: false,
      sameRoom: true,
      lastMessageAt: '2026-12-12T08:00:00Z',
    },
    {
      item: 'unread_without_ts_a',
      unreadCount: 1,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: null,
    },
    {
      item: 'unread_without_ts_b',
      unreadCount: 5,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: '2026-02-30T10:00:00Z',
    },
    {
      item: 'negative_unread',
      unreadCount: -3,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: '2026-12-13T12:00:00Z',
    },
    {
      item: 'nan_unread',
      unreadCount: Number.NaN,
      hasProactiveHint: false,
      sameRoom: false,
      lastMessageAt: '2026-12-13T11:00:00Z',
    },
  ];

  assert.equal(
    hasContactAttention({ unreadCount: 0, hasProactiveHint: true, sameRoom: true }),
    false,
  );
  assert.equal(
    hasContactAttention({ unreadCount: 1, hasProactiveHint: false, sameRoom: true }),
    true,
  );
  assert.equal(normalizeUnreadCount(-1), 0);
  assert.equal(normalizeUnreadCount(Number.NaN), 0);
  assert.equal(normalizeUnreadCount(2.9), 2);

  const sorted = sortPhoneContacts(input);
  assert.deepEqual(
    sorted.map((e) => e.item),
    [
      'same_room_with_unread',
      'unread_without_ts_a',
      'unread_without_ts_b',
      'negative_unread',
      'nan_unread',
      'same_room_stale_proactive',
    ],
  );
});

test('resolveGroupSectionPlacement covers hidden, pinned_top, and separate_section cases', () => {
  // Fewer than 2 characters -> always hidden, even with stale unread count
  assert.equal(
    resolveGroupSectionPlacement({ enabledCharacterCount: 0, groupUnreadCount: 0 }),
    'hidden',
  );
  assert.equal(
    resolveGroupSectionPlacement({ enabledCharacterCount: 1, groupUnreadCount: 3 }),
    'hidden',
  );
  assert.equal(
    resolveGroupSectionPlacement({ enabledCharacterCount: Number.NaN, groupUnreadCount: 1 }),
    'hidden',
  );

  // 2+ characters with unread -> pinned above private contacts
  assert.equal(
    resolveGroupSectionPlacement({ enabledCharacterCount: 2, groupUnreadCount: 1 }),
    'pinned_top',
  );
  assert.equal(
    resolveGroupSectionPlacement({ enabledCharacterCount: 5, groupUnreadCount: 99 }),
    'pinned_top',
  );

  // 2+ characters without unread (or invalid/negative unread) -> standalone separate section
  assert.equal(
    resolveGroupSectionPlacement({ enabledCharacterCount: 2, groupUnreadCount: 0 }),
    'separate_section',
  );
  assert.equal(
    resolveGroupSectionPlacement({ enabledCharacterCount: 4, groupUnreadCount: -2 }),
    'separate_section',
  );
  assert.equal(
    resolveGroupSectionPlacement({ enabledCharacterCount: 4, groupUnreadCount: Number.NaN }),
    'separate_section',
  );
});

test('formatContactLocation formats place and room concisely without duplication', () => {
  assert.equal(
    formatContactLocation({ placeName: '潮汐咖啡馆', roomName: '靠窗卡座', worldName: '潮汐小镇' }),
    '潮汐咖啡馆 · 靠窗卡座',
  );
  assert.equal(
    formatContactLocation({ placeName: '客厅', roomName: '客厅', worldName: '潮汐小镇' }),
    '客厅',
  );
  assert.equal(
    formatContactLocation({ placeName: null, roomName: '书房', worldName: '潮汐小镇' }),
    '书房',
  );
  assert.equal(
    formatContactLocation({ placeName: '海边长椅', roomName: null, worldName: '潮汐小镇' }),
    '海边长椅',
  );
  assert.equal(
    formatContactLocation({ placeName: '', roomName: '', worldName: '星光学院' }),
    '星光学院',
  );
  assert.equal(formatContactLocation({}), '小镇');
});

test('buildContactPreview differentiates same-room history view from remote active preview', () => {
  assert.deepEqual(
    buildContactPreview({
      sameRoom: true,
      summaryHasMessage: true,
      summarySenderType: 'user',
      summaryExcerpt: '今晚吃什么？',
      loadingSummaries: false,
    }),
    {
      prefix: '私聊记录',
      text: '你：今晚吃什么？',
      isMutedFallback: false,
    },
  );

  assert.deepEqual(
    buildContactPreview({
      sameRoom: true,
      summaryHasMessage: false,
      loadingSummaries: false,
      activityText: '正在泡茶',
    }),
    {
      text: '查看私聊记录 · 当前同处一室',
      isMutedFallback: true,
    },
  );

  assert.deepEqual(
    buildContactPreview({
      sameRoom: false,
      proactivePreview: '刚烤好饼干啦',
      summaryHasMessage: true,
      summarySenderType: 'character',
      summaryExcerpt: '旧消息',
      loadingSummaries: false,
    }),
    {
      text: '刚烤好饼干啦',
      isMutedFallback: false,
    },
  );

  assert.deepEqual(
    buildContactPreview({
      sameRoom: false,
      summaryHasMessage: true,
      summarySenderType: 'character',
      summaryExcerpt: '',
      loadingSummaries: false,
    }),
    {
      text: '[图片]',
      isMutedFallback: false,
    },
  );

  assert.deepEqual(
    buildContactPreview({
      sameRoom: false,
      summaryHasMessage: false,
      loadingSummaries: true,
      activityText: '看海',
    }),
    {
      text: '加载最近消息…',
      isMutedFallback: true,
    },
  );

  assert.deepEqual(
    buildContactPreview({
      sameRoom: false,
      summaryHasMessage: false,
      loadingSummaries: false,
      activityText: '',
      shortBio: '温柔的邻家女孩',
    }),
    {
      text: '温柔的邻家女孩',
      isMutedFallback: true,
    },
  );
});
