import assert from 'node:assert/strict';
import test from 'node:test';
import {
  applyMentionSelection,
  clearChatDraft,
  clearPendingSendDraft,
  detectActiveMention,
  filterMentionCandidates,
  formatStorybookDateBookmark,
  getChatDraftKey,
  getLocalDateKey,
  getPendingSendDraftKey,
  loadChatDraft,
  loadPendingSendDraft,
  mergeRecoveredDraft,
  saveChatDraft,
  savePendingSendDraft,
  type MinimalStorageLike,
} from './chatDrafts.ts';
import { buildHighlightedSnippetParts } from './chatSearchHighlight.ts';

function createMemoryStorage(): MinimalStorageLike & { data: Map<string, string> } {
  const data = new Map<string, string>();
  return {
    data,
    getItem(key: string): string | null {
      return data.has(key) ? (data.get(key) ?? null) : null;
    },
    setItem(key: string, value: string): void {
      data.set(key, value);
    },
    removeItem(key: string): void {
      data.delete(key);
    },
  };
}

test('draft storage saves, isolates rooms, preserves verbatim whitespace and full length, and handles quota errors safely', () => {
  const store = createMemoryStorage();
  assert.equal(getChatDraftKey('room:cafe'), 'rp_town_chat_draft:room:cafe');

  // Empty / missing draft returns empty string
  assert.equal(loadChatDraft('room:cafe', store), '');
  assert.equal(loadChatDraft('', store), '');

  // Preserves leading/trailing spaces & newlines verbatim (never .trim())
  const rawDraft = '  第一行\n\n  待会儿去海边走走吗？   ';
  assert.equal(saveChatDraft('room:cafe', rawDraft, store), true);
  assert.equal(saveChatDraft('phone:group', '今晚吃什么', store), true);

  assert.equal(loadChatDraft('room:cafe', store), rawDraft);
  assert.equal(loadChatDraft('phone:group', store), '今晚吃什么');

  // Clearing one room does not affect other rooms
  clearChatDraft('room:cafe', store);
  assert.equal(loadChatDraft('room:cafe', store), '');
  assert.equal(store.data.has(getChatDraftKey('room:cafe')), false);
  assert.equal(loadChatDraft('phone:group', store), '今晚吃什么');

  // Saving empty string also removes key
  assert.equal(saveChatDraft('phone:group', '', store), true);
  assert.equal(store.data.has(getChatDraftKey('phone:group')), false);

  // Preserves long drafts (> 8000 chars) in full without silent truncation
  const longDraft = `  ${'字'.repeat(12500)}  `;
  assert.equal(saveChatDraft('room:long', longDraft, store), true);
  assert.equal(loadChatDraft('room:long', store), longDraft);
  assert.equal(loadChatDraft('room:long', store).length, 12504);

  // Empty roomKey or null storage never throws and returns false
  assert.equal(saveChatDraft('', 'ignored', store), false);
  assert.equal(store.data.has('rp_town_chat_draft:'), false);
  assert.equal(saveChatDraft('room:null', 'ignored', null), false);
  assert.equal(loadChatDraft('room:null', null), '');

  // Throwing storage (e.g. QuotaExceededError / private mode) fails safely and reports false
  const throwingStore: MinimalStorageLike = {
    getItem() {
      throw new Error('blocked');
    },
    setItem() {
      throw new Error('QuotaExceededError');
    },
    removeItem() {
      throw new Error('blocked');
    },
  };
  assert.equal(saveChatDraft('room:err', 'hi', throwingStore), false);
  assert.doesNotThrow(() => clearChatDraft('room:err', throwingStore));
  assert.equal(loadChatDraft('room:err', throwingStore), '');
});

test('pending-send snapshots isolate rooms, preserve verbatim text, guard clear by attemptId, and handle corrupt/quota storage', () => {
  const store = createMemoryStorage();
  assert.equal(getPendingSendDraftKey('room:living'), 'rp_town_chat_pending_send:room:living');
  assert.equal(loadPendingSendDraft('room:living', store), null);
  assert.equal(loadPendingSendDraft('', store), null);

  // Save inflight snapshot preserving leading/trailing whitespace & long content verbatim
  const rawMsg = '  晚饭想吃火锅\n  记得买冻豆腐！  ';
  assert.equal(
    savePendingSendDraft(
      'room:living',
      {
        attemptId: 'att-1',
        text: rawMsg,
        status: 'inflight',
        savedAt: 1700000000000,
      },
      store,
    ),
    true,
  );
  assert.equal(
    savePendingSendDraft(
      'room:cafe',
      {
        attemptId: 'att-cafe-1',
        text: '来一杯冰美式',
        status: 'failed',
        errorMessage: '网络超时',
        savedAt: 1700000000500,
      },
      store,
    ),
    true,
  );

  assert.deepEqual(loadPendingSendDraft('room:living', store), {
    attemptId: 'att-1',
    text: rawMsg,
    status: 'inflight',
    errorMessage: undefined,
    savedAt: 1700000000000,
  });
  assert.deepEqual(loadPendingSendDraft('room:cafe', store), {
    attemptId: 'att-cafe-1',
    text: '来一杯冰美式',
    status: 'failed',
    errorMessage: '网络超时',
    savedAt: 1700000000500,
  });

  // Transition to failed status in room:living without touching room:cafe
  assert.equal(
    savePendingSendDraft(
      'room:living',
      {
        attemptId: 'att-1',
        text: rawMsg,
        status: 'failed',
        errorMessage: '服务器连接中断',
        savedAt: 1700000001000,
      },
      store,
    ),
    true,
  );
  assert.equal(loadPendingSendDraft('room:living', store)?.status, 'failed');
  assert.equal(loadPendingSendDraft('room:living', store)?.errorMessage, '服务器连接中断');
  assert.equal(loadPendingSendDraft('room:living', store)?.text, rawMsg);

  // Guarded clear with wrong attemptId does NOT erase a newer snapshot
  assert.equal(clearPendingSendDraft('room:living', 'att-old', store), false);
  assert.equal(loadPendingSendDraft('room:living', store)?.attemptId, 'att-1');

  // Guarded clear with matching attemptId removes only that room's snapshot
  assert.equal(clearPendingSendDraft('room:living', 'att-1', store), true);
  assert.equal(loadPendingSendDraft('room:living', store), null);
  assert.equal(loadPendingSendDraft('room:cafe', store)?.attemptId, 'att-cafe-1');

  // Unconditional clear removes remaining room snapshot
  assert.equal(clearPendingSendDraft('room:cafe', undefined, store), true);
  assert.equal(loadPendingSendDraft('room:cafe', store), null);

  // Preserves > 8000-char pending-send message in full
  const veryLong = '长'.repeat(10000);
  assert.equal(
    savePendingSendDraft(
      'room:long',
      { attemptId: 'att-long', text: veryLong, status: 'failed', savedAt: 1 },
      store,
    ),
    true,
  );
  assert.equal(loadPendingSendDraft('room:long', store)?.text, veryLong);

  // Corrupt or invalid JSON fails safely to null
  store.setItem(getPendingSendDraftKey('room:corrupt'), '{bad json');
  assert.equal(loadPendingSendDraft('room:corrupt', store), null);
  store.setItem(
    getPendingSendDraftKey('room:invalid'),
    JSON.stringify({ attemptId: 'a', text: '', status: 'failed' }),
  );
  assert.equal(loadPendingSendDraft('room:invalid', store), null);
  store.setItem(
    getPendingSendDraftKey('room:badstatus'),
    JSON.stringify({ attemptId: 'a', text: 'hi', status: 'unknown' }),
  );
  assert.equal(loadPendingSendDraft('room:badstatus', store), null);

  // Throwing / null storage fails safely
  const throwingStore: MinimalStorageLike = {
    getItem() {
      throw new Error('blocked');
    },
    setItem() {
      throw new Error('QuotaExceededError');
    },
    removeItem() {
      throw new Error('blocked');
    },
  };
  assert.equal(
    savePendingSendDraft(
      'room:err',
      { attemptId: 'a', text: 'hi', status: 'inflight', savedAt: 1 },
      throwingStore,
    ),
    false,
  );
  assert.equal(clearPendingSendDraft('room:err', 'a', throwingStore), false);
  assert.equal(loadPendingSendDraft('room:err', throwingStore), null);
  assert.equal(loadPendingSendDraft('room:err', null), null);
});

test('mergeRecoveredDraft preserves verbatim text and merges without clobbering newer drafts', () => {
  assert.equal(mergeRecoveredDraft('  失败的消息  ', ''), '  失败的消息  ');
  assert.equal(mergeRecoveredDraft('', '  新草稿  '), '  新草稿  ');
  assert.equal(
    mergeRecoveredDraft('  第一段失败消息 ', ' 正在打的新草稿  '),
    '  第一段失败消息 \n 正在打的新草稿  ',
  );
  assert.equal(mergeRecoveredDraft('相同内容', '相同内容'), '相同内容');
});

test('detectActiveMention triggers cleanly and rejects emails, spaces, and overly long queries', () => {
  // Start of input
  assert.deepEqual(detectActiveMention('@', 1), { startIndex: 0, endIndex: 1, query: '' });
  assert.deepEqual(detectActiveMention('@林', 2), { startIndex: 0, endIndex: 2, query: '林' });

  // After whitespace, newline, tab, and CJK / bracket punctuation
  assert.deepEqual(detectActiveMention('早安 @苏', 5), { startIndex: 3, endIndex: 5, query: '苏' });
  assert.deepEqual(detectActiveMention('第一行\n@al', 7), { startIndex: 4, endIndex: 7, query: 'al' });
  assert.deepEqual(detectActiveMention('你好，@汐', 5), { startIndex: 3, endIndex: 5, query: '汐' });
  assert.deepEqual(detectActiveMention('快看！@', 4), { startIndex: 3, endIndex: 4, query: '' });
  assert.deepEqual(detectActiveMention('(@bob', 5), { startIndex: 1, endIndex: 5, query: 'bob' });

  // Mid-sentence caret detection
  assert.deepEqual(detectActiveMention('和 @al 一起去海边', 5), {
    startIndex: 2,
    endIndex: 5,
    query: 'al',
  });

  // Caret clamping
  assert.deepEqual(detectActiveMention('@ok', 99), { startIndex: 0, endIndex: 3, query: 'ok' });
  assert.equal(detectActiveMention('@ok', 0), null);

  // Reject emails & identifier prefixes before '@'
  assert.equal(detectActiveMention('foo@bar.com', 11), null);
  assert.equal(detectActiveMention('contact foo@bar', 15), null);
  assert.equal(detectActiveMention('user_1@test', 11), null);
  assert.equal(detectActiveMention('v1.0@beta', 9), null);
  assert.equal(detectActiveMention('my-name@host', 12), null);

  // Reject whitespace in query, nested '@', or > 24 chars
  assert.equal(detectActiveMention('@林汐 你好', 6), null);
  assert.equal(detectActiveMention('@a@b', 4), null);
  assert.equal(detectActiveMention(`@${'x'.repeat(25)}`, 26), null);
  assert.deepEqual(detectActiveMention(`@${'x'.repeat(24)}`, 25), {
    startIndex: 0,
    endIndex: 25,
    query: 'x'.repeat(24),
  });
});

test('filterMentionCandidates matches names and aliases case-insensitively', () => {
  const candidates = [
    { id: 'c1', name: '林汐', aliases: ['小汐', 'LinXi'] },
    { id: 'c2', name: '苏晚', aliases: ['晚晚'] },
    { id: 'c3', name: 'Alice' },
  ];

  assert.deepEqual(
    filterMentionCandidates(candidates, '').map((c) => c.id),
    ['c1', 'c2', 'c3'],
  );
  assert.deepEqual(
    filterMentionCandidates(candidates, '   ').map((c) => c.id),
    ['c1', 'c2', 'c3'],
  );
  assert.deepEqual(
    filterMentionCandidates(candidates, '林').map((c) => c.id),
    ['c1'],
  );
  assert.deepEqual(
    filterMentionCandidates(candidates, 'linxi').map((c) => c.id),
    ['c1'],
  );
  assert.deepEqual(
    filterMentionCandidates(candidates, '晚晚').map((c) => c.id),
    ['c2'],
  );
  assert.deepEqual(
    filterMentionCandidates(candidates, 'ALI').map((c) => c.id),
    ['c3'],
  );
  assert.deepEqual(filterMentionCandidates(candidates, '不存在'), []);
});

test('applyMentionSelection replaces active token, avoids double spaces, and returns exact caret', () => {
  const startMatch = detectActiveMention('@林', 2);
  assert.ok(startMatch);
  assert.deepEqual(applyMentionSelection('@林', startMatch, '林汐'), {
    nextText: '@林汐 ',
    nextCaret: 4,
  });

  // Mid-sentence where trailing text starts with a space -> avoid duplicate space
  const midText = '等会儿叫 @al 一起吃饭';
  const midMatch = detectActiveMention(midText, 8);
  assert.ok(midMatch);
  assert.deepEqual(applyMentionSelection(midText, midMatch, 'Alice'), {
    nextText: '等会儿叫 @Alice 一起吃饭',
    nextCaret: 12,
  });

  // Mid-sentence where trailing text does NOT start with a space
  const tightText = '你好@苏，吃了吗';
  const tightMatch = detectActiveMention(tightText, 4);
  assert.ok(tightMatch);
  assert.deepEqual(applyMentionSelection(tightText, tightMatch, '苏晚'), {
    nextText: '你好@苏晚 ，吃了吗',
    nextCaret: 6,
  });
});

test('getLocalDateKey and formatStorybookDateBookmark handle today, yesterday, same-year, cross-year, and timezones', () => {
  // UTC 2026-12-16T18:30:00Z is 2026-12-17 02:30 in Asia/Shanghai
  assert.equal(getLocalDateKey('2026-12-16T18:30:00Z', 'UTC'), '2026-12-16');
  assert.equal(getLocalDateKey('2026-12-16T18:30:00Z', 'Asia/Shanghai'), '2026-12-17');
  assert.equal(getLocalDateKey(null, 'Asia/Shanghai'), null);
  assert.equal(getLocalDateKey(undefined, 'Asia/Shanghai'), null);
  assert.equal(getLocalDateKey('not-a-date', 'Asia/Shanghai'), null);

  // Reference "now": 2026-12-17 14:00+08:00 (Thursday)
  const nowRef = new Date('2026-12-17T06:00:00Z');
  assert.equal(
    formatStorybookDateBookmark('2026-12-17', nowRef, 'Asia/Shanghai'),
    '今天 · 12月17日 周四',
  );
  assert.equal(
    formatStorybookDateBookmark('2026-12-16', nowRef, 'Asia/Shanghai'),
    '昨天 · 12月16日 周三',
  );
  assert.equal(
    formatStorybookDateBookmark('2026-12-12', nowRef, 'Asia/Shanghai'),
    '12月12日 · 周六',
  );
  assert.equal(
    formatStorybookDateBookmark('2025-12-12', nowRef, 'Asia/Shanghai'),
    '2025年12月12日 · 周五',
  );

  // Timezone rollover check: at 2026-12-16T20:00:00Z, it's Dec 17 in Shanghai but Dec 16 in UTC
  const rolloverNow = new Date('2026-12-16T20:00:00Z');
  assert.equal(
    formatStorybookDateBookmark('2026-12-17', rolloverNow, 'Asia/Shanghai'),
    '今天 · 12月17日 周四',
  );
  assert.equal(
    formatStorybookDateBookmark('2026-12-16', rolloverNow, 'UTC'),
    '今天 · 12月16日 周三',
  );

  // Malformed dateKey passes through safely
  assert.equal(formatStorybookDateBookmark('invalid-key', nowRef, 'Asia/Shanghai'), 'invalid-key');
});

test('buildHighlightedSnippetParts centers long matches, matches case-insensitively, and handles fallback/empty queries', () => {
  // Empty / whitespace query returns full normalized text in before
  assert.deepEqual(buildHighlightedSnippetParts('  你好\n  世界  ', ''), {
    prefix: '',
    before: '你好 世界',
    match: '',
    after: '',
    suffix: '',
  });
  assert.deepEqual(buildHighlightedSnippetParts('测试内容', '   '), {
    prefix: '',
    before: '测试内容',
    match: '',
    after: '',
    suffix: '',
  });

  // Case-insensitive match preserving original casing near start
  assert.deepEqual(buildHighlightedSnippetParts('Welcome to Tide Town cafe', 'tide town'), {
    prefix: '',
    before: 'Welcome to ',
    match: 'Tide Town',
    after: ' cafe',
    suffix: '',
  });

  // Centered snippet deep inside a long message with ellipsis on both sides
  const head = '前'.repeat(60);
  const tail = '后'.repeat(100);
  const longText = `${head}海风明信片${tail}`;
  const centered = buildHighlightedSnippetParts(longText, '海风明信片', {
    beforeChars: 10,
    afterChars: 12,
  });
  assert.equal(centered.prefix, '…');
  assert.equal(centered.before, '前'.repeat(10));
  assert.equal(centered.match, '海风明信片');
  assert.equal(centered.after, '后'.repeat(12));
  assert.equal(centered.suffix, '…');

  // Non-matching query truncates cleanly with suffix when exceeding fallbackMaxChars
  const noMatchLong = buildHighlightedSnippetParts('字'.repeat(80), '不存在', {
    fallbackMaxChars: 20,
  });
  assert.deepEqual(noMatchLong, {
    prefix: '',
    before: '字'.repeat(20),
    match: '',
    after: '',
    suffix: '…',
  });

  // Non-matching short query has no trailing ellipsis
  const noMatchShort = buildHighlightedSnippetParts('简短消息', '不存在', {
    fallbackMaxChars: 20,
  });
  assert.deepEqual(noMatchShort, {
    prefix: '',
    before: '简短消息',
    match: '',
    after: '',
    suffix: '',
  });
});
