import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_AIR_MAX_BOT_CHAIN,
  StreamDraftRegistry,
  applyActiveSnapshotToTimeline,
  markPreSnapshotClosedDrafts,
  normalizeAirRelayConfig,
  prepareTimelineForInterruptSend,
  upsertPersistedMessage,
  type ParsedPersistedMessage,
} from './chatStreamMerge.ts';
import type { ActiveChatGenerationsResponse, TimelineMessage } from './types.ts';

function makeMsg(overrides: Partial<TimelineMessage> & { id: number }): TimelineMessage {
  return {
    seq: overrides.id > 0 ? overrides.id : 0,
    channel: 'in_person',
    room_key: 'room:living_room',
    room_id: 'living_room',
    sender_type: 'character',
    sender_id: 'char_linxi',
    visible_char_ids: ['char_linxi', 'char_baitao'],
    content: '',
    attachments: [],
    thought_content: null,
    created_at: '2026-12-10T08:00:00.000Z',
    _streaming: false,
    _pending: false,
    ...overrides,
  };
}

function makeParsed(
  msg: TimelineMessage,
  opts?: { hasExplicitContent?: boolean; hasExplicitThought?: boolean },
): ParsedPersistedMessage {
  return {
    message: msg,
    hasExplicitContent: opts?.hasExplicitContent ?? true,
    hasExplicitThought: opts?.hasExplicitThought ?? false,
  };
}

test('normalizeAirRelayConfig applies defaults, preserves 0..4, clamps out-of-range, and ignores booleans for chain', () => {
  assert.deepEqual(normalizeAirRelayConfig(undefined), {
    air_max_bot_chain: DEFAULT_AIR_MAX_BOT_CHAIN,
    air_allow_banter: true,
    air_followup_mode: 'judge',
  });

  assert.deepEqual(
    normalizeAirRelayConfig({
      air_max_bot_chain: 4,
      air_allow_banter: false,
      air_followup_mode: 'rule',
    }),
    {
      air_max_bot_chain: 4,
      air_allow_banter: false,
      air_followup_mode: 'rule',
    },
  );

  assert.deepEqual(
    normalizeAirRelayConfig({
      air_max_bot_chain: 0,
      air_allow_banter: 'false',
      air_followup_mode: 'unknown_mode',
    }),
    {
      air_max_bot_chain: 0,
      air_allow_banter: false,
      air_followup_mode: 'judge',
    },
  );

  // Clamping & rejecting boolean/float values for integer chain limit
  assert.equal(normalizeAirRelayConfig({ air_max_bot_chain: -3 }).air_max_bot_chain, 0);
  assert.equal(normalizeAirRelayConfig({ air_max_bot_chain: 9 }).air_max_bot_chain, 4);
  assert.equal(normalizeAirRelayConfig({ air_max_bot_chain: true }).air_max_bot_chain, 2);
  assert.equal(normalizeAirRelayConfig({ air_max_bot_chain: 1.5 }).air_max_bot_chain, 2);
});

test('upsertPersistedMessage keeps same-character A -> B -> A bubbles completely independent in one turn', () => {
  const userMsg = makeMsg({
    id: 100,
    seq: 100,
    sender_type: 'user',
    sender_id: 'user',
    content: '今天吃什么好呀？',
  });

  // 1. Character A streams bubble #1 (tempId = -2) and persists as id = 101
  let timeline: TimelineMessage[] = [
    userMsg,
    makeMsg({
      id: -2,
      seq: 0,
      sender_id: 'char_linxi',
      content: '我想吃番茄鸡蛋面！',
      thought_content: '第一条心声',
      _streaming: true,
    }),
  ];
  timeline = upsertPersistedMessage(
    timeline,
    makeParsed(
      makeMsg({
        id: 101,
        seq: 101,
        sender_id: 'char_linxi',
        content: '我想吃番茄鸡蛋面！',
        thought_content: '第一条心声',
      }),
      { hasExplicitThought: true },
    ),
    -2,
  );

  // 2. Character B streams bubble #2 (tempId = -3) and persists as id = 102
  timeline = [
    ...timeline,
    makeMsg({
      id: -3,
      seq: 0,
      sender_id: 'char_baitao',
      content: '林汐你昨天刚吃过面条呢～',
      _streaming: true,
    }),
  ];
  timeline = upsertPersistedMessage(
    timeline,
    makeParsed(
      makeMsg({
        id: 102,
        seq: 102,
        sender_id: 'char_baitao',
        content: '林汐你昨天刚吃过面条呢～',
      }),
    ),
    -3,
  );

  // 3. Character A banter follow-up streams bubble #3 (tempId = -4) and persists as id = 103
  timeline = [
    ...timeline,
    makeMsg({
      id: -4,
      seq: 0,
      sender_id: 'char_linxi',
      content: '那加个荷包蛋就不算重复啦！',
      thought_content: '第二条回嘴心声',
      _streaming: true,
    }),
  ];
  timeline = upsertPersistedMessage(
    timeline,
    makeParsed(
      makeMsg({
        id: 103,
        seq: 103,
        sender_id: 'char_linxi',
        content: '那加个荷包蛋就不算重复啦！',
        thought_content: '第二条回嘴心声',
      }),
      { hasExplicitThought: true },
    ),
    -4,
  );

  assert.deepEqual(
    timeline.map((m) => ({ id: m.id, sender: m.sender_id, content: m.content, streaming: m._streaming })),
    [
      { id: 100, sender: 'user', content: '今天吃什么好呀？', streaming: false },
      { id: 101, sender: 'char_linxi', content: '我想吃番茄鸡蛋面！', streaming: false },
      { id: 102, sender: 'char_baitao', content: '林汐你昨天刚吃过面条呢～', streaming: false },
      { id: 103, sender: 'char_linxi', content: '那加个荷包蛋就不算重复啦！', streaming: false },
    ],
  );
  assert.equal(timeline[1].thought_content, '第一条心声');
  assert.equal(timeline[3].thought_content, '第二条回嘴心声');
});

test('delayed duplicate event for A#1 never deletes or overwrites A#2 streaming bubble', () => {
  const initial: TimelineMessage[] = [
    makeMsg({ id: 101, seq: 101, sender_id: 'char_linxi', content: '第一句' }),
    makeMsg({ id: 102, seq: 102, sender_id: 'char_baitao', content: '接话吐槽' }),
    makeMsg({
      id: -4,
      seq: 0,
      sender_id: 'char_linxi',
      content: '正在回嘴中…',
      _streaming: true,
    }),
  ];

  // Late WS message.new / chat.character_done arrives for already-persisted bubble A#1 (id=101)
  const afterDupWithNull = upsertPersistedMessage(
    initial,
    makeParsed(
      makeMsg({
        id: 101,
        seq: 101,
        sender_id: 'char_linxi',
        content: '第一句',
        audio_asset_id: 'aud_101',
      }),
    ),
    null,
  );
  // Even if caller omitted replaceTempId (undefined), existingRealIdx >= 0 must NOT delete A#2's temp bubble
  const afterDupWithUndefined = upsertPersistedMessage(
    initial,
    makeParsed(
      makeMsg({
        id: 101,
        seq: 101,
        sender_id: 'char_linxi',
        content: '第一句',
        audio_asset_id: 'aud_101',
      }),
    ),
    undefined,
  );

  for (const result of [afterDupWithNull, afterDupWithUndefined]) {
    assert.equal(result.length, 3);
    assert.equal(result[0].id, 101);
    assert.equal(result[0].audio_asset_id, 'aud_101');
    assert.equal(result[2].id, -4);
    assert.equal(result[2]._streaming, true);
    assert.equal(result[2].content, '正在回嘴中…');
  }
});

test('prepareTimelineForInterruptSend removes only unpersisted streaming drafts and keeps completed replies', () => {
  const before: TimelineMessage[] = [
    makeMsg({ id: 100, seq: 100, sender_type: 'user', sender_id: 'user', content: '第一轮提问' }),
    makeMsg({ id: 101, seq: 101, sender_id: 'char_linxi', content: '已完成落库的第一条回复' }),
    makeMsg({
      id: -5,
      seq: 0,
      sender_id: 'char_baitao',
      content: '被打断的半截接力草稿',
      _streaming: true,
    }),
  ];
  const bargeInUserMsg = makeMsg({
    id: -6,
    seq: 0,
    sender_type: 'user',
    sender_id: 'user',
    content: '等一下我插句话！',
    _pending: true,
  });

  const after = prepareTimelineForInterruptSend(before, bargeInUserMsg);
  assert.deepEqual(
    after.map((m) => ({ id: m.id, content: m.content, pending: m._pending, streaming: m._streaming })),
    [
      { id: 100, content: '第一轮提问', pending: false, streaming: false },
      { id: 101, content: '已完成落库的第一条回复', pending: false, streaming: false },
      { id: -6, content: '等一下我插句话！', pending: true, streaming: false },
    ],
  );
});

test('draft_id isolation protects A#2 (draft_3) from late A#1 (draft_1) hydration replay & out-of-order events', () => {
  let nextTempId = -2;
  const allocateTempId = () => nextTempId--;
  const registry = new StreamDraftRegistry();

  // 1. Hydrate snapshot: A#1 (id=101) & B (id=102) already persisted; A#2 (draft_3) currently streaming at delta_seq=2
  const persisted: TimelineMessage[] = [
    makeMsg({
      id: 100,
      seq: 100,
      sender_type: 'user',
      sender_id: 'user',
      content: '今天吃什么好呀？',
      created_at: '2026-12-10T08:00:00.000Z',
    }),
    makeMsg({
      id: 101,
      seq: 101,
      sender_id: 'char_linxi',
      content: '我想吃番茄鸡蛋面！',
      created_at: '2026-12-10T08:00:01.500Z',
    }),
    makeMsg({
      id: 102,
      seq: 102,
      sender_id: 'char_baitao',
      content: '林汐你昨天刚吃过面条呢～',
      created_at: '2026-12-10T08:00:03.200Z',
    }),
  ];
  const persistedIds = new Set<number>(persisted.map((m) => m.id));

  const activeRes: ActiveChatGenerationsResponse = {
    active: true,
    room_key: 'room:living_room',
    run_id: 'run_1',
    drafts: [
      {
        draft_id: 'draft_3',
        character_id: 'char_linxi',
        content: '那加个',
        thought_content: '回嘴心声',
        started_at: '2026-12-10T08:00:04.000Z',
        status: 'streaming',
        delta_seq: 2,
        is_followup: true,
        followup_style: 'banter',
      },
    ],
  };

  const reconciled = registry.reconcileActiveSnapshot(activeRes, persisted, {
    prevRunId: null,
    allocateTempId,
  });
  let timeline = applyActiveSnapshotToTimeline(persisted, reconciled, (draft, rec) =>
    makeMsg({
      id: rec.tempId,
      seq: 0,
      sender_id: rec.characterId,
      content: draft.content,
      thought_content: draft.thought_content,
      created_at: draft.started_at ?? '2026-12-10T08:00:04.000Z',
      _streaming: true,
      _draft_id: rec.draftId ?? undefined,
    }),
  );

  const draft3TempId = registry.getByDraftId('draft_3')?.tempId;
  assert.equal(draft3TempId, -2);
  assert.equal(timeline.length, 4);

  // 2. Pre-scan buffered WS events captured during hydration (contains stale draft_1 events + draft_3 replay)
  const bufferedWsEvents: Array<Record<string, unknown>> = [
    { type: 'chat.character_start', run_id: 'run_1', draft_id: 'draft_1', character_id: 'char_linxi' },
    { type: 'chat.delta', run_id: 'run_1', draft_id: 'draft_1', character_id: 'char_linxi', kind: 'content', delta: '旧残片', delta_seq: 9 },
    { type: 'chat.character_done', run_id: 'run_1', draft_id: 'draft_1', character_id: 'char_linxi', message_id: 101, content: '我想吃番茄鸡蛋面！' },
    { type: 'message.new', run_id: 'run_1', draft_id: 'draft_1', character_id: 'char_linxi', message_id: 101 },
    { type: 'chat.character_start', run_id: 'run_1', draft_id: 'draft_3', character_id: 'char_linxi' },
    { type: 'chat.delta', run_id: 'run_1', draft_id: 'draft_3', character_id: 'char_linxi', kind: 'content', delta: '那加个', delta_seq: 2 },
    { type: 'chat.delta', run_id: 'run_1', draft_id: 'draft_3', character_id: 'char_linxi', kind: 'content', delta: '荷包蛋！', delta_seq: 3 },
  ];
  markPreSnapshotClosedDrafts(registry, bufferedWsEvents, persistedIds, activeRes);
  assert.equal(registry.isClosed('draft_1'), true);
  assert.equal(registry.isClosed('draft_3'), false);

  // 3. Replay stale draft_1 start & delta: must be ignored without touching draft_3
  const staleStart = registry.startDraft('char_linxi', 'draft_1', allocateTempId);
  assert.equal(staleStart.status, 'ignored_stale');

  const staleDelta = registry.applyDelta({
    rawCid: 'char_linxi',
    rawDraftId: 'draft_1',
    kind: 'content',
    delta: '旧残片',
    deltaSeq: 9,
    allocateTempId,
  });
  assert.equal(staleDelta.status, 'ignored_stale');

  // 4. Replay late draft_1 character_done / message.new (both when alreadyPersisted=true and even if false!)
  for (const alreadyPersisted of [true, false]) {
    const consumedLate = registry.consumeForCompletion({
      cid: 'char_linxi',
      rawDraftId: 'draft_1',
      alreadyPersisted,
    });
    assert.equal(consumedLate.matched, null);
    assert.equal(consumedLate.replaceTempId, null);

    timeline = upsertPersistedMessage(
      timeline,
      makeParsed(
        makeMsg({
          id: 101,
          seq: 101,
          sender_id: 'char_linxi',
          content: '我想吃番茄鸡蛋面！',
          audio_asset_id: 'aud_101',
        }),
      ),
      consumedLate.replaceTempId,
    );
  }

  // Also verify an unannounced delta for an unknown mismatched draft_id (draft_0) cannot cross-write draft_3
  const mismatchedDelta = registry.applyDelta({
    rawCid: 'char_linxi',
    rawDraftId: 'draft_0',
    kind: 'content',
    delta: '绝不能串写',
    deltaSeq: 99,
    allocateTempId,
  });
  assert.equal(mismatchedDelta.status, 'ignored_stale');

  // 5. Replay draft_3 start (idempotent, keeps deltaSeq=2), duplicate seq=2 (deduped), and new seq=3 (applied)
  const replayStart3 = registry.startDraft('char_linxi', 'draft_3', allocateTempId);
  assert.equal(replayStart3.status, 'existing');
  assert.equal(replayStart3.draft.tempId, draft3TempId);
  assert.equal(replayStart3.draft.deltaSeq, 2);

  const dupDelta3 = registry.applyDelta({
    rawCid: 'char_linxi',
    rawDraftId: 'draft_3',
    kind: 'content',
    delta: '那加个',
    deltaSeq: 2,
    allocateTempId,
  });
  assert.equal(dupDelta3.status, 'deduped');

  const newDelta3 = registry.applyDelta({
    rawCid: 'char_linxi',
    rawDraftId: 'draft_3',
    kind: 'content',
    delta: '荷包蛋！',
    deltaSeq: 3,
    allocateTempId,
  });
  assert.equal(newDelta3.status, 'applied');

  const pendingByTempId = registry.drainPendingDeltasByTempId();
  const patch3 = pendingByTempId.get(draft3TempId);
  assert.deepEqual(patch3, { thought: '', content: '荷包蛋！' });
  timeline = timeline.map((m) =>
    m.id === draft3TempId ? { ...m, content: m.content + patch3.content } : m,
  );

  // Verify A#1 got audio merged AND A#2 (draft_3) is completely intact with appended delta!
  assert.equal(timeline.length, 4);
  assert.equal(timeline[1].id, 101);
  assert.equal(timeline[1].audio_asset_id, 'aud_101');
  assert.equal(timeline[3].id, draft3TempId);
  assert.equal(timeline[3]._streaming, true);
  assert.equal(timeline[3].content, '那加个荷包蛋！');
  assert.equal(timeline[3].thought_content, '回嘴心声');

  // 6. Complete draft_3 cleanly -> promotes -2 to real id=103
  const consumed3 = registry.consumeForCompletion({
    cid: 'char_linxi',
    rawDraftId: 'draft_3',
    alreadyPersisted: false,
  });
  assert.equal(consumed3.matched?.tempId, draft3TempId);
  assert.equal(consumed3.replaceTempId, draft3TempId);
  timeline = upsertPersistedMessage(
    timeline,
    makeParsed(
      makeMsg({
        id: 103,
        seq: 103,
        sender_id: 'char_linxi',
        content: '那加个荷包蛋！',
        thought_content: '回嘴心声',
      }),
      { hasExplicitThought: true },
    ),
    consumed3.replaceTempId,
  );
  assert.deepEqual(
    timeline.map((m) => ({ id: m.id, sender: m.sender_id, content: m.content, streaming: m._streaming })),
    [
      { id: 100, sender: 'user', content: '今天吃什么好呀？', streaming: false },
      { id: 101, sender: 'char_linxi', content: '我想吃番茄鸡蛋面！', streaming: false },
      { id: 102, sender: 'char_baitao', content: '林汐你昨天刚吃过面条呢～', streaming: false },
      { id: 103, sender: 'char_linxi', content: '那加个荷包蛋！', streaming: false },
    ],
  );
});

test('reconnect reconciliation replaces stale draft_1 placeholder with new draft_3, resets delta_seq, and cleans up when !active', () => {
  let nextTempId = -2;
  const allocateTempId = () => nextTempId--;
  const registry = new StreamDraftRegistry();

  // Before disconnect: client was streaming A#1 (draft_1, tempId=-2) up to delta_seq=8
  const started1 = registry.startDraft('char_linxi', 'draft_1', allocateTempId);
  assert.equal(started1.status, 'created');
  assert.equal(started1.draft.tempId, -2);
  const delta1 = registry.applyDelta({
    rawCid: 'char_linxi',
    rawDraftId: 'draft_1',
    kind: 'content',
    delta: '断线前旧残影',
    deltaSeq: 8,
    allocateTempId,
  });
  assert.equal(delta1.status, 'applied');
  assert.equal(registry.getByDraftId('draft_1')?.deltaSeq, 8);

  let timeline: TimelineMessage[] = [
    makeMsg({
      id: 100,
      seq: 100,
      sender_type: 'user',
      sender_id: 'user',
      content: '今天吃什么？',
      created_at: '2026-12-10T08:00:00.000Z',
    }),
    makeMsg({
      id: -2,
      seq: 0,
      sender_id: 'char_linxi',
      content: '断线前旧残影',
      created_at: '2026-12-10T08:00:01.000Z',
      _streaming: true,
      _draft_id: 'draft_1',
    }),
  ];

  // While offline: A#1 (101) & B (102) persisted; A#2 (draft_3) started and is at delta_seq=3
  const latestPersisted: TimelineMessage[] = [
    timeline[0],
    makeMsg({
      id: 101,
      seq: 101,
      sender_id: 'char_linxi',
      content: '我想吃番茄鸡蛋面！',
      created_at: '2026-12-10T08:00:02.000Z',
    }),
    makeMsg({
      id: 102,
      seq: 102,
      sender_id: 'char_baitao',
      content: '你昨天才吃过呢！',
      created_at: '2026-12-10T08:00:03.500Z',
    }),
  ];

  const reconnectActiveRes: ActiveChatGenerationsResponse = {
    active: true,
    room_key: 'room:living_room',
    run_id: 'run_1',
    drafts: [
      {
        draft_id: 'draft_3',
        character_id: 'char_linxi',
        content: '那加个',
        thought_content: '新气泡心声',
        started_at: '2026-12-10T08:00:04.500Z',
        status: 'streaming',
        delta_seq: 3,
        is_followup: true,
      },
    ],
  };

  // Reconcile snapshot after merging latestPersisted with old timeline (which still had ghost -2)
  const mergedBeforeReconcile = [...latestPersisted, timeline[1]];
  const reconciled = registry.reconcileActiveSnapshot(reconnectActiveRes, latestPersisted, {
    prevRunId: 'run_1',
    allocateTempId,
  });
  assert.equal(reconciled.active, true);
  assert.equal(reconciled.shouldKeepSending, true);
  assert.equal(reconciled.removedTempIds.has(-2), true);
  assert.equal(registry.isClosed('draft_1'), true);
  assert.equal(registry.getByDraftId('draft_1'), undefined);
  assert.equal(registry.getByDraftId('draft_3')?.tempId, -3);
  assert.equal(registry.getByDraftId('draft_3')?.deltaSeq, 3);

  timeline = applyActiveSnapshotToTimeline(mergedBeforeReconcile, reconciled, (draft, rec) =>
    makeMsg({
      id: rec.tempId,
      seq: 0,
      sender_id: rec.characterId,
      content: draft.content,
      thought_content: draft.thought_content,
      created_at: draft.started_at ?? '2026-12-10T08:00:04.500Z',
      _streaming: true,
      _draft_id: rec.draftId ?? undefined,
    }),
  );

  // Stale ghost -2 must be gone and replaced by draft_3 (-3)
  assert.deepEqual(
    timeline.map((m) => ({ id: m.id, content: m.content, streaming: m._streaming, draftId: m._draft_id })),
    [
      { id: 100, content: '今天吃什么？', streaming: false, draftId: undefined },
      { id: 101, content: '我想吃番茄鸡蛋面！', streaming: false, draftId: undefined },
      { id: 102, content: '你昨天才吃过呢！', streaming: false, draftId: undefined },
      { id: -3, content: '那加个', streaming: true, draftId: 'draft_3' },
    ],
  );

  // Subsequent delta_seq=4 (<= old draft_1 seq 8, but > new draft_3 seq 3!) MUST be accepted!
  const nextDelta = registry.applyDelta({
    rawCid: 'char_linxi',
    rawDraftId: 'draft_3',
    kind: 'content',
    delta: '荷包蛋',
    deltaSeq: 4,
    allocateTempId,
  });
  assert.equal(nextDelta.status, 'applied');
  assert.equal(registry.getByDraftId('draft_3')?.deltaSeq, 4);

  const drained = registry.drainPendingDeltasByTempId();
  assert.deepEqual(drained.get(-3), { thought: '', content: '荷包蛋' });
  timeline = timeline.map((m) => (m.id === -3 ? { ...m, content: m.content + '荷包蛋' } : m));

  // Same draft_3 reconnect with higher delta_seq=7 patches snapshot in-place without changing tempId
  const catchupRes: ActiveChatGenerationsResponse = {
    active: true,
    room_key: 'room:living_room',
    run_id: 'run_1',
    drafts: [
      {
        draft_id: 'draft_3',
        character_id: 'char_linxi',
        content: '那加个荷包蛋就不算重复啦！',
        thought_content: '新气泡心声',
        started_at: '2026-12-10T08:00:04.500Z',
        status: 'streaming',
        delta_seq: 7,
        is_followup: true,
      },
    ],
  };
  const caughtUp = registry.reconcileActiveSnapshot(catchupRes, latestPersisted, {
    prevRunId: 'run_1',
    allocateTempId,
  });
  assert.equal(caughtUp.removedTempIds.size, 0);
  assert.equal(caughtUp.addedDrafts.length, 0);
  assert.equal(registry.getByDraftId('draft_3')?.tempId, -3);
  assert.equal(registry.getByDraftId('draft_3')?.deltaSeq, 7);
  timeline = applyActiveSnapshotToTimeline(timeline, caughtUp, () => {
    throw new Error('should not allocate a duplicate draft');
  });
  assert.equal(timeline[3].id, -3);
  assert.equal(timeline[3].content, '那加个荷包蛋就不算重复啦！');

  // When server confirms !activeRes.active, stale streaming placeholders are stripped cleanly
  const inactiveRes: ActiveChatGenerationsResponse = {
    active: false,
    room_key: 'room:living_room',
    run_id: null,
    drafts: [],
  };
  const finalPersisted = [
    ...latestPersisted,
    makeMsg({
      id: 103,
      seq: 103,
      sender_id: 'char_linxi',
      content: '那加个荷包蛋就不算重复啦！',
      created_at: '2026-12-10T08:00:06.000Z',
    }),
  ];
  const inactiveReconciled = registry.reconcileActiveSnapshot(inactiveRes, finalPersisted, {
    prevRunId: 'run_1',
    allocateTempId,
  });
  assert.equal(inactiveReconciled.active, false);
  assert.equal(inactiveReconciled.shouldKeepSending, false);
  assert.equal(registry.hasActiveDrafts(), false);
  assert.equal(registry.isClosed('draft_3'), true);

  const cleanedTimeline = applyActiveSnapshotToTimeline(
    [...finalPersisted, timeline[3]],
    inactiveReconciled,
    () => {
      throw new Error('should not add drafts when inactive');
    },
  );
  assert.deepEqual(
    cleanedTimeline.map((m) => ({ id: m.id, streaming: m._streaming })),
    [
      { id: 100, streaming: false },
      { id: 101, streaming: false },
      { id: 102, streaming: false },
      { id: 103, streaming: false },
    ],
  );
});

test('legacy events without draft_id fall back cleanly to character_id without breaking dedup or persistence', () => {
  let nextTempId = -10;
  const allocateTempId = () => nextTempId--;
  const registry = new StreamDraftRegistry();

  const started = registry.startDraft('char_linxi', undefined, allocateTempId);
  assert.equal(started.status, 'created');
  assert.equal(started.draft.draftId, null);
  assert.equal(started.draft.tempId, -10);

  const d1 = registry.applyDelta({
    rawCid: 'char_linxi',
    kind: 'content',
    delta: '你好',
    deltaSeq: 1,
    allocateTempId,
  });
  assert.equal(d1.status, 'applied');

  const d1Dup = registry.applyDelta({
    rawCid: 'char_linxi',
    kind: 'content',
    delta: '你好',
    deltaSeq: 1,
    allocateTempId,
  });
  assert.equal(d1Dup.status, 'deduped');

  // If alreadyPersisted=true on a legacy event, must NOT consume the active streaming draft
  const skipAlready = registry.consumeForCompletion({
    cid: 'char_linxi',
    alreadyPersisted: true,
  });
  assert.equal(skipAlready.matched, null);
  assert.equal(skipAlready.replaceTempId, null);
  assert.equal(registry.getActiveByChar('char_linxi')?.tempId, -10);

  // Fresh legacy completion consumes -10 cleanly
  const consumed = registry.consumeForCompletion({
    cid: 'char_linxi',
    alreadyPersisted: false,
  });
  assert.equal(consumed.matched?.tempId, -10);
  assert.equal(consumed.replaceTempId, -10);
  assert.equal(registry.hasActiveDrafts(), false);
});
