import assert from 'node:assert/strict';
import test from 'node:test';
import {
  applyAirTypingSseStep,
  createSelectingAirTypingStatus,
  extractSnapshotPendingTargetIds,
  extractStreamingSenderIds,
  formatTypingStatus,
  getSituationalTypingPhrase,
  hasActiveSnapshotPendingWork,
  pruneAirTypingStatus,
  resolveAirTypingStatusFromSnapshot,
  resolveVisibleAirTypingStatus,
  shouldSyncRoomAfterSseEnd,
  type ActiveGenerationSnapshotLike,
  type AirTypingState,
  type StreamingMessageLike,
  type TypingCharacterLookup,
} from '../chatTypingStatus.ts';

function makeCharMap(entries: Array<[string, string]>): Map<string, TypingCharacterLookup> {
  return new Map(entries.map(([id, name]) => [id, { name }]));
}

function makeStreamingMsg(
  senderId: string,
  overrides: Partial<StreamingMessageLike> = {},
): StreamingMessageLike {
  return {
    _streaming: true,
    sender_type: 'character',
    sender_id: senderId,
    ...overrides,
  };
}

// --- 1. resolveVisibleAirTypingStatus: core duplicate-bubble prevention ---

test('resolveVisibleAirTypingStatus returns null when airStatus is null', () => {
  const charMap = makeCharMap([['char_linxi', '林汐']]);
  assert.equal(resolveVisibleAirTypingStatus(null, [], charMap, 'phone'), null);
  assert.equal(
    resolveVisibleAirTypingStatus(null, [makeStreamingMsg('char_linxi')], charMap, 'phone'),
    null,
  );
});

test('single-character streaming deduplication hides bottom capsule once bubble starts streaming', () => {
  const charMap = makeCharMap([['char_linxi', '林汐']]);
  const airStatus = formatTypingStatus(['char_linxi'], charMap, 'phone');
  assert.deepEqual(airStatus, {
    charIds: ['char_linxi'],
    label: '林汐 正在低头打字…',
    kind: 'typing',
  });

  // Before character_start: no streaming bubble yet -> keep waiting capsule
  assert.deepEqual(
    resolveVisibleAirTypingStatus(airStatus, [], charMap, 'phone'),
    airStatus,
  );

  // Persisted/completed history messages from same character do NOT suppress waiting capsule
  const persistedHistory: StreamingMessageLike[] = [
    { _streaming: false, sender_type: 'character', sender_id: 'char_linxi' },
    { _streaming: false, sender_type: 'user', sender_id: 'user' },
  ];
  assert.deepEqual(
    resolveVisibleAirTypingStatus(airStatus, persistedHistory, charMap, 'phone'),
    airStatus,
  );

  // Once char_linxi has a `_streaming: true` bubble -> bottom capsule must vanish completely
  const messagesWithStreaming = [...persistedHistory, makeStreamingMsg('char_linxi')];
  assert.equal(
    resolveVisibleAirTypingStatus(airStatus, messagesWithStreaming, charMap, 'phone'),
    null,
  );
});

test('multi-character partial streaming keeps only queued characters without streaming bubbles', () => {
  const charMap = makeCharMap([
    ['char_a', '林汐'],
    ['char_b', '白桃'],
    ['char_c', '星野'],
  ]);
  const airStatus = formatTypingStatus(['char_a', 'char_b', 'char_c'], charMap, 'in_person');
  assert.deepEqual(airStatus, {
    charIds: ['char_a', 'char_b', 'char_c'],
    label: '林汐、白桃、星野 正组织语言…',
    kind: 'typing',
  });

  // A starts streaming -> only B and C remain visible in bottom capsule
  const afterA = resolveVisibleAirTypingStatus(
    airStatus,
    [makeStreamingMsg('char_a')],
    charMap,
    'in_person',
  );
  assert.deepEqual(afterA, {
    charIds: ['char_b', 'char_c'],
    label: '白桃、星野 正组织语言…',
    kind: 'typing',
  });

  // A and C streaming -> only B remains
  const afterAC = resolveVisibleAirTypingStatus(
    airStatus,
    [makeStreamingMsg('char_a'), makeStreamingMsg('char_c')],
    charMap,
    'in_person',
  );
  assert.deepEqual(afterAC, {
    charIds: ['char_b'],
    label: '白桃 正组织语言…',
    kind: 'typing',
  });

  // All three streaming -> bottom capsule hides completely
  const afterAll = resolveVisibleAirTypingStatus(
    airStatus,
    [makeStreamingMsg('char_a'), makeStreamingMsg('char_b'), makeStreamingMsg('char_c')],
    charMap,
    'in_person',
  );
  assert.equal(afterAll, null);
});

test('generic empty-charIds placeholder stays visible when idle and hides as soon as any character streams', () => {
  const charMap = makeCharMap([['char_a', '林汐']]);
  const genericPhone: AirTypingState = {
    charIds: [],
    label: getSituationalTypingPhrase('phone'),
    kind: 'typing',
  };

  // No streaming bubble -> keep generic capsule
  assert.deepEqual(
    resolveVisibleAirTypingStatus(genericPhone, [], charMap, 'phone'),
    genericPhone,
  );

  // User message (even if somehow marked _streaming) must NOT hide generic capsule
  assert.deepEqual(
    resolveVisibleAirTypingStatus(
      genericPhone,
      [{ _streaming: true, sender_type: 'user', sender_id: 'user' }],
      charMap,
      'phone',
    ),
    genericPhone,
  );

  // Any non-user streaming bubble -> hide generic capsule
  assert.equal(
    resolveVisibleAirTypingStatus(genericPhone, [makeStreamingMsg('char_a')], charMap, 'phone'),
    null,
  );
});

test('waking status preserves kind="waking" for remaining waiters and hides when woken character starts streaming', () => {
  const charMap = makeCharMap([
    ['char_a', '林汐'],
    ['char_b', '白桃'],
  ]);
  const wakingMulti = formatTypingStatus(['char_a', 'char_b'], charMap, 'in_person', 'waking');
  assert.deepEqual(wakingMulti, {
    charIds: ['char_a', 'char_b'],
    label: '林汐、白桃 揉揉眼睛醒来中…',
    kind: 'waking',
  });

  // Neither streaming yet -> keep full waking capsule
  assert.deepEqual(
    resolveVisibleAirTypingStatus(wakingMulti, [], charMap, 'in_person'),
    wakingMulti,
  );

  // char_a begins streaming -> char_b stays in waking capsule with kind='waking'
  assert.deepEqual(
    resolveVisibleAirTypingStatus(wakingMulti, [makeStreamingMsg('char_a')], charMap, 'in_person'),
    {
      charIds: ['char_b'],
      label: '白桃 揉揉眼睛醒来中…',
      kind: 'waking',
    },
  );

  // Both streaming -> hidden
  assert.equal(
    resolveVisibleAirTypingStatus(
      wakingMulti,
      [makeStreamingMsg('char_a'), makeStreamingMsg('char_b')],
      charMap,
      'in_person',
    ),
    null,
  );

  // Generic waking placeholder (empty charIds)
  const genericWaking: AirTypingState = {
    charIds: [],
    label: '揉揉眼睛醒来中…',
    kind: 'waking',
  };
  assert.deepEqual(
    resolveVisibleAirTypingStatus(genericWaking, [], charMap, 'in_person'),
    genericWaking,
  );
  assert.equal(
    resolveVisibleAirTypingStatus(genericWaking, [makeStreamingMsg('char_a')], charMap, 'in_person'),
    null,
  );
});

test('extractStreamingSenderIds ignores non-streaming, user, and blank sender_id entries', () => {
  const ids = extractStreamingSenderIds([
    { _streaming: true, sender_type: 'user', sender_id: 'user' },
    { _streaming: false, sender_type: 'character', sender_id: 'char_done' },
    { _streaming: true, sender_type: 'character', sender_id: '   ' },
    { _streaming: true, sender_type: 'character', sender_id: null },
    { _streaming: true, sender_type: 'character', sender_id: ' char_live ' },
  ]);
  assert.deepEqual(Array.from(ids), ['char_live']);
});

test('pruneAirTypingStatus removes started/completed characters without losing queued peers or flashing back', () => {
  const charMap = makeCharMap([
    ['char_a', '林汐'],
    ['char_b', '白桃'],
  ]);
  const initial = formatTypingStatus(['char_a', 'char_b'], charMap, 'phone');

  // char_a starts streaming -> only char_b remains in airStatus
  const afterAStart = pruneAirTypingStatus(initial, ['char_a'], charMap, 'phone', {
    clearGeneric: true,
  });
  assert.deepEqual(afterAStart, {
    charIds: ['char_b'],
    label: '白桃 正在低头打字…',
    kind: 'typing',
  });

  // char_a finishes before char_b starts -> char_b STILL waits cleanly (no dead gap), char_a does NOT reappear
  const afterADone = pruneAirTypingStatus(afterAStart, ['char_a'], charMap, 'phone');
  assert.deepEqual(afterADone, {
    charIds: ['char_b'],
    label: '白桃 正在低头打字…',
    kind: 'typing',
  });

  // char_b starts streaming -> airStatus becomes null
  const afterBStart = pruneAirTypingStatus(afterADone, ['char_b'], charMap, 'phone', {
    clearGeneric: true,
  });
  assert.equal(afterBStart, null);

  // Generic placeholder respects clearGeneric flag
  const generic: AirTypingState = {
    charIds: [],
    label: '正在低头打字…',
    kind: 'typing',
  };
  assert.deepEqual(pruneAirTypingStatus(generic, ['char_a'], charMap, 'phone'), generic);
  assert.equal(
    pruneAirTypingStatus(generic, ['char_a'], charMap, 'phone', { clearGeneric: true }),
    null,
  );
});

// --- 2. P2-02 & T18: Selecting, relay gap, room switch/reconnect snapshot recovery, abnormal SSE end ---

test('createSelectingAirTypingStatus produces lightweight generic capsule that hides as soon as any bubble streams', () => {
  const charMap = makeCharMap([['char_a', '林汐']]);
  const phoneSelecting = createSelectingAirTypingStatus('phone');
  assert.deepEqual(phoneSelecting, {
    charIds: [],
    label: '正在低头打字…',
    kind: 'typing',
  });
  const inPersonSelecting = createSelectingAirTypingStatus('in_person');
  assert.deepEqual(inPersonSelecting, {
    charIds: [],
    label: '正组织语言…',
    kind: 'typing',
  });

  // Visible while selecting before any bubble streams
  assert.deepEqual(
    resolveVisibleAirTypingStatus(phoneSelecting, [], charMap, 'phone'),
    phoneSelecting,
  );
  // Immediately hidden once any character starts streaming
  assert.equal(
    resolveVisibleAirTypingStatus(phoneSelecting, [makeStreamingMsg('char_a')], charMap, 'phone'),
    null,
  );
});

test('T18: multi-character queue recovery on room switch & reconnect preserves unstarted targets without duplicating streaming bubbles', () => {
  const charMap = makeCharMap([
    ['char_a', '林汐'],
    ['char_b', '白桃'],
    ['char_c', '星野'],
  ]);

  // Case 1: Room switch hydration while A is streaming and B, C are queued
  const snapDuringQueue: ActiveGenerationSnapshotLike = {
    active: true,
    stage: 'streaming',
    pending_target_ids: ['char_a', 'char_b', 'char_c'],
    drafts: [{ character_id: 'char_a' }],
  };
  assert.deepEqual(extractSnapshotPendingTargetIds(snapDuringQueue, ['char_a']), [
    'char_b',
    'char_c',
  ]);
  assert.equal(hasActiveSnapshotPendingWork(snapDuringQueue, ['char_a']), true);

  const hydratedStatus = resolveAirTypingStatusFromSnapshot({
    snapshot: snapDuringQueue,
    shouldKeepSending: true,
    activeStreamingCharIds: ['char_a'],
    prevAirStatus: null,
    charMap,
    mode: 'in_person',
    isHydration: true,
  });
  assert.deepEqual(hydratedStatus, {
    charIds: ['char_b', 'char_c'],
    label: '白桃、星野 正组织语言…',
    kind: 'typing',
  });
  // Double-check through view resolver with A's restored streaming bubble: zero duplication
  assert.deepEqual(
    resolveVisibleAirTypingStatus(hydratedStatus, [makeStreamingMsg('char_a')], charMap, 'in_person'),
    {
      charIds: ['char_b', 'char_c'],
      label: '白桃、星野 正组织语言…',
      kind: 'typing',
    },
  );

  // Case 2: Reconnect in 1ms gap where A just persisted (no surviving draft) while B is still queued
  const snapGapBetweenAB: ActiveGenerationSnapshotLike = {
    active: true,
    stage: 'streaming',
    pending_target_ids: ['char_b'],
    drafts: [],
  };
  assert.equal(hasActiveSnapshotPendingWork(snapGapBetweenAB, []), true);
  const reconnectedStatus = resolveAirTypingStatusFromSnapshot({
    snapshot: snapGapBetweenAB,
    shouldKeepSending: true,
    activeStreamingCharIds: [],
    prevAirStatus: null,
    charMap,
    mode: 'phone',
    isHydration: false,
  });
  assert.deepEqual(reconnectedStatus, {
    charIds: ['char_b'],
    label: '白桃 正在低头打字…',
    kind: 'typing',
  });

  // Case 3: Single character already streaming and no remaining queued targets -> null (no double bubble)
  const snapSingleStreaming: ActiveGenerationSnapshotLike = {
    active: true,
    stage: 'streaming',
    pending_target_ids: [],
    drafts: [{ character_id: 'char_a' }],
  };
  assert.equal(hasActiveSnapshotPendingWork(snapSingleStreaming, ['char_a']), false);
  assert.equal(
    resolveAirTypingStatusFromSnapshot({
      snapshot: snapSingleStreaming,
      shouldKeepSending: true,
      activeStreamingCharIds: ['char_a'],
      prevAirStatus: formatTypingStatus(['char_a'], charMap, 'phone'),
      charMap,
      mode: 'phone',
      isHydration: false,
    }),
    null,
  );
});

test('resolveAirTypingStatusFromSnapshot handles selecting, relay_deciding, finishing, and legacy snapshots', () => {
  const charMap = makeCharMap([
    ['char_a', '林汐'],
    ['char_b', '白桃'],
  ]);

  // stage='selecting' with no drafts -> generic waiting capsule
  const selectingSnap: ActiveGenerationSnapshotLike = {
    active: true,
    stage: 'selecting',
    pending_target_ids: [],
    drafts: [],
  };
  assert.equal(hasActiveSnapshotPendingWork(selectingSnap, []), true);
  assert.deepEqual(
    resolveAirTypingStatusFromSnapshot({
      snapshot: selectingSnap,
      shouldKeepSending: true,
      activeStreamingCharIds: [],
      prevAirStatus: null,
      charMap,
      mode: 'phone',
      isHydration: true,
    }),
    { charIds: [], label: '正在低头打字…', kind: 'typing' },
  );

  // stage='relay_deciding' with no drafts -> generic waiting capsule; with streaming bubble -> null
  const relaySnap: ActiveGenerationSnapshotLike = {
    active: true,
    stage: 'relay_deciding',
    pending_target_ids: [],
    drafts: [],
  };
  assert.equal(hasActiveSnapshotPendingWork(relaySnap, []), true);
  assert.deepEqual(
    resolveAirTypingStatusFromSnapshot({
      snapshot: relaySnap,
      shouldKeepSending: true,
      activeStreamingCharIds: [],
      prevAirStatus: null,
      charMap,
      mode: 'in_person',
      isHydration: false,
    }),
    { charIds: [], label: '正组织语言…', kind: 'typing' },
  );
  assert.equal(
    resolveAirTypingStatusFromSnapshot({
      snapshot: relaySnap,
      shouldKeepSending: true,
      activeStreamingCharIds: ['char_a'],
      prevAirStatus: null,
      charMap,
      mode: 'in_person',
      isHydration: false,
    }),
    null,
  );

  // stage='finishing' -> null (do not flash typing after replies finished)
  const finishingSnap: ActiveGenerationSnapshotLike = {
    active: true,
    stage: 'finishing',
    pending_target_ids: [],
    drafts: [],
  };
  assert.equal(hasActiveSnapshotPendingWork(finishingSnap, []), false);
  assert.equal(
    resolveAirTypingStatusFromSnapshot({
      snapshot: finishingSnap,
      shouldKeepSending: true,
      activeStreamingCharIds: [],
      prevAirStatus: null,
      charMap,
      mode: 'phone',
      isHydration: false,
    }),
    null,
  );

  // Legacy snapshot (no stage, no pending_target_ids): silent sync preserves queued peer B while excluding streaming A
  const legacySnap: ActiveGenerationSnapshotLike = {
    active: true,
    drafts: [{ character_id: 'char_a' }],
  };
  assert.deepEqual(
    resolveAirTypingStatusFromSnapshot({
      snapshot: legacySnap,
      shouldKeepSending: true,
      activeStreamingCharIds: ['char_a'],
      prevAirStatus: formatTypingStatus(['char_a', 'char_b'], charMap, 'phone'),
      charMap,
      mode: 'phone',
      isHydration: false,
    }),
    { charIds: ['char_b'], label: '白桃 正在低头打字…', kind: 'typing' },
  );
  // Legacy snapshot on hydration with active draft -> null (no duplicate)
  assert.equal(
    resolveAirTypingStatusFromSnapshot({
      snapshot: legacySnap,
      shouldKeepSending: true,
      activeStreamingCharIds: ['char_a'],
      prevAirStatus: null,
      charMap,
      mode: 'phone',
      isHydration: true,
    }),
    null,
  );
  // Not sending -> null
  assert.equal(
    resolveAirTypingStatusFromSnapshot({
      snapshot: selectingSnap,
      shouldKeepSending: false,
      activeStreamingCharIds: [],
      prevAirStatus: formatTypingStatus(['char_a'], charMap, 'phone'),
      charMap,
      mode: 'phone',
      isHydration: false,
    }),
    null,
  );
});

test('shouldSyncRoomAfterSseEnd unconditionally reconciles abnormal disconnect after user_saved', () => {
  // Abnormal disconnect after user_saved -> sync with bypassThrottle
  assert.deepEqual(
    shouldSyncRoomAfterSseEnd({
      detached: false,
      isSameRoom: true,
      userSaved: true,
      userStopped: false,
      streamEndedNormally: false,
    }),
    { shouldSync: true, bypassThrottle: true },
  );

  // Normal stream completion -> no redundant sync
  assert.deepEqual(
    shouldSyncRoomAfterSseEnd({
      detached: false,
      isSameRoom: true,
      userSaved: true,
      userStopped: false,
      streamEndedNormally: true,
    }),
    { shouldSync: false, bypassThrottle: false },
  );

  // User-initiated stop -> no abnormal recovery sync
  assert.deepEqual(
    shouldSyncRoomAfterSseEnd({
      detached: false,
      isSameRoom: true,
      userSaved: true,
      userStopped: true,
      streamEndedNormally: false,
    }),
    { shouldSync: false, bypassThrottle: false },
  );

  // Failed before user_saved -> no sync
  assert.deepEqual(
    shouldSyncRoomAfterSseEnd({
      detached: false,
      isSameRoom: true,
      userSaved: false,
      userStopped: false,
      streamEndedNormally: false,
    }),
    { shouldSync: false, bypassThrottle: false },
  );

  // Detached or switched room -> no sync
  assert.deepEqual(
    shouldSyncRoomAfterSseEnd({
      detached: true,
      isSameRoom: true,
      userSaved: true,
      userStopped: false,
      streamEndedNormally: false,
    }),
    { shouldSync: false, bypassThrottle: false },
  );
  assert.deepEqual(
    shouldSyncRoomAfterSseEnd({
      detached: false,
      isSameRoom: false,
      userSaved: true,
      userStopped: false,
      streamEndedNormally: false,
    }),
    { shouldSync: false, bypassThrottle: false },
  );

  // Directed scene or interrupted draft still syncs even on normal completion
  assert.deepEqual(
    shouldSyncRoomAfterSseEnd({
      detached: false,
      isSameRoom: true,
      userSaved: true,
      userStopped: false,
      streamEndedNormally: true,
      hadDiscardedStreamingDraft: true,
    }),
    { shouldSync: true, bypassThrottle: false },
  );
  assert.deepEqual(
    shouldSyncRoomAfterSseEnd({
      detached: false,
      isSameRoom: true,
      userSaved: true,
      userStopped: false,
      streamEndedNormally: true,
      needsDirectedSceneSync: true,
    }),
    { shouldSync: true, bypassThrottle: true },
  );
});

test('T34: continuous A -> B -> C multi-hop relay keeps unique waiting capsule in every relay_deciding gap with zero duplicate bubbles', () => {
  const charMap = makeCharMap([
    ['char_a', '林汐'],
    ['char_b', '白桃'],
    ['char_c', '星野'],
  ]);
  const mode = 'in_person' as const;

  let airStatus: AirTypingState | null = null;
  let messages: StreamingMessageLike[] = [
    { _streaming: false, sender_type: 'user', sender_id: 'user' },
  ];
  const visible = () => resolveVisibleAirTypingStatus(airStatus, messages, charMap, mode);

  // 1. User sends message -> selecting placeholder appears immediately
  airStatus = applyAirTypingSseStep(airStatus, { type: 'send_start', hasAwakeTarget: true }, charMap, mode);
  assert.deepEqual(visible(), { charIds: [], label: '正组织语言…', kind: 'typing' });

  // 2. air_decision selects A (even with initial followup=false)
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'air_decision', targets: ['char_a'] },
    charMap,
    mode,
  );
  assert.deepEqual(visible(), {
    charIds: ['char_a'],
    label: '林汐 正组织语言…',
    kind: 'typing',
  });

  // 3. character_start(A) -> A streaming bubble appears; bottom capsule must vanish completely (no double bubble)
  messages = [...messages, makeStreamingMsg('char_a')];
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'character_start', characterId: 'char_a' },
    charMap,
    mode,
  );
  assert.equal(airStatus, null);
  assert.equal(visible(), null);

  // 4. character_done(A) -> A persisted; no premature flash before relay_deciding
  messages = messages.map((m) => (m.sender_id === 'char_a' ? { ...m, _streaming: false } : m));
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'character_done', characterId: 'char_a', expectingFollowup: false, hasActiveDrafts: false },
    charMap,
    mode,
  );
  assert.equal(visible(), null);

  // 5. Hop 1: relay_deciding -> unique waiting capsule appears in A -> B gap
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'relay_deciding', hasActiveDrafts: false },
    charMap,
    mode,
  );
  assert.deepEqual(visible(), { charIds: [], label: '正组织语言…', kind: 'typing' });

  // 6. character_start(B) -> B streaming bubble appears; bottom capsule hides immediately
  messages = [...messages, makeStreamingMsg('char_b')];
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'character_start', characterId: 'char_b' },
    charMap,
    mode,
  );
  assert.equal(airStatus, null);
  assert.equal(visible(), null);

  // 7. character_done(B) -> B persisted
  messages = messages.map((m) => (m.sender_id === 'char_b' ? { ...m, _streaming: false } : m));
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'character_done', characterId: 'char_b', expectingFollowup: false, hasActiveDrafts: false },
    charMap,
    mode,
  );
  assert.equal(visible(), null);

  // 8. Hop 2: relay_deciding -> unique waiting capsule appears AGAIN in B -> C gap
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'relay_deciding', hasActiveDrafts: false },
    charMap,
    mode,
  );
  assert.deepEqual(visible(), { charIds: [], label: '正组织语言…', kind: 'typing' });

  // 9. character_start(C) -> C streaming bubble appears; zero duplicate bubble
  messages = [...messages, makeStreamingMsg('char_c')];
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'character_start', characterId: 'char_c' },
    charMap,
    mode,
  );
  assert.equal(airStatus, null);
  assert.equal(visible(), null);

  // 10. character_done(C) -> C persisted
  messages = messages.map((m) => (m.sender_id === 'char_c' ? { ...m, _streaming: false } : m));
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'character_done', characterId: 'char_c', expectingFollowup: false, hasActiveDrafts: false },
    charMap,
    mode,
  );
  assert.equal(visible(), null);

  // 11. Trailing relay_deciding followed by done -> cleanly clears to null
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'relay_deciding', hasActiveDrafts: false },
    charMap,
    mode,
  );
  assert.deepEqual(visible(), { charIds: [], label: '正组织语言…', kind: 'typing' });

  airStatus = applyAirTypingSseStep(airStatus, { type: 'done' }, charMap, mode);
  assert.equal(airStatus, null);
  assert.equal(visible(), null);
});

test('relay_deciding preserves queued named targets and never duplicates active streaming bubbles', () => {
  const charMap = makeCharMap([
    ['char_a', '林汐'],
    ['char_b', '白桃'],
  ]);

  // Existing queued named target B must NOT be overwritten by generic relay_deciding
  const queuedB = formatTypingStatus(['char_b'], charMap, 'phone');
  assert.deepEqual(
    applyAirTypingSseStep(queuedB, { type: 'relay_deciding', hasActiveDrafts: false }, charMap, 'phone'),
    queuedB,
  );

  // If a draft is actively streaming, relay_deciding stays null and view resolver double-guards
  assert.equal(
    applyAirTypingSseStep(null, { type: 'relay_deciding', hasActiveDrafts: true }, charMap, 'phone'),
    null,
  );
  assert.equal(
    resolveVisibleAirTypingStatus(
      createSelectingAirTypingStatus('phone'),
      [makeStreamingMsg('char_a')],
      charMap,
      'phone',
    ),
    null,
  );
});
