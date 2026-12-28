import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import {
  StreamDraftRegistry,
  prepareTimelineForInterruptSend,
  upsertPersistedMessage,
} from '../chatStreamMerge.ts';
import {
  applyAirTypingSseStep,
  formatTypingStatus,
  resolveVisibleAirTypingStatus,
} from '../chatTypingStatus.ts';
import type { SystemConfig, TimelineMessage } from '../types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

function makePersistedCharMsg(
  id: number,
  seq: number,
  content: string,
  overrides: Partial<TimelineMessage> = {},
): TimelineMessage {
  return {
    id,
    seq,
    channel: 'phone',
    room_key: 'phone:dm:char_linxi',
    room_id: null,
    sender_type: 'character',
    sender_id: 'char_linxi',
    visible_char_ids: ['char_linxi'],
    content,
    attachments: [],
    created_at: `2026-12-28T10:00:0${seq}.000Z`,
    _streaming: false,
    _pending: false,
    ...overrides,
  };
}

test('normalizeSystemConfig parses phone_casual_mode defaults/explicit false and phone_debounce_ms 2200 fallback', async () => {
  const server = await createServer({
    root: FRONTEND_ROOT,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { middlewareMode: true, hmr: false },
  });

  try {
    const apiMod = (await server.ssrLoadModule('/src/lib/api.ts')) as {
      DEFAULT_PHONE_DEBOUNCE_MS: number;
      normalizeSystemConfig: (raw: Record<string, unknown>) => SystemConfig;
      normalizeMessage: (raw: Record<string, unknown>) => TimelineMessage;
    };

    assert.equal(apiMod.DEFAULT_PHONE_DEBOUNCE_MS, 2200);

    // 1) Missing fields fall back to phone_casual_mode=true and phone_debounce_ms=2200
    const defaultsCfg = apiMod.normalizeSystemConfig({});
    assert.equal(defaultsCfg.phone_casual_mode, true);
    assert.equal(defaultsCfg.phone_debounce_enabled, true);
    assert.equal(defaultsCfg.phone_debounce_ms, 2200);

    // 2) Explicit false / string 'false' / 0 are faithfully respected
    assert.equal(apiMod.normalizeSystemConfig({ phone_casual_mode: false }).phone_casual_mode, false);
    assert.equal(apiMod.normalizeSystemConfig({ phone_casual_mode: 'false' }).phone_casual_mode, false);
    assert.equal(apiMod.normalizeSystemConfig({ phone_casual_mode: 0 }).phone_casual_mode, false);
    assert.equal(apiMod.normalizeSystemConfig({ phone_casual_mode: true }).phone_casual_mode, true);
    assert.equal(apiMod.normalizeSystemConfig({ phone_casual_mode: null }).phone_casual_mode, true);

    // 3) Wrapped `{ config: ... }` payload preserves custom backend phone_debounce_ms
    const customCfg = apiMod.normalizeSystemConfig({
      config: {
        phone_casual_mode: false,
        phone_debounce_enabled: true,
        phone_debounce_ms: 3400,
      },
    });
    assert.equal(customCfg.phone_casual_mode, false);
    assert.equal(customCfg.phone_debounce_ms, 3400);

    // 4) Zero or numeric string backend debounce values are preserved; invalid values fall back to 2200
    assert.equal(apiMod.normalizeSystemConfig({ phone_debounce_ms: 0 }).phone_debounce_ms, 0);
    assert.equal(apiMod.normalizeSystemConfig({ phone_debounce_ms: '1600' }).phone_debounce_ms, 1600);
    assert.equal(apiMod.normalizeSystemConfig({ phone_debounce_ms: null }).phone_debounce_ms, 2200);
    assert.equal(apiMod.normalizeSystemConfig({ phone_debounce_ms: 'bad' }).phone_debounce_ms, 2200);

    // 5) normalizeMessage preserves burst metadata fields cleanly
    const burstMsg = apiMod.normalizeMessage({
      id: 101,
      seq: 11,
      channel: 'phone',
      room_key: 'phone:dm:char_linxi',
      sender_type: 'character',
      sender_id: 'char_linxi',
      content: '我刚回屋',
      metadata_json: JSON.stringify({
        burst_group_id: 'burst_abc123',
        burst_index: 0,
        burst_total: 2,
      }),
      created_at: '2026-12-28T10:00:01.000Z',
    });
    assert.equal(burstMsg.metadata?.burst_group_id, 'burst_abc123');
    assert.equal(burstMsg.metadata?.burst_index, 0);
    assert.equal(burstMsg.metadata?.burst_total, 2);

    const invalidBurstMsg = apiMod.normalizeMessage({
      id: 102,
      seq: 12,
      channel: 'phone',
      room_key: 'phone:dm:char_linxi',
      sender_type: 'character',
      sender_id: 'char_linxi',
      content: '普通消息',
      metadata: {
        burst_group_id: '   ',
        burst_index: -1,
        burst_total: 0,
      },
      created_at: '2026-12-28T10:00:02.000Z',
    });
    assert.equal(invalidBurstMsg.metadata?.burst_group_id, undefined);
    assert.equal(invalidBurstMsg.metadata?.burst_index, undefined);
    assert.equal(invalidBurstMsg.metadata?.burst_total, undefined);
  } finally {
    await server.close();
  }
});

test('ProvidersSettingsPage exposes pref-phone-casual-mode toggle, 2200ms debounce fallback, dirty tracking, and save payload', () => {
  const settingsSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, 'src', 'pages', 'ProvidersSettingsPage.tsx'),
    'utf8',
  );

  // 1) Toggle testid, semantic label, switch role & aria bindings
  assert.ok(
    settingsSrc.includes('data-testid="pref-phone-casual-mode"'),
    'ProvidersSettingsPage must expose data-testid="pref-phone-casual-mode"',
  );
  assert.match(
    settingsSrc,
    /htmlFor=\{phoneCasualToggleId\}[\s\S]{0,200}手机真人打字模式/,
    'Phone casual mode toggle must use a semantic <label htmlFor={phoneCasualToggleId}>',
  );
  assert.match(
    settingsSrc,
    /id=\{phoneCasualToggleId\}[\s\S]{0,260}data-testid="pref-phone-casual-mode"[\s\S]{0,160}checked=\{phoneCasualMode\}/,
    'pref-phone-casual-mode input must bind id and checked={phoneCasualMode}',
  );

  // 2) State initialization, dirty checks, hydration sync, and save payload binding
  assert.ok(
    settingsSrc.includes('const [phoneCasualMode, setPhoneCasualMode] = useState(true);'),
    'phoneCasualMode state must default to true',
  );
  assert.ok(
    settingsSrc.includes('const [phoneDebounceMs, setPhoneDebounceMs] = useState(DEFAULT_PHONE_DEBOUNCE_MS);'),
    'phoneDebounceMs state must default to DEFAULT_PHONE_DEBOUNCE_MS (2200)',
  );
  assert.ok(
    settingsSrc.includes('curDraft.phoneCasualMode !== (prevProfileCfg.phone_casual_mode ?? true)'),
    'isProfileDirty must track phoneCasualMode changes',
  );
  assert.ok(
    settingsSrc.includes('const profilePrefsDirty = useMemo(') &&
      settingsSrc.includes('phoneCasualMode !== (systemConfig.phone_casual_mode ?? true)'),
    'profilePrefsDirty must track phoneCasualMode changes',
  );
  assert.match(
    settingsSrc,
    /api\.updateSystemConfig\(\{[\s\S]{0,600}phone_casual_mode:\s*phoneCasualMode,/,
    'handleSaveProfileAndPrefs must submit phone_casual_mode to api.updateSystemConfig',
  );
  assert.ok(
    !settingsSrc.includes('phone_debounce_ms ?? 2000') &&
      !settingsSrc.includes('Number(phoneDebounceMs) || 2000'),
    'Legacy 2000ms fallbacks for phone_debounce_ms must all be upgraded to DEFAULT_PHONE_DEBOUNCE_MS',
  );

  // 3) Updated debounce description copy
  assert.ok(
    settingsSrc.includes('Web/APK/QQ 通用') && settingsSrc.includes('晚安/早安/拜拜'),
    'Phone debounce copy must document Web/APK/QQ support and immediate closing phrases',
  );
});

test('multi-bubble phone burst sequence streams seamlessly without double typing bubbles or deleting m1, and survives interruption', () => {
  const registry = new StreamDraftRegistry();
  const charMap = new Map([['char_linxi', { name: '林汐' }]]);
  let nextTempId = -1;
  const alloc = () => nextTempId--;

  let messages: TimelineMessage[] = [];
  let airStatus = formatTypingStatus(['char_linxi'], charMap, 'phone');

  // Step 1: character_start(d1)
  const start1 = registry.startDraft('char_linxi', 'draft_b1', alloc);
  assert.equal(start1.status, 'created');
  messages = [
    ...messages,
    {
      ...makePersistedCharMsg(start1.draft.tempId, 0, '', {
        _streaming: true,
        _draft_id: 'draft_b1',
      }),
    },
  ];
  airStatus = applyAirTypingSseStep(
    airStatus,
    { type: 'character_start', characterId: 'char_linxi' },
    charMap,
    'phone',
  );
  // Bottom capsule vanishes while streaming bubble d1 renders single typing indicator
  assert.equal(resolveVisibleAirTypingStatus(airStatus, messages, charMap, 'phone'), null);

  // Step 2: content_delta(d1) -> character_done(d1, m1) -> message.new(m1)
  const delta1 = registry.applyDelta({
    rawCid: 'char_linxi',
    rawDraftId: 'draft_b1',
    kind: 'content',
    delta: '我刚回屋',
    deltaSeq: 1,
    allocateTempId: alloc,
  });
  assert.equal(delta1.status, 'applied');
  registry.drainPendingDeltasByTempId();

  const m1 = makePersistedCharMsg(101, 10, '我刚回屋', {
    metadata: { burst_group_id: 'burst_g1', burst_index: 0, burst_total: 2 },
  });
  const done1 = registry.consumeForCompletion({ cid: 'char_linxi', rawDraftId: 'draft_b1' });
  assert.equal(done1.replaceTempId, start1.draft.tempId);
  messages = upsertPersistedMessage(
    messages,
    { message: m1, hasExplicitContent: true, hasExplicitThought: false },
    done1.replaceTempId,
  );

  // Delayed/duplicate message.new(m1) after character_done(d1)
  const dupNew1 = registry.consumeForCompletion({
    cid: 'char_linxi',
    rawDraftId: 'draft_b1',
    alreadyPersisted: true,
  });
  assert.equal(dupNew1.replaceTempId, null);
  messages = upsertPersistedMessage(
    messages,
    { message: m1, hasExplicitContent: true, hasExplicitThought: false },
    dupNew1.replaceTempId,
  );
  assert.deepEqual(
    messages.map((m) => ({ id: m.id, streaming: m._streaming, content: m.content })),
    [{ id: 101, streaming: false, content: '我刚回屋' }],
  );

  // Step 3: character_start(d2) during typing pause — must NOT be stale, must preserve m1, single typing bubble
  const start2 = registry.startDraft('char_linxi', 'draft_b2', alloc);
  assert.equal(start2.status, 'created');
  assert.deepEqual(start2.evictedTempIds, []);
  messages = [
    ...messages,
    makePersistedCharMsg(start2.draft.tempId, 0, '', {
      _streaming: true,
      _draft_id: 'draft_b2',
    }),
  ];
  assert.equal(messages.filter((m) => m._streaming).length, 1);
  assert.equal(messages.some((m) => m.id === 101 && !m._streaming), true);
  assert.equal(resolveVisibleAirTypingStatus(airStatus, messages, charMap, 'phone'), null);

  // Step 4: Branch A — User interrupts during d2 pause -> only unpersisted d2 is dropped, m1 stays intact
  const interruptedTimeline = prepareTimelineForInterruptSend(
    messages,
    makePersistedCharMsg(-99, 0, '等等先别急', {
      sender_type: 'user',
      sender_id: 'user',
      _streaming: false,
      _pending: true,
    }),
  );
  assert.deepEqual(
    interruptedTimeline.map((m) => ({ id: m.id, sender: m.sender_type, content: m.content })),
    [
      { id: 101, sender: 'character', content: '我刚回屋' },
      { id: -99, sender: 'user', content: '等等先别急' },
    ],
  );

  // Step 5: Branch B — Normal completion of d2 -> m2 persisted cleanly right after m1
  const delta2 = registry.applyDelta({
    rawCid: 'char_linxi',
    rawDraftId: 'draft_b2',
    kind: 'content',
    delta: '膜到了',
    deltaSeq: 1,
    allocateTempId: alloc,
  });
  assert.equal(delta2.status, 'applied');
  registry.drainPendingDeltasByTempId();

  const m2 = makePersistedCharMsg(102, 11, '膜到了', {
    metadata: { burst_group_id: 'burst_g1', burst_index: 1, burst_total: 2 },
  });
  const done2 = registry.consumeForCompletion({ cid: 'char_linxi', rawDraftId: 'draft_b2' });
  assert.equal(done2.replaceTempId, start2.draft.tempId);
  messages = upsertPersistedMessage(
    messages,
    { message: m2, hasExplicitContent: true, hasExplicitThought: false },
    done2.replaceTempId,
  );
  assert.deepEqual(
    messages.map((m) => ({ id: m.id, streaming: m._streaming, content: m.content })),
    [
      { id: 101, streaming: false, content: '我刚回屋' },
      { id: 102, streaming: false, content: '膜到了' },
    ],
  );
});

test('ChatRoomPage burst regenerate helpers collect, capture multi-id recalls, and restore entire burst group on failure', async () => {
  const server = await createServer({
    root: FRONTEND_ROOT,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    resolve: {
      alias: {
        'react-router-dom': path.join(
          FRONTEND_ROOT,
          'node_modules/react-router-dom/dist/index.mjs',
        ),
      },
    },
    server: { middlewareMode: true, hmr: false },
  });

  try {
    const chatMod = (await server.ssrLoadModule('/src/pages/ChatRoomPage.tsx')) as {
      collectBurstSiblingMessages: (
        messages: ReadonlyArray<TimelineMessage>,
        target: TimelineMessage,
      ) => TimelineMessage[];
      filterRegenerateRelatedRecalledIds: (
        recalledIds: Iterable<number>,
        target: TimelineMessage | undefined,
        ...sources: ReadonlyArray<
          ReadonlyMap<number, TimelineMessage> | ReadonlyArray<TimelineMessage> | undefined
        >
      ) => Set<number>;
      mergeRegenerateOriginalMessages: (
        existing: ReadonlyArray<TimelineMessage> | undefined,
        recalledIds: Iterable<number>,
        ...sources: ReadonlyArray<
          ReadonlyMap<number, TimelineMessage> | ReadonlyArray<TimelineMessage> | undefined
        >
      ) => TimelineMessage[];
      parseRestoredMessagesFromEvent: (
        raw: Record<string, unknown>,
        activeRoomKey?: string,
      ) => {
        roomKey: string | undefined;
        runId: string | null;
        messageIds: Set<number>;
        messages: TimelineMessage[];
      } | null;
      shouldConsumeRestoredForActiveRegenerate: (
        restoredIds: Iterable<number>,
        restoredRunId: string | null | undefined,
        session: {
          runId?: string | null;
          regenerateTargetMsg?: Pick<TimelineMessage, 'id'> | null;
          regenerateOriginalMsgs?: ReadonlyArray<Pick<TimelineMessage, 'id'>> | null;
        } | null | undefined,
      ) => boolean;
      restoreMessagesInTimeline: (
        prev: TimelineMessage[],
        targets: ReadonlyArray<TimelineMessage>,
        opts?: { overwriteExisting?: boolean },
      ) => TimelineMessage[];
    };

    const userMsg = makePersistedCharMsg(100, 1, '你回去了吗', {
      sender_type: 'user',
      sender_id: 'user',
    });
    const b1 = makePersistedCharMsg(101, 2, '我刚回屋', {
      metadata: { burst_group_id: 'burst_grp_1', burst_index: 0, burst_total: 3 },
    });
    const b2 = makePersistedCharMsg(102, 3, '快递膜到了', {
      metadata: { burst_group_id: 'burst_grp_1', burst_index: 1, burst_total: 3 },
    });
    const b3 = makePersistedCharMsg(103, 4, '待会儿贴上', {
      metadata: { burst_group_id: 'burst_grp_1', burst_index: 2, burst_total: 3 },
    });
    const otherGroup = makePersistedCharMsg(104, 5, '另一组拆条消息', {
      metadata: { burst_group_id: 'burst_grp_2', burst_index: 0, burst_total: 1 },
    });
    const standaloneSameChar = makePersistedCharMsg(105, 6, '同角色无关单条消息');
    const otherCharCollision = makePersistedCharMsg(106, 7, '另一角色消息', {
      sender_id: 'char_baitao',
      metadata: { burst_group_id: 'burst_grp_1', burst_index: 0, burst_total: 1 },
    });

    const fullTimeline = [
      userMsg,
      b1,
      b2,
      b3,
      otherGroup,
      standaloneSameChar,
      otherCharCollision,
    ];

    // 1) Clicking any bubble in a burst group collects the entire sibling group only
    const siblings = chatMod.collectBurstSiblingMessages(fullTimeline, b2);
    assert.deepEqual(
      siblings.map((m) => m.id),
      [101, 102, 103],
    );

    // 2) Codex #6: WS message.recalled for unrelated messages in the same room during regenerate
    //    must NEVER be captured into rollback originals or resurrected on failure
    const snapshotById = new Map(fullTimeline.map((m) => [m.id, m]));
    const filteredFromMixedWsRecall = chatMod.filterRegenerateRelatedRecalledIds(
      [100, 101, 102, 103, 104, 105, 106, 999],
      b2,
      snapshotById,
    );
    assert.deepEqual(
      Array.from(filteredFromMixedWsRecall).sort((a, b) => a - b),
      [101, 102, 103],
    );

    // Non-burst single message regenerate only allows its own target id
    const filteredSingleTarget = chatMod.filterRegenerateRelatedRecalledIds(
      [101, 104, 105],
      standaloneSameChar,
      snapshotById,
    );
    assert.deepEqual(Array.from(filteredSingleTarget), [105]);

    // Capture from WS recall after another client independently recalled unrelated message 105
    const unrelatedWsIds = chatMod.filterRegenerateRelatedRecalledIds([105], b2, snapshotById);
    assert.equal(unrelatedWsIds.size, 0);
    const capturedWithUnrelatedWs = chatMod.mergeRegenerateOriginalMessages(
      [b2],
      [...filteredFromMixedWsRecall, ...unrelatedWsIds],
      snapshotById,
    );
    assert.deepEqual(
      capturedWithUnrelatedWs.map((m) => m.id),
      [101, 102, 103],
    );

    // 3) Simulate recall removing burst group [101,102,103] AND another client recalling 105;
    //    when regenerate fails, ONLY [101,102,103] are restored — 105 stays recalled and never resurrects!
    const removedSet = new Set([101, 102, 103, 105]);
    const afterRecall = fullTimeline.filter((m) => !removedSet.has(m.id));
    assert.deepEqual(
      afterRecall.map((m) => m.id),
      [100, 104, 106],
    );

    const restored = chatMod.restoreMessagesInTimeline(afterRecall, capturedWithUnrelatedWs);
    assert.deepEqual(
      restored.map((m) => m.id),
      [100, 101, 102, 103, 104, 106],
    );

    // 4) Idempotency: restoring again must not duplicate any message
    const restoredAgain = chatMod.restoreMessagesInTimeline(restored, capturedWithUnrelatedWs);
    assert.deepEqual(
      restoredAgain.map((m) => m.id),
      [100, 101, 102, 103, 104, 106],
    );

    // 5) Codex #1: Authoritative backend `restored` / WS `message.restored` event parsing & timeline merge
    const crossRoomEvent = chatMod.parseRestoredMessagesFromEvent(
      {
        payload: {
          room_key: 'phone:dm:char_other',
          message_ids: [101],
          messages: [{ id: 101, seq: 2, room_key: 'phone:dm:char_other', content: '别的房间' }],
        },
      },
      'phone:dm:char_linxi',
    );
    assert.equal(crossRoomEvent, null);

    const parsedRestored = chatMod.parseRestoredMessagesFromEvent(
      {
        payload: {
          room_key: 'phone:dm:char_linxi',
          run_id: 'run_regen_current',
          message_ids: [101, 102],
          messages: [
            {
              id: 101,
              seq: 2,
              channel: 'phone',
              room_key: 'phone:dm:char_linxi',
              sender_type: 'character',
              sender_id: 'char_linxi',
              content: '我刚回屋（权威回滚）',
              metadata_json: JSON.stringify({
                burst_group_id: 'burst_grp_1',
                burst_index: 0,
                burst_total: 2,
              }),
              created_at: '2026-12-28T10:00:02.000Z',
            },
            {
              id: 102,
              seq: 3,
              channel: 'phone',
              room_key: 'phone:dm:char_linxi',
              sender_type: 'character',
              sender_id: 'char_linxi',
              content: '快递膜到了（权威回滚）',
              metadata: {
                burst_group_id: 'burst_grp_1',
                burst_index: 1,
                burst_total: 2,
              },
              created_at: '2026-12-28T10:00:03.000Z',
            },
          ],
        },
      },
      'phone:dm:char_linxi',
    );
    assert.ok(parsedRestored);
    assert.equal(parsedRestored.runId, 'run_regen_current');
    assert.deepEqual(
      parsedRestored.messages.map((m) => m.id),
      [101, 102],
    );
    assert.equal(parsedRestored.messages[0].metadata?.burst_group_id, 'burst_grp_1');

    // 6) Codex R2 P2-3: Unrelated same-room `message.restored` (different message IDs or different run_id)
    //    must merge into the timeline WITHOUT consuming the active regenerate session's rollback snapshot
    const activeRegenSession = {
      runId: 'run_regen_current',
      regenerateTargetMsg: b2,
      regenerateOriginalMsgs: [b1, b2, b3],
    };
    const unrelatedRestoredEvent = chatMod.parseRestoredMessagesFromEvent(
      {
        payload: {
          room_key: 'phone:dm:char_linxi',
          run_id: 'run_other_client',
          message_ids: [105],
          messages: [
            {
              id: 105,
              seq: 6,
              channel: 'phone',
              room_key: 'phone:dm:char_linxi',
              sender_type: 'character',
              sender_id: 'char_linxi',
              content: '另一端恢复的无关消息',
              created_at: '2026-12-28T10:00:06.000Z',
            },
          ],
        },
      },
      'phone:dm:char_linxi',
    );
    assert.ok(unrelatedRestoredEvent);
    assert.equal(unrelatedRestoredEvent.runId, 'run_other_client');
    // Unrelated ID + different run_id -> MUST NOT consume active regenerate session
    assert.equal(
      chatMod.shouldConsumeRestoredForActiveRegenerate(
        unrelatedRestoredEvent.messageIds,
        unrelatedRestoredEvent.runId,
        activeRegenSession,
      ),
      false,
    );
    // Unrelated ID with no run_id -> MUST NOT consume active regenerate session
    assert.equal(
      chatMod.shouldConsumeRestoredForActiveRegenerate(
        [105],
        null,
        activeRegenSession,
      ),
      false,
    );
    // Overlapping ID from an explicitly DIFFERENT run_id (e.g. superseded run_A exiting while run_B owns session) -> MUST NOT consume run_B
    assert.equal(
      chatMod.shouldConsumeRestoredForActiveRegenerate(
        [101, 102],
        'run_older_superseded',
        activeRegenSession,
      ),
      false,
    );
    // Matching run_id -> MUST consume active regenerate session
    assert.equal(
      chatMod.shouldConsumeRestoredForActiveRegenerate(
        parsedRestored.messageIds,
        parsedRestored.runId,
        activeRegenSession,
      ),
      true,
    );
    // Matching target/original ID intersection when session has no runId yet (or legacy event omits run_id) -> MUST consume
    assert.equal(
      chatMod.shouldConsumeRestoredForActiveRegenerate(
        [101, 102],
        null,
        { regenerateTargetMsg: b2, regenerateOriginalMsgs: [b1, b2, b3] },
      ),
      true,
    );
    assert.equal(
      chatMod.shouldConsumeRestoredForActiveRegenerate(
        [102],
        'run_regen_current',
        { runId: null, regenerateTargetMsg: b2, regenerateOriginalMsgs: [b1, b2, b3] },
      ),
      true,
    );
    // Unrelated message still merges cleanly into the timeline without touching unrelated regenerate originals
    const timelineAfterUnrelatedRestore = chatMod.restoreMessagesInTimeline(
      [userMsg, otherGroup],
      unrelatedRestoredEvent.messages,
      { overwriteExisting: true },
    );
    assert.deepEqual(
      timelineAfterUnrelatedRestore.map((m) => m.id),
      [100, 104, 105],
    );

    // Also verifies degraded quote blocks pointing at restored messages recover, while genuinely recalled quotes stay recalled
    const degradedQuoteTo101 = makePersistedCharMsg(108, 8, '好呀', {
      sender_type: 'user',
      sender_id: 'user',
      reply_to_message_id: 101,
      reply_to: {
        id: 101,
        sender_type: 'character',
        sender_id: 'char_linxi',
        sender_name: '林汐',
        excerpt: '',
        has_attachments: false,
        attachment_count: 0,
        recalled: true,
      },
    });
    const degradedQuoteTo105 = makePersistedCharMsg(109, 9, '这条引用的 105 确实被撤回了', {
      sender_type: 'user',
      sender_id: 'user',
      reply_to_message_id: 105,
      reply_to: {
        id: 105,
        sender_type: 'character',
        sender_id: 'char_linxi',
        sender_name: '林汐',
        excerpt: '',
        has_attachments: false,
        attachment_count: 0,
        recalled: true,
      },
    });
    const mergedAuthoritative = chatMod.restoreMessagesInTimeline(
      [userMsg, degradedQuoteTo101, degradedQuoteTo105],
      parsedRestored.messages,
      { overwriteExisting: true },
    );
    assert.deepEqual(
      mergedAuthoritative.map((m) => m.id),
      [100, 101, 102, 108, 109],
    );
    assert.equal(mergedAuthoritative.find((m) => m.id === 101)?.content, '我刚回屋（权威回滚）');
    assert.equal(mergedAuthoritative.find((m) => m.id === 108)?.reply_to?.recalled, false);
    assert.equal(
      mergedAuthoritative.find((m) => m.id === 108)?.reply_to?.excerpt,
      '我刚回屋（权威回滚）',
    );
    assert.equal(mergedAuthoritative.find((m) => m.id === 109)?.reply_to?.recalled, true);
  } finally {
    await server.close();
  }
});

test('ChatRoomPage wires regenerating/recalled multi-id SSE handling, WS recall scoping, message.restored, and phone interrupt send', () => {
  const chatSrc = fs.readFileSync(
    path.join(FRONTEND_ROOT, 'src', 'pages', 'ChatRoomPage.tsx'),
    'utf8',
  );

  assert.ok(
    chatSrc.includes("case 'regenerating':") && chatSrc.includes("case 'recalled':"),
    'ChatRoomPage SSE handler must process both regenerating and recalled multi-id events',
  );
  assert.ok(
    chatSrc.includes("case 'restored':") &&
      chatSrc.includes("townWs.subscribeTypes(['message.restored']") &&
      chatSrc.includes('shouldConsumeRestoredForActiveRegenerate(messageIds, parsed.runId, targetSession)'),
    'ChatRoomPage must subscribe to WS message.restored, handle SSE restored events, and guard active session consumption',
  );
  assert.ok(
    chatSrc.includes('captureRegenerateOriginals(session, recalledSet, { trustedSse: true });') &&
      chatSrc.includes('captureRegenerateOriginals(activeSession, recalledSet, { trustedSse: false });') &&
      chatSrc.includes('applyRecalledIdsToRoomState(recalledSet);'),
    'ChatRoomPage must isolate WS recall capture with trustedSse: false while trusting own regenerate SSE stream',
  );
  assert.match(
    chatSrc,
    /const allowInterruptSend =[\s\S]{0,180}mode === 'phone'/,
    'allowInterruptSend must cover phone DMs so users can debounce-burst and interrupt mid-burst typing',
  );
});
