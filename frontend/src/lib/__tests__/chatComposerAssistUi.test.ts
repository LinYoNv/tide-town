import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

const CHAT_COMPOSER_PATH = path.join(
  FRONTEND_ROOT,
  'src',
  'components',
  'chat',
  'ChatComposer.tsx',
);
const CHAT_ROOM_PAGE_PATH = path.join(
  FRONTEND_ROOT,
  'src',
  'pages',
  'ChatRoomPage.tsx',
);
const WORLD_THEMES_CSS_PATH = path.join(
  FRONTEND_ROOT,
  'src',
  'styles',
  'world-themes.css',
);

function makeBaseComposerProps(overrides: Record<string, unknown> = {}) {
  return {
    roomKey: 'room:home_living',
    mode: 'in_person' as const,
    isGroup: false,
    blockedSameRoom: false,
    guardTargetRoomId: null,
    onGotoGuardRoom: () => {},
    replyTarget: null,
    onCancelReply: () => {},
    pendingAttachments: [],
    onRemovePendingAttachment: () => {},
    uploadingCount: 0,
    sending: false,
    allowInterruptSend: false,
    submittingSend: false,
    onUploadFiles: () => {},
    onSendText: () => true,
    onStop: () => {},
    fileInputRef: { current: null },
    textareaRef: { current: null },
    ...overrides,
  };
}

function createFakeSessionStorage(initial: Record<string, string> = {}) {
  const store = new Map<string, string>(Object.entries(initial));
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => {
      store.set(key, String(value));
    },
    removeItem: (key: string) => {
      store.delete(key);
    },
  };
}

test('ChatComposer SSR renders AI assist button with accessible attributes, gating, ordering, and draft-aware labels', async () => {
  const server = await createServer({
    root: FRONTEND_ROOT,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { middlewareMode: true, hmr: false },
  });

  try {
    const composerMod = (await server.ssrLoadModule(
      '/src/components/chat/ChatComposer.tsx',
    )) as {
      ChatComposer: React.ComponentType<Record<string, unknown>>;
    };
    const draftsMod = (await server.ssrLoadModule('/src/lib/chatDrafts.ts')) as {
      saveChatDraft: (roomKey: string, text: string) => boolean;
    };

    const noopAssist = async () => ({
      text: '试写一条自然回复',
      mode: 'compose' as const,
      preset: 'auto',
    });

    // 1) With onAssistDraft + empty draft: renders button right of textarea & left of send button
    const htmlWithAssist = renderToStaticMarkup(
      React.createElement(
        composerMod.ChatComposer,
        makeBaseComposerProps({
          onAssistDraft: noopAssist,
          assistPresetLabel: '沉浸 RP',
        }),
      ),
    );
    const assistBtnMatch = htmlWithAssist.match(
      /<button[^>]*data-testid="chat-assist-btn"[^>]*>/,
    );
    assert.ok(assistBtnMatch, 'ChatComposer must render data-testid="chat-assist-btn" when onAssistDraft is provided');
    const assistBtnTag = assistBtnMatch[0];
    assert.match(assistBtnTag, /\btype="button"/);
    assert.match(assistBtnTag, /\baria-label="AI 帮写回复"/);
    assert.match(assistBtnTag, /\btitle="AI 帮写回复（风格：沉浸 RP）"/);
    assert.ok(
      assistBtnTag.includes('w-[42px]') && assistBtnTag.includes('h-[42px]'),
      'AI assist button must use compact w-[42px] h-[42px] footprint for 390px mobile safety',
    );
    assert.equal(
      /\bdisabled(?:=|\s|>)/.test(assistBtnTag),
      false,
      'AI assist button should be enabled when idle',
    );
    assert.equal(
      htmlWithAssist.includes('data-testid="chat-assist-bar"'),
      false,
      'Assist undo bar should stay hidden before any assist result is generated',
    );

    const inputIdx = htmlWithAssist.indexOf('data-testid="chat-input"');
    const assistIdx = htmlWithAssist.indexOf('data-testid="chat-assist-btn"');
    const sendIdx = htmlWithAssist.indexOf('data-testid="chat-send"');
    assert.ok(inputIdx > 0 && assistIdx > inputIdx && sendIdx > assistIdx, 'Assist button must sit between textarea and send button');

    // 2) Without onAssistDraft: button is omitted completely
    const htmlWithoutAssist = renderToStaticMarkup(
      React.createElement(composerMod.ChatComposer, makeBaseComposerProps()),
    );
    assert.equal(htmlWithoutAssist.includes('data-testid="chat-assist-btn"'), false);
    assert.ok(htmlWithoutAssist.includes('data-testid="chat-input"'));

    // 3) Disabled gating: sending without interrupt or submittingSend disables assist button;
    //    allowInterruptSend keeps it interactive while sending.
    const htmlSendingBlocked = renderToStaticMarkup(
      React.createElement(
        composerMod.ChatComposer,
        makeBaseComposerProps({
          onAssistDraft: noopAssist,
          sending: true,
          allowInterruptSend: false,
        }),
      ),
    );
    const sendingBlockedTag = htmlSendingBlocked.match(
      /<button[^>]*data-testid="chat-assist-btn"[^>]*>/,
    )?.[0];
    assert.ok(sendingBlockedTag && /\bdisabled(?:=|\s|>)/.test(sendingBlockedTag));
    assert.ok(
      htmlSendingBlocked.indexOf('data-testid="chat-assist-btn"') <
        htmlSendingBlocked.indexOf('data-testid="chat-stop"'),
      'Assist button must stay left of stop button during generation',
    );

    const htmlSendingInterrupt = renderToStaticMarkup(
      React.createElement(
        composerMod.ChatComposer,
        makeBaseComposerProps({
          onAssistDraft: noopAssist,
          sending: true,
          allowInterruptSend: true,
        }),
      ),
    );
    const sendingInterruptTag = htmlSendingInterrupt.match(
      /<button[^>]*data-testid="chat-assist-btn"[^>]*>/,
    )?.[0];
    assert.ok(sendingInterruptTag && !/\bdisabled(?:=|\s|>)/.test(sendingInterruptTag));

    const htmlSubmitting = renderToStaticMarkup(
      React.createElement(
        composerMod.ChatComposer,
        makeBaseComposerProps({
          onAssistDraft: noopAssist,
          submittingSend: true,
        }),
      ),
    );
    const submittingTag = htmlSubmitting.match(
      /<button[^>]*data-testid="chat-assist-btn"[^>]*>/,
    )?.[0];
    assert.ok(submittingTag && /\bdisabled(?:=|\s|>)/.test(submittingTag));

    // 4) Non-empty draft restored from sessionStorage switches accessible label/title to expand mode
    const prevWindow = (globalThis as { window?: unknown }).window;
    const fakeStorage = createFakeSessionStorage();
    (globalThis as { window?: unknown }).window = { sessionStorage: fakeStorage };
    try {
      draftsMod.saveChatDraft('room:home_kitchen', '晚上想吃拉面');
      const htmlWithDraft = renderToStaticMarkup(
        React.createElement(
          composerMod.ChatComposer,
          makeBaseComposerProps({
            roomKey: 'room:home_kitchen',
            onAssistDraft: noopAssist,
            assistPresetLabel: '轻松口语',
          }),
        ),
      );
      const expandBtnTag = htmlWithDraft.match(
        /<button[^>]*data-testid="chat-assist-btn"[^>]*>/,
      )?.[0];
      assert.ok(expandBtnTag);
      assert.match(expandBtnTag, /\baria-label="AI 扩写润色当前草稿"/);
      assert.match(expandBtnTag, /\btitle="AI 扩写润色当前草稿（风格：轻松口语）"/);
    } finally {
      if (prevWindow === undefined) {
        delete (globalThis as { window?: unknown }).window;
      } else {
        (globalThis as { window?: unknown }).window = prevWindow;
      }
    }

    // 5) blockedSameRoom=true renders guard notice and hides both textarea and assist button
    const htmlBlocked = renderToStaticMarkup(
      React.createElement(
        composerMod.ChatComposer,
        makeBaseComposerProps({
          mode: 'phone',
          dmCharName: '林汐',
          dmCharRoomName: '客厅',
          blockedSameRoom: true,
          guardTargetRoomId: 'home_living',
          onAssistDraft: noopAssist,
        }),
      ),
    );
    assert.ok(htmlBlocked.includes('data-testid="phone-same-room-guard"'));
    assert.equal(htmlBlocked.includes('data-testid="chat-input"'), false);
    assert.equal(htmlBlocked.includes('data-testid="chat-assist-btn"'), false);
  } finally {
    await server.close();
  }
});

test('ChatComposer.tsx enforces non-destructive undo/retry, AbortController room isolation, and never auto-sends', () => {
  const src = fs.readFileSync(CHAT_COMPOSER_PATH, 'utf8');

  // Assist bar testIds & non-destructive actions
  for (const required of [
    'data-testid="chat-assist-btn"',
    'data-testid="chat-assist-bar"',
    'data-testid="chat-assist-retry"',
    'data-testid="chat-assist-undo"',
    'data-testid="chat-assist-dismiss"',
    'aria-busy={assisting || undefined}',
    '取消 AI 帮写',
    '点击取消 AI 帮写',
    'AI 扩写润色当前草稿',
    'AI 帮写回复',
    'AI 已扩写草稿',
    'AI 已帮写回复',
    'runAssist(assistUndoState.originalDraft)',
    'new AbortController()',
    'activeRoomKeyRef.current !== originRoomKey',
    'worldEpoch?: number;',
    'activeWorldEpochRef.current !== originWorldEpoch',
    'draftTextRef.current !== expectedDraftAtStart',
    'assistExpectedDraftRef.current',
    'invalidateAssistForDraftChange',
    'applyUserDraftChange(e.target.value)',
    'applyUserDraftChange(nextText)',
    'applyUserDraftChange(next)',
    '[roomKey, worldEpoch, abortActiveAssist, updateAssistUndoState]',
  ]) {
    assert.ok(
      src.includes(required),
      `ChatComposer.tsx must contain assist UI/safety contract: ${required}`,
    );
  }

  // Verify draft edit invalidation aborts in-flight assist & clears stale undo state
  const invalidateMatch = src.match(
    /const invalidateAssistForDraftChange = useCallback\([\s\S]*?\n  \);/,
  );
  assert.ok(
    invalidateMatch,
    'Could not locate invalidateAssistForDraftChange in ChatComposer.tsx',
  );
  assert.ok(
    invalidateMatch[0].includes('abortActiveAssist()') &&
      invalidateMatch[0].includes('updateAssistUndoState(null)'),
    'invalidateAssistForDraftChange must abort in-flight assist and clear stale undo state',
  );

  // runAssist must never call onSendText or triggerSend (strictly non-auto-send)
  const runAssistMatch = src.match(/const runAssist = useCallback\([\s\S]*?\n  \);/);
  assert.ok(runAssistMatch, 'Could not locate runAssist block in ChatComposer.tsx');
  assert.equal(
    /\b(?:onSendText|triggerSend)\s*\(/.test(runAssistMatch[0]),
    false,
    'runAssist must never auto-send the generated text',
  );
});

test('ChatRoomPage.tsx wires api.chatAssist and 1A joint_move user.moved smooth auto-navigation', () => {
  const src = fs.readFileSync(CHAT_ROOM_PAGE_PATH, 'utf8');

  // 1) AI assist wiring
  for (const token of [
    "from '../lib/chatAssistPresets'",
    'getChatAssistPresetMeta(systemConfig?.chat_assist_prompt_preset)',
    'const handleAssistDraft = useCallback(',
    'api.chatAssist(',
    'reply_to_message_id: replyId',
    "err.name === 'AbortError'",
    "draft.trim() ? 'AI 扩写失败' : 'AI 帮写失败'",
    'onAssistDraft={handleAssistDraft}',
    'assistPresetLabel={assistPresetLabel}',
    'const worldStateEpoch = useAppStore((s) => s.worldStateEpoch);',
    'worldStateEpochRef.current = worldStateEpoch;',
    'const originWorldEpoch = worldStateEpochRef.current;',
    'worldStateEpochRef.current !== originWorldEpoch',
    'worldEpoch={worldStateEpoch}',
  ]) {
    assert.ok(
      src.includes(token),
      `ChatRoomPage.tsx missing AI assist wiring: ${token}`,
    );
  }

  // 2) 1A joint_move user.moved WS listener + 700ms post-stream smooth transition
  for (const token of [
    'const JOINT_MOVE_NAV_DELAY_MS = 700;',
    "townWs.subscribeTypes(['user.moved']",
    "source !== 'joint_move'",
    "modeRef.current !== 'in_person'",
    'fromRoomId !== currentRoomId',
    'toRoomId === currentRoomId',
    'companion_names',
    'findRoomMeta(placesRef.current, toRoomId)',
    'setPendingJointMove(',
    'if (!pendingJointMove || sending',
    'setMovedNotice(null)',
    '已与 ${latest.companionLabel} 一同前往「${latest.toRoomName}」',
    '已一同前往「${latest.toRoomName}」',
    'navigate(`/room/${encodeURIComponent(latest.toRoomId)}`)',
    'clearJointMoveNavTimer',
  ]) {
    assert.ok(
      src.includes(token),
      `ChatRoomPage.tsx missing joint_move wiring: ${token}`,
    );
  }
});

test('ChatComposer.tsx dark-theme tokens are 100% mapped in world-themes.css with zero inline color/background styles', () => {
  const composerSrc = fs.readFileSync(CHAT_COMPOSER_PATH, 'utf8');
  const worldThemesCss = fs.readFileSync(WORLD_THEMES_CSS_PATH, 'utf8');

  const tokenRe =
    /(?:[a-z0-9-]+:)*(?:(?:bg|text|border|ring|outline|divide|from|via|to|accent)-\[#[0-9A-Fa-f]{3,8}\](?:\/\d+)?|(?:bg|ring)-white(?:\/\d+)?)/g;
  const usedTokens = new Set(Array.from(composerSrc.matchAll(tokenRe), (m) => m[0]));
  assert.ok(usedTokens.size > 0, 'Expected color tokens in ChatComposer.tsx');

  const unmapped = Array.from(usedTokens).filter(
    (token) => !worldThemesCss.includes(`[class~="${token}"]`),
  );
  assert.deepEqual(
    unmapped,
    [],
    `ChatComposer.tsx uses unmapped dark-theme tokens: ${unmapped.join(', ')}`,
  );

  // Zero inline style={{ ... color / background ... }} attributes in ChatComposer.tsx
  assert.equal(
    /style=\{\{[^}]*\b(?:color|background|backgroundColor)\b/i.test(composerSrc),
    false,
    'ChatComposer.tsx must not use hardcoded inline color/background styles',
  );
});
