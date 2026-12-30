import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import {
  CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH,
  CHAT_ASSIST_PROMPT_PRESETS,
  DEFAULT_CHAT_ASSIST_PRESET,
  getChatAssistPresetMeta,
} from '../chatAssistPresets.ts';
import type { ChatAssistPromptPreset, SystemConfig } from '../types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

const SETTINGS_PAGE_PATH = path.join(FRONTEND_ROOT, 'src', 'pages', 'ProvidersSettingsPage.tsx');
const WORLD_THEMES_CSS_PATH = path.join(FRONTEND_ROOT, 'src', 'styles', 'world-themes.css');

function extractBlockBetween(source: string, startMarker: string, endMarker: string): string {
  const start = source.indexOf(startMarker);
  assert.ok(start >= 0, `Could not find start marker: ${startMarker}`);
  const end = source.indexOf(endMarker, start + startMarker.length);
  assert.ok(end > start, `Could not find end marker: ${endMarker}`);
  return source.slice(start, end);
}

test('ProvidersSettingsPage mounts dedicated chat_assist card, purpose routing, unified save, and zero duplicate selectors', () => {
  const settingsSrc = fs.readFileSync(SETTINGS_PAGE_PATH, 'utf8');

  // 1) Purpose registration: in ALL_PURPOSES & TEXT_UTILITY_PURPOSES (feeds UTILITY_APPLY_PURPOSES), NOT in UTILITY_SUBTASKS
  const subtasksBlock = extractBlockBetween(
    settingsSrc,
    'const UTILITY_SUBTASKS:',
    'function getProtocolBadgeClass',
  );
  assert.equal(
    subtasksBlock.includes("'chat_assist'"),
    false,
    'chat_assist must NOT be duplicated inside collapsible UTILITY_SUBTASKS',
  );

  const textUtilityBlock = extractBlockBetween(
    settingsSrc,
    'const TEXT_UTILITY_PURPOSES:',
    'const TEXT_UTILITY_COUNT',
  );
  assert.ok(
    textUtilityBlock.includes("'chat_assist'"),
    'TEXT_UTILITY_PURPOSES must include chat_assist so apply-utility-default updates its model route',
  );

  const utilityApplyBlock = extractBlockBetween(
    settingsSrc,
    'const UTILITY_APPLY_PURPOSES:',
    'const PURPOSES_WITH_FALLBACK_EDITOR',
  );
  assert.ok(
    utilityApplyBlock.includes('...TEXT_UTILITY_PURPOSES'),
    'UTILITY_APPLY_PURPOSES must spread TEXT_UTILITY_PURPOSES',
  );

  const allPurposesBlock = extractBlockBetween(
    settingsSrc,
    'const ALL_PURPOSES:',
    'function getPurposeDisplayLabel',
  );
  assert.ok(
    allPurposesBlock.includes("'chat_assist'"),
    'ALL_PURPOSES must include chat_assist',
  );

  // 2) Exactly one renderRouteSelectors('chat_assist') across the whole page
  const chatAssistSelectorMatches = settingsSrc.match(/renderRouteSelectors\(\s*['"]chat_assist['"]/g) ?? [];
  assert.equal(
    chatAssistSelectorMatches.length,
    1,
    `Expected exactly 1 renderRouteSelectors('chat_assist'), found ${chatAssistSelectorMatches.length}`,
  );

  // 3) Card placement: immediately after decision_default card and before collapsible subtasks card
  const decisionCardIdx = settingsSrc.indexOf('data-testid="route-section-decision-default"');
  const chatAssistCardIdx = settingsSrc.indexOf('data-testid="route-card-chat-assist"');
  const subtasksCardIdx = settingsSrc.indexOf('data-testid="route-section-subtasks"');
  assert.ok(decisionCardIdx > 0, 'Missing route-section-decision-default');
  assert.ok(chatAssistCardIdx > 0, 'Missing route-card-chat-assist');
  assert.ok(subtasksCardIdx > 0, 'Missing route-section-subtasks');
  assert.ok(
    decisionCardIdx < chatAssistCardIdx && chatAssistCardIdx < subtasksCardIdx,
    'route-card-chat-assist must sit below route-section-decision-default and above route-section-subtasks',
  );

  // 4) Card contents, Modern Web Guidance labels, controls, and accessibility
  const cardBlock = settingsSrc.slice(chatAssistCardIdx, subtasksCardIdx);
  assert.ok(cardBlock.includes('AI 帮写与扩写'), 'Card must show title AI 帮写与扩写');
  assert.ok(cardBlock.includes('<Wand2'), 'Card title row must render Wand2 icon');
  assert.ok(cardBlock.includes('chat_assist'), 'Card must show chat_assist badge');
  assert.ok(
    cardBlock.includes('在聊天输入框旁一键代答或扩写草稿；留空模型时自动回落默认小模型或主对话模型'),
    'Card must show concise fallback description',
  );
  assert.ok(
    cardBlock.includes("renderRouteSelectors('chat_assist')"),
    'Card must render route selectors for chat_assist',
  );

  assert.match(
    cardBlock,
    /<label\b[^>]*htmlFor=\{chatAssistPresetSelectId\}[^>]*>\s*扩写 \/ 帮写提示词风格\s*<\/label>/,
    'Preset select must have an explicitly associated <label htmlFor={chatAssistPresetSelectId}>',
  );
  assert.match(
    cardBlock,
    /<select\b[^>]*id=\{chatAssistPresetSelectId\}[^>]*data-testid="chat-assist-preset-select"/,
    'Preset select must expose id={chatAssistPresetSelectId} and data-testid="chat-assist-preset-select"',
  );
  assert.ok(
    cardBlock.includes('CHAT_ASSIST_PROMPT_PRESETS.map('),
    'Preset select must render all presets from CHAT_ASSIST_PROMPT_PRESETS',
  );
  assert.ok(
    cardBlock.includes('data-testid="chat-assist-use-preset-template"') &&
      cardBlock.includes('以此为模板自定义') &&
      cardBlock.includes('activeChatAssistPresetMeta.templatePrompt'),
    'Built-in preset preview must offer template customization button seeded with templatePrompt',
  );
  assert.match(
    cardBlock,
    /<label\b[^>]*htmlFor=\{chatAssistCustomPromptId\}[^>]*>\s*自定义扩写提示词\s*<\/label>/,
    'Custom prompt textarea must have an explicitly associated <label htmlFor={chatAssistCustomPromptId}>',
  );
  assert.match(
    cardBlock,
    /<textarea\b[^>]*id=\{chatAssistCustomPromptId\}[^>]*data-testid="chat-assist-custom-prompt"[^>]*rows=\{4\}[^>]*maxLength=\{CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH\}/,
    'Custom prompt textarea must expose id, data-testid, rows={4}, and maxLength={CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH}',
  );
  assert.ok(
    cardBlock.includes('data-testid="chat-assist-custom-prompt-count"') &&
      cardBlock.includes('chatAssistCustomPrompt.length') &&
      cardBlock.includes('CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH'),
    'Custom prompt editor must display live character count against 2000-char limit',
  );
  assert.ok(
    cardBlock.includes('data-testid="chat-assist-reset-default-preset"') &&
      cardBlock.includes('恢复默认预设'),
    'Custom prompt editor must provide a reset-to-default-preset button',
  );
  assert.ok(
    cardBlock.includes('focus-visible:outline-2'),
    'Interactive controls in chat_assist card must have explicit visible focus rings',
  );

  // 5) Unified save & independent dirty tracking + hydration
  assert.match(
    settingsSrc,
    /const routesDirty\s*=\s*dirtyRoutePurposes\.length\s*>\s*0\s*\|\|\s*chatAssistPromptDirty;/,
    'routesDirty must incorporate chatAssistPromptDirty',
  );

  const saveRoutesBlock = extractBlockBetween(
    settingsSrc,
    'const handleSaveRoutes = async () => {',
    'const handleApplyUtilityDefault = async () => {',
  );
  assert.ok(
    saveRoutesBlock.includes('api.updateModelRoutes(') &&
      saveRoutesBlock.includes('api.updateSystemConfig({') &&
      saveRoutesBlock.includes('chat_assist_prompt_preset:') &&
      saveRoutesBlock.includes('chat_assist_custom_prompt:') &&
      saveRoutesBlock.includes('selfPatchedSystemConfigRef.current = nextCfg') &&
      saveRoutesBlock.includes('useAppStore.setState({ systemConfig: nextCfg })'),
    'handleSaveRoutes must unify saving dirty model routes and chat assist prompt config with selfPatchedSystemConfigRef sync',
  );

  const applyUtilityBlock = extractBlockBetween(
    settingsSrc,
    'const handleApplyUtilityDefault = async () => {',
    '// --- TAB 2: PROFILE & SCENES ---',
  );
  assert.equal(
    applyUtilityBlock.includes('updateSystemConfig'),
    false,
    'handleApplyUtilityDefault must NEVER touch systemConfig / chat assist prompts',
  );

  const hydrationBlock = extractBlockBetween(
    settingsSrc,
    'if (systemConfig === selfPatchedSystemConfigRef.current)',
    'hydratedSystemConfigOnceRef.current = true;',
  );
  assert.ok(
    hydrationBlock.includes('reconcileChatAssistPromptHydration('),
    'systemConfig hydration useEffect must reconcile chatAssist prompt state independently',
  );
  assert.equal(
    hydrationBlock.includes('curDraft.chatAssist'),
    false,
    'chatAssist prompt state must NOT be coupled to Tab 2 isProfileDirty',
  );
});

test('route-card-chat-assist uses only dark-mode-mapped Tailwind tokens from world-themes.css', () => {
  const settingsSrc = fs.readFileSync(SETTINGS_PAGE_PATH, 'utf8');
  const worldThemesCss = fs.readFileSync(WORLD_THEMES_CSS_PATH, 'utf8');

  const cardBlock = extractBlockBetween(
    settingsSrc,
    'data-testid="route-card-chat-assist"',
    'data-testid="route-section-subtasks"',
  );

  assert.doesNotMatch(
    cardBlock,
    /style\s*=\s*\{\{[\s\S]{0,200}background/i,
    'route-card-chat-assist must not hardcode inline background styles',
  );

  const tokenRe =
    /(?:[a-z0-9-]+:)*(?:(?:bg|text|border|ring|outline|divide|from|via|to)-\[#[0-9A-Fa-f]{3,8}\](?:\/\d+)?|(?:bg|ring)-white(?:\/\d+)?)/g;
  const usedTokens = new Set(Array.from(cardBlock.matchAll(tokenRe), (m) => m[0]));
  assert.ok(usedTokens.size > 0, 'Expected to scan Tailwind color/surface tokens in route-card-chat-assist');

  const unmapped = Array.from(usedTokens).filter(
    (token) => !worldThemesCss.includes(`[class~="${token}"]`),
  );
  assert.deepEqual(
    unmapped,
    [],
    `route-card-chat-assist uses tokens missing from world-themes.css dark mapping: ${unmapped.join(', ')}`,
  );
});

test('ChatAssistPromptFieldState helpers handle dirty tracking, template seeding, independent hydration, and post-save races', async () => {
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
    type FieldState = {
      chatAssistPreset: ChatAssistPromptPreset;
      chatAssistCustomPrompt: string;
      savedChatAssistPreset: ChatAssistPromptPreset;
      savedChatAssistCustomPrompt: string;
      chatAssistPromptDirty: boolean;
    };

    const pageMod = (await server.ssrLoadModule('/src/pages/ProvidersSettingsPage.tsx')) as {
      createChatAssistPromptFieldState: (
        cfg?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
      ) => FieldState;
      updateChatAssistPresetField: (
        current: FieldState,
        nextPresetRaw: unknown,
        serverBaseline?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
      ) => FieldState;
      updateChatAssistCustomPromptField: (
        current: FieldState,
        nextCustomPrompt: string,
        serverBaseline?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
      ) => FieldState;
      applyChatAssistPresetAsCustomTemplate: (
        current: FieldState,
        templatePrompt: string,
        serverBaseline?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
      ) => FieldState;
      reconcileChatAssistPromptHydration: (
        current: FieldState,
        incoming: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'>,
        isFirstHydration: boolean,
      ) => FieldState;
      reconcileChatAssistPromptAfterSave: (
        current: FieldState,
        persisted: {
          chat_assist_prompt_preset: ChatAssistPromptPreset;
          chat_assist_custom_prompt: string;
        },
        opts: { unchangedDuringSave: boolean },
      ) => FieldState;
    };

    // 1) Default state from empty/null config
    let state = pageMod.createChatAssistPromptFieldState(null);
    assert.equal(state.chatAssistPreset, DEFAULT_CHAT_ASSIST_PRESET);
    assert.equal(state.chatAssistCustomPrompt, '');
    assert.equal(state.chatAssistPromptDirty, false);

    // 2) Initial hydration preserves raw indentation/newlines in custom prompt
    const serverCustom = '  第一行缩进\n第二行保留换行  ';
    state = pageMod.reconcileChatAssistPromptHydration(
      state,
      {
        chat_assist_prompt_preset: 'custom',
        chat_assist_custom_prompt: serverCustom,
      },
      true,
    );
    assert.equal(state.chatAssistPreset, 'custom');
    assert.equal(state.chatAssistCustomPrompt, serverCustom);
    assert.equal(state.savedChatAssistPreset, 'custom');
    assert.equal(state.savedChatAssistCustomPrompt, serverCustom);
    assert.equal(state.chatAssistPromptDirty, false);

    // 3) Switching preset marks dirty; reverting back clears dirty
    state = pageMod.updateChatAssistPresetField(state, 'immersive_rp');
    assert.equal(state.chatAssistPreset, 'immersive_rp');
    assert.equal(state.chatAssistPromptDirty, true);

    state = pageMod.updateChatAssistPresetField(state, 'custom');
    assert.equal(state.chatAssistPromptDirty, false);

    // 4) Using a built-in preset as template switches to custom and seeds templatePrompt
    const rpMeta = getChatAssistPresetMeta('immersive_rp');
    assert.ok(rpMeta.templatePrompt.length > 0);
    assert.equal(CHAT_ASSIST_PROMPT_PRESETS.length, 5);
    state = pageMod.applyChatAssistPresetAsCustomTemplate(state, rpMeta.templatePrompt);
    assert.equal(state.chatAssistPreset, 'custom');
    assert.equal(state.chatAssistCustomPrompt, rpMeta.templatePrompt);
    assert.equal(state.chatAssistPromptDirty, true);

    // 5) Remote hydration while dirty preserves local draft, updates baseline
    state = pageMod.reconcileChatAssistPromptHydration(
      state,
      {
        chat_assist_prompt_preset: 'casual_daily',
        chat_assist_custom_prompt: '',
      },
      false,
    );
    assert.equal(state.chatAssistPreset, 'custom');
    assert.equal(state.chatAssistCustomPrompt, rpMeta.templatePrompt);
    assert.equal(state.savedChatAssistPreset, 'casual_daily');
    assert.equal(state.savedChatAssistCustomPrompt, '');
    assert.equal(state.chatAssistPromptDirty, true);

    // 6) Post-save when unchanged during save commits baseline and clears dirty
    state = pageMod.reconcileChatAssistPromptAfterSave(
      state,
      {
        chat_assist_prompt_preset: 'custom',
        chat_assist_custom_prompt: rpMeta.templatePrompt,
      },
      { unchangedDuringSave: true },
    );
    assert.equal(state.chatAssistPromptDirty, false);
    assert.equal(state.savedChatAssistPreset, 'custom');
    assert.equal(state.savedChatAssistCustomPrompt, rpMeta.templatePrompt);

    // 7) Remote hydration while clean immediately adopts remote values
    state = pageMod.reconcileChatAssistPromptHydration(
      state,
      {
        chat_assist_prompt_preset: 'concise_short',
        chat_assist_custom_prompt: '远端自定义',
      },
      false,
    );
    assert.equal(state.chatAssistPreset, 'concise_short');
    assert.equal(state.chatAssistCustomPrompt, '远端自定义');
    assert.equal(state.chatAssistPromptDirty, false);

    // 8) Mid-flight edit during save is preserved and stays dirty against persisted result
    state = pageMod.updateChatAssistCustomPromptField(state, '  新草稿\n未保存  ');
    assert.equal(state.chatAssistPromptDirty, true);
    state = pageMod.reconcileChatAssistPromptAfterSave(
      state,
      {
        chat_assist_prompt_preset: 'concise_short',
        chat_assist_custom_prompt: '旧提交',
      },
      { unchangedDuringSave: false },
    );
    assert.equal(state.chatAssistCustomPrompt, '  新草稿\n未保存  ');
    assert.equal(state.savedChatAssistCustomPrompt, '旧提交');
    assert.equal(state.chatAssistPromptDirty, true);

    // 9) Template seeding clamps defensively to CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH
    const oversized = 'x'.repeat(CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH + 50);
    state = pageMod.applyChatAssistPresetAsCustomTemplate(state, oversized);
    assert.equal(state.chatAssistCustomPrompt.length, CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH);

    // 10) Even on first hydration, an already-dirty local draft is never clobbered
    const preBootstrapDirty = pageMod.updateChatAssistPresetField(
      pageMod.createChatAssistPromptFieldState(null),
      'immersive_rp',
    );
    assert.equal(preBootstrapDirty.chatAssistPromptDirty, true);
    const afterLateBootstrap = pageMod.reconcileChatAssistPromptHydration(
      preBootstrapDirty,
      { chat_assist_prompt_preset: 'casual_daily', chat_assist_custom_prompt: '' },
      true,
    );
    assert.equal(afterLateBootstrap.chatAssistPreset, 'immersive_rp');
    assert.equal(afterLateBootstrap.savedChatAssistPreset, 'casual_daily');
    assert.equal(afterLateBootstrap.chatAssistPromptDirty, true);
  } finally {
    await server.close();
  }
});
