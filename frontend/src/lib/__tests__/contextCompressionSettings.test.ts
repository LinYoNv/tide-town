import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import type { ContextMaxInputTokensValidationResult } from '../api.ts';
import type { SystemConfig } from '../types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

const SETTINGS_PAGE_PATH = path.join(FRONTEND_ROOT, 'src', 'pages', 'ProvidersSettingsPage.tsx');
const WORLD_THEMES_CSS_PATH = path.join(FRONTEND_ROOT, 'src', 'styles', 'world-themes.css');

test('normalizeSystemConfig parses context_bridge_summary_enabled and context_max_input_tokens safely', async () => {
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
    const apiMod = (await server.ssrLoadModule('/src/lib/api.ts')) as {
      DEFAULT_CONTEXT_MAX_INPUT_TOKENS: number;
      MIN_CONTEXT_MAX_INPUT_TOKENS: number;
      MAX_CONTEXT_MAX_INPUT_TOKENS: number;
      normalizeSystemConfig: (raw: Record<string, unknown>) => SystemConfig;
      validateContextMaxInputTokensInput: (
        raw: string,
        badInput?: boolean,
      ) => ContextMaxInputTokensValidationResult;
    };

    assert.equal(apiMod.DEFAULT_CONTEXT_MAX_INPUT_TOKENS, 32000);
    assert.equal(apiMod.MIN_CONTEXT_MAX_INPUT_TOKENS, 4000);
    assert.equal(apiMod.MAX_CONTEXT_MAX_INPUT_TOKENS, 1_000_000);

    // 1) Missing fields fall back to defaults: bridge summary enabled = true, max tokens = 32000
    const defaultsCfg = apiMod.normalizeSystemConfig({});
    assert.equal(defaultsCfg.context_bridge_summary_enabled, true);
    assert.equal(defaultsCfg.context_max_input_tokens, 32000);

    // 2) context_bridge_summary_enabled: explicit false / 'false' / 0 / '0' respected; null/undefined/true -> true
    assert.equal(
      apiMod.normalizeSystemConfig({ context_bridge_summary_enabled: false })
        .context_bridge_summary_enabled,
      false,
    );
    assert.equal(
      apiMod.normalizeSystemConfig({ context_bridge_summary_enabled: 'false' })
        .context_bridge_summary_enabled,
      false,
    );
    assert.equal(
      apiMod.normalizeSystemConfig({ context_bridge_summary_enabled: 0 })
        .context_bridge_summary_enabled,
      false,
    );
    assert.equal(
      apiMod.normalizeSystemConfig({ context_bridge_summary_enabled: '0' })
        .context_bridge_summary_enabled,
      false,
    );
    assert.equal(
      apiMod.normalizeSystemConfig({ context_bridge_summary_enabled: true })
        .context_bridge_summary_enabled,
      true,
    );
    assert.equal(
      apiMod.normalizeSystemConfig({ context_bridge_summary_enabled: null })
        .context_bridge_summary_enabled,
      true,
    );

    // 3) context_max_input_tokens: valid 0 and 4000..1_000_000 integers preserved
    for (const [rawVal, expected] of [
      [0, 0],
      ['0', 0],
      [-0, 0],
      [4000, 4000],
      ['4000', 4000],
      [32000, 32000],
      [64000, 64000],
      ['64000', 64000],
      [1_000_000, 1_000_000],
      ['1000000', 1_000_000],
    ] as const) {
      const normalized = apiMod.normalizeSystemConfig({ context_max_input_tokens: rawVal });
      assert.equal(
        normalized.context_max_input_tokens,
        expected,
        `Expected ${String(rawVal)} to normalize to ${expected}`,
      );
      if (expected === 0) {
        assert.equal(Object.is(normalized.context_max_input_tokens, 0), true);
      }
    }

    // 4) Out-of-range, non-integer, boolean, and malformed inputs fall back to 32000
    for (const badVal of [
      -1,
      -4000,
      1,
      3999,
      1_000_001,
      32000.5,
      '32000.5',
      'bad',
      '',
      '   ',
      null,
      undefined,
      Number.NaN,
      Number.POSITIVE_INFINITY,
      true,
      false,
      {},
      [],
    ]) {
      const normalized = apiMod.normalizeSystemConfig({ context_max_input_tokens: badVal });
      assert.equal(
        normalized.context_max_input_tokens,
        32000,
        `Expected invalid input ${String(badVal)} to fall back to 32000`,
      );
    }

    // 5) Wrapped `{ config: ... }` payload preserves custom backend values
    const wrappedCfg = apiMod.normalizeSystemConfig({
      config: {
        context_bridge_summary_enabled: false,
        context_max_input_tokens: 64000,
      },
    });
    assert.equal(wrappedCfg.context_bridge_summary_enabled, false);
    assert.equal(wrappedCfg.context_max_input_tokens, 64000);

    // 6) Frontend input validator matches backend system.py rules verbatim
    assert.deepEqual(apiMod.validateContextMaxInputTokensInput('0'), { ok: true, value: 0 });
    assert.deepEqual(apiMod.validateContextMaxInputTokensInput('-0'), { ok: true, value: 0 });
    assert.deepEqual(apiMod.validateContextMaxInputTokensInput('4000'), { ok: true, value: 4000 });
    assert.deepEqual(apiMod.validateContextMaxInputTokensInput(' 64000 '), {
      ok: true,
      value: 64000,
    });
    assert.deepEqual(apiMod.validateContextMaxInputTokensInput('1000000'), {
      ok: true,
      value: 1_000_000,
    });

    for (const badRange of ['-1', '1', '3999', '1000001']) {
      const res = apiMod.validateContextMaxInputTokensInput(badRange);
      assert.equal(res.ok, false, `Expected ${badRange} to fail range validation`);
      if (!res.ok) {
        assert.ok(res.error.includes('4000') && res.error.includes('1,000,000'));
      }
    }

    for (const badFormat of ['', '   ', '32000.5', 'abc', '1e5']) {
      const res = apiMod.validateContextMaxInputTokensInput(badFormat);
      assert.equal(res.ok, false, `Expected "${badFormat}" to fail integer validation`);
      if (!res.ok) {
        assert.ok(res.error.includes('整数'));
      }
    }

    const badInputRes = apiMod.validateContextMaxInputTokensInput('', true);
    assert.equal(badInputRes.ok, false);
  } finally {
    await server.close();
  }
});

test('ProvidersSettingsPage removes top AppUpdateCard, adds bottom version footer, night-follow switch, and context compression controls', () => {
  const settingsSrc = fs.readFileSync(SETTINGS_PAGE_PATH, 'utf8');
  const worldThemesCss = fs.readFileSync(WORLD_THEMES_CSS_PATH, 'utf8');

  // 1) Top <AppUpdateCard /> and its import are completely removed
  assert.doesNotMatch(
    settingsSrc,
    /<AppUpdateCard\b/,
    'ProvidersSettingsPage.tsx must no longer mount <AppUpdateCard />',
  );
  assert.doesNotMatch(
    settingsSrc,
    /from\s+['"]\.\.\/components\/AppUpdateCard['"]/,
    'ProvidersSettingsPage.tsx must remove unused AppUpdateCard import',
  );

  // 2) Lightweight version & update jump footer placed below all TabPanels
  const footerIdx = settingsSrc.indexOf('data-testid="settings-version-footer"');
  const footerEndIdx = settingsSrc.indexOf('</footer>', footerIdx);
  const lastTabPanelIdx = settingsSrc.lastIndexOf('role="tabpanel"');
  assert.ok(footerIdx > 0 && footerEndIdx > footerIdx, 'ProvidersSettingsPage.tsx must render settings-version-footer');
  assert.ok(
    footerIdx > lastTabPanelIdx,
    'settings-version-footer must appear below all TabPanels at the bottom of the page',
  );
  const footerBlock = settingsSrc.slice(footerIdx, footerEndIdx);
  assert.match(
    footerBlock,
    /当前界面\s*\{formatAppVersion\(APP_WEB_VERSION\)\}[\s\S]*?<Link[\s\S]*?to="\/keepalive#app-update"[\s\S]*?前往「保活与更新」检查更新/,
    'settings-version-footer must display formatted APP_WEB_VERSION and link to /keepalive#app-update',
  );

  // 3) Local instant night-UI auto-follow switch bound to appStore + getWorldThemeMeta
  assert.ok(
    settingsSrc.includes("import { getWorldThemeMeta } from '../lib/worldThemes';"),
    'ProvidersSettingsPage.tsx must import getWorldThemeMeta from worldThemes',
  );
  for (const storeSelector of [
    'useAppStore((s) => s.activeWorld)',
    'useAppStore((s) => s.nightUiFollowEnabled)',
    'useAppStore((s) => s.setNightUiFollowEnabled)',
    'useAppStore((s) => s.effectiveTod)',
    'useAppStore((s) => s.todChoice)',
  ]) {
    assert.ok(
      settingsSrc.includes(storeSelector),
      `ProvidersSettingsPage.tsx must read ${storeSelector}`,
    );
  }
  assert.match(
    settingsSrc,
    /id=\{nightUiFollowToggleId\}[\s\S]{0,260}role="switch"[\s\S]{0,120}aria-checked=\{nightUiFollowEnabled\}[\s\S]{0,160}data-testid="pref-night-ui-follow"[\s\S]{0,220}setNightUiFollowEnabled\(!nightUiFollowEnabled\)/,
    'pref-night-ui-follow must use role="switch", aria-checked, and immediately call setNightUiFollowEnabled(!nightUiFollowEnabled)',
  );
  assert.ok(
    settingsSrc.includes('使用专属深色皮肤，全天保持深色') &&
      settingsSrc.includes('护眼暖夜色'),
    'Night-UI follow switch must show live status hints for both dark-skin worlds and light-skin night mode',
  );

  // 4) Context compression & token budget controls
  assert.match(
    settingsSrc,
    /id=\{contextBridgeSummaryToggleId\}[\s\S]{0,260}role="switch"[\s\S]{0,120}aria-checked=\{contextBridgeSummaryEnabled\}[\s\S]{0,160}data-testid="pref-context-bridge-summary"[\s\S]{0,180}checked=\{contextBridgeSummaryEnabled\}/,
    'pref-context-bridge-summary must expose an accessible switch bound to contextBridgeSummaryEnabled',
  );
  assert.match(
    settingsSrc,
    /id=\{contextMaxInputTokensId\}[\s\S]{0,260}type="number"[\s\S]{0,260}data-testid="pref-context-max-input-tokens"[\s\S]{0,160}value=\{contextMaxInputTokensInput\}/,
    'pref-context-max-input-tokens must expose a controlled numeric input bound to contextMaxInputTokensInput',
  );
  assert.ok(
    settingsSrc.includes('data-testid="pref-context-max-input-tokens-error"') &&
      settingsSrc.includes('data-testid="pref-context-max-input-tokens-reset"') &&
      settingsSrc.includes('data-testid="reset-profile-prefs"'),
    'Context token input must render validation alert, default reset, and profile prefs reset buttons',
  );

  // 5) State defaults, field-level dirty tracking, reset baseline sync, validation gate, and conditional PATCH payload
  assert.ok(
    settingsSrc.includes('const [contextBridgeSummaryEnabled, setContextBridgeSummaryEnabled] = useState(true);'),
    'contextBridgeSummaryEnabled must default to true',
  );
  assert.ok(
    settingsSrc.includes('String(DEFAULT_CONTEXT_MAX_INPUT_TOKENS)'),
    'contextMaxInputTokensInput must default to DEFAULT_CONTEXT_MAX_INPUT_TOKENS (32000)',
  );
  assert.ok(
    settingsSrc.includes('reconcileContextCompressionHydration(') &&
      !settingsSrc.includes('curDraft.contextBridgeSummaryEnabled !=='),
    'Context compression hydration must be independent of monolithic isProfileDirty so editing user bio never blocks remote context updates',
  );
  assert.ok(
    settingsSrc.includes('contextBridgeSummaryDirty') &&
      settingsSrc.includes('contextMaxInputTokensDirty') &&
      settingsSrc.includes('savedContextBridgeSummary') &&
      settingsSrc.includes('savedContextMaxInputTokens'),
    'ProvidersSettingsPage must maintain independent field-level dirty flags and server baselines for both context compression fields',
  );
  assert.match(
    settingsSrc,
    /const handleResetProfilePrefs = useCallback\([\s\S]{0,1600}resetContextCompressionToBaseline\(systemConfig\)[\s\S]{0,900}lastHydratedProfileCfgRef\.current\s*=/,
    'handleResetProfilePrefs must reset context compression baselines/dirty flags and sync lastHydratedProfileCfgRef',
  );
  assert.match(
    settingsSrc,
    /const handleSaveProfileAndPrefs[\s\S]{0,600}buildContextCompressionPatch\([\s\S]{0,300}if \(!contextCompressionPatchResult\.ok\)[\s\S]{0,260}return;/,
    'handleSaveProfileAndPrefs must validate via buildContextCompressionPatch and block submission when context_max_input_tokens is invalid',
  );
  assert.match(
    settingsSrc,
    /api\.updateSystemConfig\(\{[\s\S]{0,900}\.\.\.contextCompressionPatchResult\.patch,/,
    'handleSaveProfileAndPrefs must conditionally spread contextCompressionPatchResult.patch so untouched context fields are never sent back to overwrite remote edits',
  );
  assert.doesNotMatch(
    settingsSrc,
    /api\.updateSystemConfig\(\{[\s\S]{0,900}context_bridge_summary_enabled:\s*contextBridgeSummaryEnabled,/,
    'handleSaveProfileAndPrefs must NOT unconditionally send context_bridge_summary_enabled when unmodified',
  );

  // 6) Dark-mode safety: verify every arbitrary color / white surface utility in our newly added JSX blocks is mapped in world-themes.css
  const newBlockMarkers = [
    ['settings-appearance-card', '</section>'],
    ['settings-context-compression-group', '</div>\n\n                <label className="flex items-start gap-3 p-3.5'],
    ['settings-version-footer', '</footer>'],
  ] as const;

  const tokenRe =
    /(?:[a-z0-9-]+:)*(?:(?:bg|text|border|ring|outline|divide|from|via|to)-\[#[0-9A-Fa-f]{3,8}\](?:\/\d+)?|(?:bg|ring)-white(?:\/\d+)?)/g;

  for (const [startMarker, endMarker] of newBlockMarkers) {
    const start = settingsSrc.indexOf(startMarker);
    assert.ok(start > 0, `Could not find ${startMarker}`);
    const end = settingsSrc.indexOf(endMarker, start);
    assert.ok(end > start, `Could not find end of ${startMarker}`);
    const block = settingsSrc.slice(start, end + endMarker.length);
    assert.doesNotMatch(
      block,
      /style\s*=\s*\{\{[\s\S]{0,200}background/i,
      `${startMarker} must not hardcode inline background styles`,
    );
    const usedTokens = new Set(Array.from(block.matchAll(tokenRe), (m) => m[0]));
    const unmapped = Array.from(usedTokens).filter(
      (token) => !worldThemesCss.includes(`[class~="${token}"]`),
    );
    assert.deepEqual(
      unmapped,
      [],
      `${startMarker} uses color/white-surface tokens missing from world-themes.css dark mapping: ${unmapped.join(', ')}`,
    );
  }
});

test('P2-10: field-level context compression dirty tracking hydrates remote updates while editing bio, omits untouched keys on save, and resets baselines cleanly', async () => {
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
    const pageMod = (await server.ssrLoadModule('/src/pages/ProvidersSettingsPage.tsx')) as {
      createContextCompressionFieldState: (
        cfg?: Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'> | null,
      ) => {
        contextBridgeSummaryEnabled: boolean;
        savedContextBridgeSummary: boolean;
        contextBridgeSummaryDirty: boolean;
        contextMaxInputTokensInput: string;
        contextMaxInputTokensBadInput: boolean;
        contextMaxInputTokensTouched: boolean;
        savedContextMaxInputTokens: number;
        contextMaxInputTokensDirty: boolean;
      };
      updateContextBridgeSummaryField: (
        current: ReturnType<typeof pageMod.createContextCompressionFieldState>,
        nextValue: boolean,
        serverBaseline?: boolean,
      ) => ReturnType<typeof pageMod.createContextCompressionFieldState>;
      updateContextMaxInputTokensField: (
        current: ReturnType<typeof pageMod.createContextCompressionFieldState>,
        nextRaw: string,
        badInput: boolean,
        serverBaseline?: number,
      ) => ReturnType<typeof pageMod.createContextCompressionFieldState>;
      reconcileContextCompressionHydration: (
        current: ReturnType<typeof pageMod.createContextCompressionFieldState>,
        incoming: Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'>,
        isFirstHydration: boolean,
      ) => ReturnType<typeof pageMod.createContextCompressionFieldState>;
      resetContextCompressionToBaseline: (
        cfg: Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'>,
      ) => ReturnType<typeof pageMod.createContextCompressionFieldState>;
      reconcileContextCompressionAfterSave: (
        current: ReturnType<typeof pageMod.createContextCompressionFieldState>,
        persisted: {
          context_bridge_summary_enabled: boolean;
          context_max_input_tokens: number;
        },
        opts: {
          bridgeSummaryUnchangedDuringSave: boolean;
          maxInputTokensUnchangedDuringSave: boolean;
        },
      ) => ReturnType<typeof pageMod.createContextCompressionFieldState>;
      buildContextCompressionPatch: (
        state: ReturnType<typeof pageMod.createContextCompressionFieldState>,
      ) =>
        | {
            ok: true;
            patch: Partial<
              Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'>
            >;
            includeBridgeSummary: boolean;
            includeMaxInputTokens: boolean;
            validatedMaxInputTokens: number;
          }
        | {
            ok: false;
            error: string;
          };
    };

    // 1) Initial hydration from server config v1
    let state = pageMod.createContextCompressionFieldState({
      context_bridge_summary_enabled: true,
      context_max_input_tokens: 32000,
    });
    assert.equal(state.contextBridgeSummaryDirty, false);
    assert.equal(state.contextMaxInputTokensDirty, false);

    // 2) User edits ONLY bio (not context fields) -> saving bio MUST NOT emit context keys in PATCH
    const bioOnlyPatch = pageMod.buildContextCompressionPatch(state);
    assert.equal(bioOnlyPatch.ok, true);
    if (bioOnlyPatch.ok) {
      assert.deepEqual(bioOnlyPatch.patch, {});
      assert.equal('context_bridge_summary_enabled' in bioOnlyPatch.patch, false);
      assert.equal('context_max_input_tokens' in bioOnlyPatch.patch, false);
    }

    // 3) While user is editing bio, another device updates BOTH context settings on the server.
    // Independent field-level hydration MUST hydrate both clean fields immediately!
    state = pageMod.reconcileContextCompressionHydration(
      state,
      { context_bridge_summary_enabled: false, context_max_input_tokens: 64000 },
      false,
    );
    assert.equal(state.contextBridgeSummaryEnabled, false);
    assert.equal(state.savedContextBridgeSummary, false);
    assert.equal(state.contextBridgeSummaryDirty, false);
    assert.equal(state.contextMaxInputTokensInput, '64000');
    assert.equal(state.savedContextMaxInputTokens, 64000);
    assert.equal(state.contextMaxInputTokensDirty, false);

    // 4) User edits ONLY context_bridge_summary_enabled (false -> true), leaving max_input_tokens clean.
    state = pageMod.updateContextBridgeSummaryField(state, true, false);
    assert.equal(state.contextBridgeSummaryDirty, true);
    assert.equal(state.contextMaxInputTokensDirty, false);

    // Remote updates max_input_tokens to 96000: clean max_input_tokens hydrates, dirty bridge summary stays true!
    state = pageMod.reconcileContextCompressionHydration(
      state,
      { context_bridge_summary_enabled: false, context_max_input_tokens: 96000 },
      false,
    );
    assert.equal(state.contextBridgeSummaryEnabled, true);
    assert.equal(state.contextBridgeSummaryDirty, true);
    assert.equal(state.contextMaxInputTokensInput, '96000');
    assert.equal(state.savedContextMaxInputTokens, 96000);
    assert.equal(state.contextMaxInputTokensDirty, false);

    // Saving now emits ONLY context_bridge_summary_enabled (never stale context_max_input_tokens)
    const bridgeOnlyPatch = pageMod.buildContextCompressionPatch(state);
    assert.equal(bridgeOnlyPatch.ok, true);
    if (bridgeOnlyPatch.ok) {
      assert.deepEqual(bridgeOnlyPatch.patch, { context_bridge_summary_enabled: true });
      assert.equal('context_max_input_tokens' in bridgeOnlyPatch.patch, false);
    }

    // Post-save updates baselines and clears dirty flags
    state = pageMod.reconcileContextCompressionAfterSave(
      state,
      { context_bridge_summary_enabled: true, context_max_input_tokens: 96000 },
      { bridgeSummaryUnchangedDuringSave: true, maxInputTokensUnchangedDuringSave: true },
    );
    assert.equal(state.contextBridgeSummaryDirty, false);
    assert.equal(state.savedContextBridgeSummary, true);
    assert.equal(state.contextMaxInputTokensDirty, false);
    assert.equal(state.savedContextMaxInputTokens, 96000);

    // 5) User edits context_max_input_tokens to an invalid value -> buildContextCompressionPatch rejects
    state = pageMod.updateContextMaxInputTokensField(state, '1234', false, 96000);
    assert.equal(state.contextMaxInputTokensDirty, true);
    const invalidPatch = pageMod.buildContextCompressionPatch(state);
    assert.equal(invalidPatch.ok, false);

    // Clicking inline default reset sets 32000; since server baseline is 96000 it stays dirty and emits 32000
    state = pageMod.updateContextMaxInputTokensField(state, '32000', false, 96000);
    assert.equal(state.contextMaxInputTokensDirty, true);
    const tokensOnlyPatch = pageMod.buildContextCompressionPatch(state);
    assert.equal(tokensOnlyPatch.ok, true);
    if (tokensOnlyPatch.ok) {
      assert.deepEqual(tokensOnlyPatch.patch, { context_max_input_tokens: 32000 });
      assert.equal('context_bridge_summary_enabled' in tokensOnlyPatch.patch, false);
    }

    // 6) Clicking "还原偏好修改" resets to latest server baseline (e.g. remote moved to 128000) and clears dirty flags
    state = pageMod.resetContextCompressionToBaseline({
      context_bridge_summary_enabled: false,
      context_max_input_tokens: 128000,
    });
    assert.equal(state.contextBridgeSummaryEnabled, false);
    assert.equal(state.savedContextBridgeSummary, false);
    assert.equal(state.contextBridgeSummaryDirty, false);
    assert.equal(state.contextMaxInputTokensInput, '128000');
    assert.equal(state.savedContextMaxInputTokens, 128000);
    assert.equal(state.contextMaxInputTokensDirty, false);

    // Subsequent remote update after reset hydrates cleanly because baseline was synced
    state = pageMod.reconcileContextCompressionHydration(
      state,
      { context_bridge_summary_enabled: true, context_max_input_tokens: 48000 },
      false,
    );
    assert.equal(state.contextBridgeSummaryEnabled, true);
    assert.equal(state.contextMaxInputTokensInput, '48000');
    assert.equal(state.contextBridgeSummaryDirty, false);
    assert.equal(state.contextMaxInputTokensDirty, false);
  } finally {
    await server.close();
  }
});
