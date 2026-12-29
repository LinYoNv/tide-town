import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';
import {
  DEFAULT_MOSS_BASE_URL,
  DEFAULT_MOSS_IMAGE_CONFIG,
  MOSS_CUSTOM_SIZE_OPTION_VALUE,
  MOSS_FAVORITE_LORAS_STORAGE_KEY,
  MOSS_GROUP_PRESETS,
  MOSS_NEGATIVE_PRESET_TEXTS,
  MOSS_POST_FIELDS,
  MOSS_QUALITY_PRESET_TEXTS,
  MOSS_QUICK_BASE_URLS,
  MOSS_SAMPLERS,
  MOSS_SCHEDULERS,
  MOSS_SIZE_PRESETS,
  MOSS_TIER_DEFAULTS,
  applyMossQualityChange,
  classifyMossLoraCategory,
  computeMossWork,
  evaluateMossSamplingState,
  formatMossCatalogVersionShort,
  formatMossSizeOptionLabel,
  getMossDetailLevel,
  getMossLoraDefaultStrength,
  isAnimeEditLora,
  isMoss4kSize,
  isSdeAncestralMossSampler,
  isSecondOrderMossSampler,
  isValidMossLoraStrength,
  loadMossFavoriteLoraNames,
  parseMossSize,
  toggleMossFavoriteLoraName,
  validateMossCustomSize,
  type MossImageBackendConfig,
  type MossLoraCatalogItem,
  type MossLoraCatalogResponse,
} from '../mossImageHelpers.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

function makeConfig(overrides: Partial<MossImageBackendConfig> = {}): MossImageBackendConfig {
  return {
    ...DEFAULT_MOSS_IMAGE_CONFIG,
    post: { ...(overrides.post ?? {}) },
    loras: overrides.loras ? [...overrides.loras] : [],
    ...overrides,
  };
}

function createFakeStorage(initial: Record<string, string> = {}) {
  const map = new Map<string, string>(Object.entries(initial));
  const storage: Storage = {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.get(key) ?? null;
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, String(value));
    },
  };
  return { map, storage };
}

test('MOSS constants strictly match Starbridge workbench specification', () => {
  assert.equal(DEFAULT_MOSS_BASE_URL, 'https://api.starbridge.zone');

  assert.deepEqual(
    MOSS_QUICK_BASE_URLS.map((r) => r.url),
    [
      'https://aiapi.starbridge.zone',
      'https://ai-api.starbridge.zone',
      'https://api.starbridge.zone',
    ],
  );

  assert.deepEqual(
    MOSS_GROUP_PRESETS.map((g) => g.value),
    ['', '自部署', 'MOSS'],
  );

  assert.equal(MOSS_SIZE_PRESETS.length, 11);
  for (const size of MOSS_SIZE_PRESETS) {
    const parsed = parseMossSize(size);
    assert.ok(parsed, `Preset size ${size} must parse`);
    const validation = validateMossCustomSize(parsed.width, parsed.height);
    assert.equal(validation.valid, true, `Preset size ${size} must be valid: ${validation.error}`);
  }

  assert.equal(MOSS_TIER_DEFAULTS.medium.steps, 8);
  assert.equal(MOSS_TIER_DEFAULTS.medium.cfg, 1);
  assert.equal(MOSS_TIER_DEFAULTS.medium.sampler, 'euler');
  assert.equal(MOSS_TIER_DEFAULTS.medium.budget, 12);

  assert.equal(MOSS_TIER_DEFAULTS.high.steps, 25);
  assert.equal(MOSS_TIER_DEFAULTS.high.cfg, 2.5);
  assert.equal(MOSS_TIER_DEFAULTS.high.editCfg, 3.5);
  assert.equal(MOSS_TIER_DEFAULTS.high.sampler, 'res_multistep');
  assert.equal(MOSS_TIER_DEFAULTS.high.budget, 50);

  assert.equal(MOSS_TIER_DEFAULTS.max.steps, 50);
  assert.equal(MOSS_TIER_DEFAULTS.max.cfg, 3);
  assert.equal(MOSS_TIER_DEFAULTS.max.editCfg, 4);
  assert.equal(MOSS_TIER_DEFAULTS.max.sampler, 'euler');
  assert.equal(MOSS_TIER_DEFAULTS.max.budget, 477);

  assert.equal(MOSS_SAMPLERS.length, 29);
  assert.equal(new Set(MOSS_SAMPLERS.map((s) => s.value)).size, 29);
  assert.equal(MOSS_SAMPLERS.filter((s) => s.secondOrder).length, 8);
  assert.equal(MOSS_SAMPLERS.filter((s) => s.sdeOrAncestral).length, 14);
  assert.equal(MOSS_SAMPLERS.filter((s) => s.recommended).length, 4);

  assert.equal(MOSS_SCHEDULERS.length, 11);
  assert.equal(new Set(MOSS_SCHEDULERS.map((s) => s.value)).size, 11);
  assert.equal(MOSS_SCHEDULERS.filter((s) => s.recommended).length, 3);

  assert.equal(MOSS_QUALITY_PRESET_TEXTS.none, '');
  assert.ok(MOSS_QUALITY_PRESET_TEXTS.default.includes('大师级杰作'));
  assert.equal(MOSS_NEGATIVE_PRESET_TEXTS.none, '');
  assert.ok(MOSS_NEGATIVE_PRESET_TEXTS.default.includes('worst quality'));
  assert.ok(MOSS_NEGATIVE_PRESET_TEXTS.clean.includes('watermark'));

  assert.deepEqual(
    MOSS_POST_FIELDS.map((f) => f.key),
    ['bloom', 'lut', 'natural_look', 'grain', 'lens'],
  );
});

test('parseMossSize, validateMossCustomSize, and isMoss4kSize enforce 16-alignment and 512²..4K pixel bounds', () => {
  assert.deepEqual(parseMossSize('768x1024'), { width: 768, height: 1024 });
  assert.deepEqual(parseMossSize(' 1536 × 1024 '), { width: 1536, height: 1024 });
  assert.deepEqual(parseMossSize('3840X2160'), { width: 3840, height: 2160 });
  assert.equal(parseMossSize('auto'), null);
  assert.equal(parseMossSize('0x1024'), null);
  assert.equal(parseMossSize('768x'), null);

  // Valid boundary cases
  assert.equal(validateMossCustomSize(512, 512).valid, true);
  assert.equal(validateMossCustomSize(512, 512).tier, '1K');
  assert.equal(validateMossCustomSize(1024, 1024).tier, '1K');
  assert.equal(validateMossCustomSize(2048, 2048).tier, '2K');
  assert.equal(validateMossCustomSize(3840, 2160).valid, true);
  assert.equal(validateMossCustomSize(3840, 2160).tier, '4K');
  assert.equal(validateMossCustomSize(256, 1024).valid, true); // 262,144 == 512²

  // Invalid cases
  const badStep = validateMossCustomSize(770, 1024);
  assert.equal(badStep.valid, false);
  assert.match(badStep.error ?? '', /16/);

  const tooSmallSide = validateMossCustomSize(240, 1280);
  assert.equal(tooSmallSide.valid, false);
  assert.match(tooSmallSide.error ?? '', /256/);

  const tooLargeSide = validateMossCustomSize(4112, 512);
  assert.equal(tooLargeSide.valid, false);
  assert.match(tooLargeSide.error ?? '', /4096/);

  const tooFewPixels = validateMossCustomSize(256, 512);
  assert.equal(tooFewPixels.valid, false);
  assert.match(tooFewPixels.error ?? '', /512/);

  const tooManyPixels = validateMossCustomSize(4096, 4096);
  assert.equal(tooManyPixels.valid, false);
  assert.match(tooManyPixels.error ?? '', /3840/);

  const nonInteger = validateMossCustomSize(768.5, 1024);
  assert.equal(nonInteger.valid, false);

  // 4K threshold (> 2048*2048 = 4,194,304)
  assert.equal(isMoss4kSize('2048x2048'), false);
  assert.equal(isMoss4kSize('2064x2048'), true);
  assert.equal(isMoss4kSize('3840x2160'), true);
  assert.equal(isMoss4kSize('2160x3840'), true);
  assert.equal(isMoss4kSize('invalid'), false);
});

test('formatMossSizeOptionLabel formats all 11 presets (tier, orientation, default, 4K) and falls back on invalid inputs', () => {
  assert.equal(MOSS_CUSTOM_SIZE_OPTION_VALUE, '__custom__');

  const expectedPresetLabels: Record<string, string> = {
    '512x512': '512×512 · 方图（1K 档）',
    '768x1024': '768×1024 · 竖图（1K 档 · 默认）',
    '1024x768': '1024×768 · 横图（1K 档）',
    '1024x1024': '1024×1024 · 方图（1K 档）',
    '1024x1536': '1024×1536 · 竖图（2K 档）',
    '1536x1024': '1536×1024 · 横图（2K 档）',
    '1920x1088': '1920×1088 · 宽屏（2K 档）',
    '1088x1920': '1088×1920 · 竖屏（2K 档）',
    '2048x2048': '2048×2048 · 方图（2K 档）',
    '3840x2160': '3840×2160 · 宽屏（4K · 不支持编辑 LoRA）',
    '2160x3840': '2160×3840 · 竖屏（4K · 不支持编辑 LoRA）',
  };

  assert.deepEqual(
    Object.keys(expectedPresetLabels),
    Array.from(MOSS_SIZE_PRESETS),
    'Expected preset label table must match MOSS_SIZE_PRESETS exactly',
  );

  for (const [size, expected] of Object.entries(expectedPresetLabels)) {
    assert.equal(formatMossSizeOptionLabel(size), expected, `Label mismatch for ${size}`);
  }

  // Non-preset valid dimensions & boundary aspect ratio (1.7 threshold)
  assert.equal(formatMossSizeOptionLabel('1280x720'), '1280×720 · 宽屏（1K 档）');
  assert.equal(formatMossSizeOptionLabel('720x1280'), '720×1280 · 竖屏（1K 档）');
  assert.equal(formatMossSizeOptionLabel(' 768 × 1024 '), '768×1024 · 竖图（1K 档 · 默认）');
  assert.equal(formatMossSizeOptionLabel('2064x2048'), '2064×2048 · 横图（4K · 不支持编辑 LoRA）');

  // Unrecognized inputs fall back to original string verbatim
  for (const raw of ['', '   ', 'auto', '0x1024', '768x', 'invalid-size']) {
    assert.equal(formatMossSizeOptionLabel(raw), raw);
  }
});

test('sampler classification and computeMossWork match MODULE 28561 budget formula', () => {
  for (const s of [
    'heun',
    'dpm_2',
    'dpm_2_ancestral',
    'dpmpp_2s_ancestral',
    'dpmpp_sde',
    'dpmpp_sde_gpu',
    'seeds_2',
    'sa_solver',
  ]) {
    assert.equal(isSecondOrderMossSampler(s), true, `${s} must be second-order`);
  }
  assert.equal(isSecondOrderMossSampler('euler'), false);
  assert.equal(isSecondOrderMossSampler('res_multistep'), false);
  assert.equal(isSecondOrderMossSampler('dpmpp_2m_sde'), false);

  assert.equal(isSdeAncestralMossSampler('dpmpp_2m_sde'), true);
  assert.equal(isSdeAncestralMossSampler('euler_ancestral'), true);
  assert.equal(isSdeAncestralMossSampler('lcm'), true);
  assert.equal(isSdeAncestralMossSampler('euler'), false);
  assert.equal(isSdeAncestralMossSampler('res_multistep'), false);

  assert.equal(computeMossWork(8, 1, 'euler'), 8);
  assert.equal(computeMossWork(8, 2.5, 'euler'), 16);
  assert.equal(computeMossWork(25, 2.5, 'res_multistep'), 50);
  assert.equal(computeMossWork(50, 3, 'euler'), 100);
  assert.equal(computeMossWork(10, 1, 'heun'), 19);
  assert.equal(computeMossWork(10, 2.5, 'heun'), 38);
  assert.equal(computeMossWork(0, 2, 'heun'), 0);
});

test('evaluateMossSamplingState computes defaults, edit CFG, budget alerts, suggestedTier, post, and SDE warning', () => {
  // Default medium
  const med = evaluateMossSamplingState(makeConfig());
  assert.equal(med.tier, 'medium');
  assert.equal(med.steps, 8);
  assert.equal(med.cfg, 1);
  assert.equal(med.shift, 5);
  assert.equal(med.sampler, 'euler');
  assert.equal(med.scheduler, 'simple');
  assert.equal(med.work, 8);
  assert.equal(med.budget, 12);
  assert.equal(med.overBudget, false);
  assert.equal(med.negativePromptEffective, false);
  assert.equal(med.hasActivePost, false);
  assert.equal(med.sdeDetailWarning, false);
  assert.equal(med.customCount, 0);

  // Edit mode uses editCfg (high: 3.5, max: 4)
  const highEdit = evaluateMossSamplingState(makeConfig({ quality: 'high' }), { isEdit: true });
  assert.equal(highEdit.cfg, 3.5);
  assert.equal(highEdit.work, 50);
  assert.equal(highEdit.overBudget, false);

  // Medium over-budget -> suggests high
  const overToHigh = evaluateMossSamplingState(makeConfig({ quality: 'medium', steps: 15 }));
  assert.equal(overToHigh.work, 15);
  assert.equal(overToHigh.overBudget, true);
  assert.equal(overToHigh.suggestedTier, 'high');

  // Medium with steps=28 -> high default CFG 2.5 gives W=56 > 50, so must suggest max!
  const overToMax = evaluateMossSamplingState(makeConfig({ quality: 'medium', steps: 28 }));
  assert.equal(overToMax.overBudget, true);
  assert.equal(overToMax.suggestedTier, 'max');

  // Extreme steps exceeding even max (477) -> suggestedTier === null
  const overAll = evaluateMossSamplingState(
    makeConfig({ quality: 'max', steps: 250, cfg: 2, sampler: 'heun' }),
  );
  assert.equal(overAll.overBudget, true);
  assert.equal(overAll.suggestedTier, null);

  // SDE sampler + positive detail_amount triggers warning; optical post sets hasActivePost
  const sdePost = evaluateMossSamplingState(
    makeConfig({
      quality: 'high',
      sampler: 'dpmpp_2m_sde',
      detail_amount: 0.12,
      post: { bloom: 0.3, grain: 0 },
    }),
  );
  assert.equal(sdePost.sdeDetailWarning, true);
  assert.equal(sdePost.detailLevel, 'light');
  assert.equal(sdePost.hasActivePost, true);
  assert.equal(sdePost.post.bloom, 0.3);
  assert.equal(sdePost.post.grain, 0);
  assert.equal(sdePost.customCount, 3);
  assert.equal(getMossDetailLevel(null), 'off');
  assert.equal(getMossDetailLevel(0.12), 'light');
  assert.equal(getMossDetailLevel(0.25), 'strong');
  assert.equal(getMossDetailLevel(0.4), 'custom');
});

test('applyMossQualityChange clears steps/cfg/sampler overrides while preserving other settings', () => {
  const original = makeConfig({
    quality: 'medium',
    steps: 18,
    cfg: 3.5,
    shift: 7,
    sampler: 'heun',
    scheduler: 'beta57',
    detail_amount: 0.25,
    post: { bloom: 0.2 },
    seed: 12345,
  });

  const next = applyMossQualityChange(original, 'high');
  assert.equal(next.quality, 'high');
  assert.equal(next.steps, null);
  assert.equal(next.cfg, null);
  assert.equal(next.sampler, '');
  // Preserved fields
  assert.equal(next.shift, 7);
  assert.equal(next.scheduler, 'beta57');
  assert.equal(next.detail_amount, 0.25);
  assert.deepEqual(next.post, { bloom: 0.2 });
  assert.equal(next.seed, 12345);
  // Original untouched
  assert.equal(original.quality, 'medium');
  assert.equal(original.steps, 18);
  assert.equal(original.sampler, 'heun');
});

test('classifyMossLoraCategory, strength validation, and anime edit detection handle real catalog entries', () => {
  assert.equal(classifyMossLoraCategory('风格渲染 · 2.5D 风格（Okitatsuki）', 'standard'), '风格渲染');
  assert.equal(classifyMossLoraCategory('光影与氛围 · 树影漏光', 'standard'), '光影与氛围');
  assert.equal(classifyMossLoraCategory('画师 · 画师 米山舞', 'standard'), '画师');
  assert.equal(classifyMossLoraCategory('细节修正与构图 · 手部增强 v1', 'standard'), '细节修正与构图');
  assert.equal(
    classifyMossLoraCategory('Moss-Image-Edit · 人物一致性二次元 v2', 'edit'),
    '人物一致性编辑',
  );
  assert.equal(classifyMossLoraCategory('未分类自定义风格', 'standard'), '其他');

  assert.equal(
    isAnimeEditLora({ slot: 85, kind: 'edit', edit_format: 'ai-toolkit', max_references: 1 }),
    true,
  );
  assert.equal(
    isAnimeEditLora({ slot: 86, kind: 'edit', edit_format: 'Moss-Image-Edit', max_references: 4 }),
    false,
  );
  assert.equal(isAnimeEditLora({ slot: 1, kind: 'standard' }), false);

  assert.equal(getMossLoraDefaultStrength({ default_strength: 0.75, kind: 'standard' }), 0.75);
  assert.equal(getMossLoraDefaultStrength({ default_strength: 0, kind: 'standard' }), 0.6);
  assert.equal(getMossLoraDefaultStrength({ default_strength: -0.5, kind: 'edit' }), 1);

  assert.equal(isValidMossLoraStrength(-1.5, 'standard'), true);
  assert.equal(isValidMossLoraStrength(0, 'standard'), false);
  assert.equal(isValidMossLoraStrength(2.1, 'standard'), false);
  assert.equal(isValidMossLoraStrength(-0.5, 'edit'), false);
  assert.equal(isValidMossLoraStrength(0, 'edit'), false);
  assert.equal(isValidMossLoraStrength(0.05, 'edit'), true);
  assert.equal(isValidMossLoraStrength(1, 'edit'), true);

  assert.equal(
    formatMossCatalogVersionShort('e1-b8f507e08f4e9830498c9159d125a2b7'),
    'e1-b8f507e0…',
  );
  assert.equal(formatMossCatalogVersionShort('v1'), 'v1');
});

test('loadMossFavoriteLoraNames and toggleMossFavoriteLoraName persist by name and survive storage errors', () => {
  const prevLocalStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  const { map, storage } = createFakeStorage();
  Object.defineProperty(globalThis, 'localStorage', {
    value: storage,
    configurable: true,
    writable: true,
  });

  try {
    assert.deepEqual(loadMossFavoriteLoraNames(), []);

    const added1 = toggleMossFavoriteLoraName('风格渲染 · 鲜明水彩风');
    assert.deepEqual(added1, ['风格渲染 · 鲜明水彩风']);
    assert.deepEqual(loadMossFavoriteLoraNames(), ['风格渲染 · 鲜明水彩风']);

    const added2 = toggleMossFavoriteLoraName('画师 · 画师 米山舞');
    assert.deepEqual(added2, ['画师 · 画师 米山舞', '风格渲染 · 鲜明水彩风']);

    // Blank / invalid names are ignored
    assert.deepEqual(toggleMossFavoriteLoraName('   '), added2);

    // Toggle off removes item; removing last item cleans up storage key
    const afterRemove1 = toggleMossFavoriteLoraName('画师 · 画师 米山舞');
    assert.deepEqual(afterRemove1, ['风格渲染 · 鲜明水彩风']);
    const afterRemove2 = toggleMossFavoriteLoraName('风格渲染 · 鲜明水彩风');
    assert.deepEqual(afterRemove2, []);
    assert.equal(map.has(MOSS_FAVORITE_LORAS_STORAGE_KEY), false);

    // Corrupted JSON falls back cleanly
    map.set(MOSS_FAVORITE_LORAS_STORAGE_KEY, '{bad-json');
    assert.deepEqual(loadMossFavoriteLoraNames(), []);

    // Throwing localStorage never crashes
    Object.defineProperty(globalThis, 'localStorage', {
      value: {
        getItem() {
          throw new Error('SecurityError');
        },
        setItem() {
          throw new Error('SecurityError');
        },
        removeItem() {
          throw new Error('SecurityError');
        },
      },
      configurable: true,
      writable: true,
    });
    assert.deepEqual(loadMossFavoriteLoraNames(), []);
    assert.deepEqual(toggleMossFavoriteLoraName('风格渲染 · 油画厚涂风'), ['风格渲染 · 油画厚涂风']);
  } finally {
    if (prevLocalStorage) {
      Object.defineProperty(globalThis, 'localStorage', prevLocalStorage);
    } else {
      delete (globalThis as { localStorage?: unknown }).localStorage;
    }
  }
});

test('MossLoraPicker & MossImageSettingsSection use 100% world-themes.css dark-mapped color tokens and zero hardcoded inline color styles', () => {
  const worldThemesCss = fs.readFileSync(
    path.join(FRONTEND_ROOT, 'src', 'styles', 'world-themes.css'),
    'utf8',
  );
  const files = [
    path.join(FRONTEND_ROOT, 'src', 'components', 'MossLoraPicker.tsx'),
    path.join(FRONTEND_ROOT, 'src', 'components', 'MossImageSettingsSection.tsx'),
  ];

  const tokenRe =
    /(?:[a-z0-9-]+:)*(?:(?:bg|text|border|ring|outline|divide|from|via|to|accent)-\[#[0-9A-Fa-f]{3,8}\](?:\/\d+)?|(?:bg|ring)-white(?:\/\d+)?)/g;

  for (const filePath of files) {
    const src = fs.readFileSync(filePath, 'utf8');
    const rel = path.relative(FRONTEND_ROOT, filePath);

    assert.doesNotMatch(
      src,
      /style\s*=\s*\{\{[\s\S]{0,200}(?:background|color\s*:)/i,
      `${rel} must not use hardcoded inline background or color styles`,
    );

    const usedTokens = new Set(Array.from(src.matchAll(tokenRe), (m) => m[0]));
    const unmapped = Array.from(usedTokens).filter(
      (token) => !worldThemesCss.includes(`[class~="${token}"]`),
    );
    assert.deepEqual(
      unmapped,
      [],
      `${rel} uses color/white-surface tokens missing from world-themes.css dark mapping: ${unmapped.join(', ')}`,
    );
  }
});

test('MossImageSettingsSection and MossLoraPicker render cleanly with key testids, ARIA roles, budget alert, 4K conflict, and pagination', async () => {
  const server = await createServer({
    root: FRONTEND_ROOT,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { middlewareMode: true, hmr: false },
  });

  try {
    const sectionMod = (await server.ssrLoadModule(
      '/src/components/MossImageSettingsSection.tsx',
    )) as {
      MossImageSettingsSection: React.ComponentType<{
        config: MossImageBackendConfig;
        onChange: (patch: Partial<MossImageBackendConfig>) => void;
        apiKeyDraft: string;
        onApiKeyDraftChange: (v: string) => void;
        clearApiKey: boolean;
        onClearApiKeyChange: (v: boolean) => void;
        onFetchLoras: () => Promise<MossLoraCatalogResponse>;
        catalog: MossLoraCatalogResponse | null;
        fetchingLoras: boolean;
        loraError: string | null;
        onCustomSizeErrorChange?: (error: string | null) => void;
        onAcceptDriftedLora?: (slot: number, item: MossLoraCatalogItem) => void;
        crossOriginNeedsKey?: boolean;
      }>;
    };

    const items = Array.from({ length: 28 }, (_, idx) => ({
      slot: idx + 1,
      name: idx === 0 ? '风格渲染 · 2.5D 风格（Okitatsuki）' : `细节修正与构图 · 测试项 ${idx + 1}`,
      available: true,
      default_strength: 0.6,
      scope: idx >= 20 ? 'hidden' : 'public',
      kind: 'standard',
    }));
    items.push({
      slot: 85,
      name: 'Moss-Image-Edit · 人物一致性二次元 v2',
      available: true,
      default_strength: 1,
      scope: 'public',
      kind: 'edit',
      // @ts-expect-error extra edit fields included on edit catalog item
      edit_format: 'ai-toolkit',
      max_references: 1,
    });

    const sampleCatalog: MossLoraCatalogResponse = {
      ok: true,
      model: 'moss-image',
      group: 'MOSS',
      catalog_version: 'e1-b8f507e08f4e9830498c9159d125a2b7',
      max_mix: 32,
      total: items.length,
      public_count: 21,
      hidden_count: 8,
      edit_count: 1,
      items,
      message: '',
    };

    // 1) Default medium config renders all core testids & CFG=1 negative hint
    const defaultHtml = renderToStaticMarkup(
      React.createElement(sectionMod.MossImageSettingsSection, {
        config: makeConfig(),
        onChange: () => {},
        apiKeyDraft: '',
        onApiKeyDraftChange: () => {},
        clearApiKey: false,
        onClearApiKeyChange: () => {},
        onFetchLoras: async () => sampleCatalog,
        catalog: null,
        fetchingLoras: false,
        loraError: null,
      }),
    );

    for (const expectedTestId of [
      'imggen-moss-api-key',
      'imggen-moss-group',
      'imggen-moss-size-select',
      'imggen-moss-fetch-loras',
      'imggen-moss-quality-medium',
      'imggen-moss-quality-high',
      'imggen-moss-quality-max',
      'imggen-moss-char-ref-toggle',
      'imggen-moss-cfg-neg-hint',
    ]) {
      assert.ok(
        defaultHtml.includes(`data-testid="${expectedTestId}"`),
        `Default MOSS render missing data-testid="${expectedTestId}"`,
      );
    }

    // Native <select> renders label association, all 11 preset options + __custom__, no legacy pill buttons
    const sizeSelectMatch = /<select\b([^>]*data-testid="imggen-moss-size-select"[^>]*)>([\s\S]*?)<\/select>/.exec(
      defaultHtml,
    );
    assert.ok(sizeSelectMatch, 'Default MOSS render must include native <select> for size');
    const sizeSelectIdMatch = /\bid="([^"]+)"/.exec(sizeSelectMatch[1]);
    assert.ok(sizeSelectIdMatch, 'Size <select> must have an id attribute');
    assert.ok(
      defaultHtml.includes(`for="${sizeSelectIdMatch[1]}"`),
      'Size <select> must have an associated <label htmlFor>',
    );
    const sizeOptionsHtml = sizeSelectMatch[2];
    for (const preset of MOSS_SIZE_PRESETS) {
      assert.ok(
        sizeOptionsHtml.includes(`value="${preset}"`),
        `Size <select> missing preset option value="${preset}"`,
      );
      assert.ok(
        sizeOptionsHtml.includes(formatMossSizeOptionLabel(preset)),
        `Size <select> missing formatted label for ${preset}`,
      );
    }
    assert.ok(
      sizeOptionsHtml.includes(`value="${MOSS_CUSTOM_SIZE_OPTION_VALUE}"`),
      'Size <select> missing custom size option',
    );
    assert.ok(
      sizeOptionsHtml.includes('自定义尺寸（256–4096，16 像素对齐）'),
      'Size <select> missing custom size option label',
    );
    assert.match(
      sizeOptionsHtml,
      /<option\b(?=[^>]*\bvalue="768x1024")(?=[^>]*\bselected(?:="")?)[^>]*>/,
      'Default preset size 768x1024 should be selected in <select>',
    );
    assert.equal(
      defaultHtml.includes('data-testid="imggen-moss-size-512x512"'),
      false,
      'Legacy preset size pill buttons must not be rendered',
    );
    assert.equal(
      defaultHtml.includes('data-testid="imggen-moss-size-custom-toggle"'),
      false,
      'Legacy custom size toggle button must not be rendered',
    );
    assert.equal(
      defaultHtml.includes('data-testid="imggen-moss-custom-width"'),
      false,
      'Default preset size must not expand custom width input',
    );
    assert.equal(
      defaultHtml.includes('data-testid="imggen-moss-custom-height"'),
      false,
      'Default preset size must not expand custom height input',
    );
    assert.ok(
      defaultHtml.includes('高级采样与光学后期'),
      'Sampling disclosure title should use compact 390px single-line wording',
    );
    assert.equal(
      defaultHtml.includes('高级采样、细节增强与光学后期'),
      false,
      'Legacy verbose sampling disclosure title should be replaced',
    );

    // 2) Over-budget + 4K + edit LoRA + SDE detail warning + paginated catalog (>24 items)
    const complexHtml = renderToStaticMarkup(
      React.createElement(sectionMod.MossImageSettingsSection, {
        config: makeConfig({
          size: '3840x2160',
          quality: 'medium',
          steps: 18,
          sampler: 'dpmpp_2m_sde',
          detail_amount: 0.12,
          loras: [
            {
              slot: 85,
              strength: 1,
              name: 'Moss-Image-Edit · 人物一致性二次元 v2',
              kind: 'edit',
              scope: 'public',
              edit_format: 'ai-toolkit',
              max_references: 1,
            },
            {
              slot: 999,
              strength: 0.6,
              name: '已下架旧槽位',
              kind: 'standard',
              scope: 'hidden',
            },
          ],
        }),
        onChange: () => {},
        apiKeyDraft: '',
        onApiKeyDraftChange: () => {},
        clearApiKey: false,
        onClearApiKeyChange: () => {},
        onFetchLoras: async () => sampleCatalog,
        catalog: sampleCatalog,
        fetchingLoras: false,
        loraError: null,
      }),
    );

    const complexSizeSelectMatch =
      /<select\b[^>]*data-testid="imggen-moss-size-select"[^>]*>([\s\S]*?)<\/select>/.exec(
        complexHtml,
      );
    assert.ok(complexSizeSelectMatch, '4K render must include size <select>');
    assert.match(
      complexSizeSelectMatch[1],
      /<option\b(?=[^>]*\bvalue="3840x2160")(?=[^>]*\bselected(?:="")?)[^>]*>/,
      '4K preset size 3840x2160 should be selected in <select>',
    );
    assert.ok(complexHtml.includes('当前：3840 × 2160 · 4K 档'));
    assert.ok(complexHtml.includes('>4K</span>'));
    assert.ok(complexHtml.includes('data-testid="imggen-moss-budget-alert"'));
    assert.ok(complexHtml.includes('data-testid="imggen-moss-switch-suggested-tier"'));
    assert.ok(complexHtml.includes('data-testid="imggen-moss-4k-notice"'));
    assert.ok(complexHtml.includes('data-testid="imggen-moss-sde-hint"'));
    assert.ok(complexHtml.includes('单参考图 · 自动升 max + sgm_uniform'));
    assert.ok(complexHtml.includes('4K 画幅'));
    assert.ok(complexHtml.includes('在最新目录中不可用'));
    assert.ok(complexHtml.includes('data-testid="imggen-moss-lora-show-more"'));
    assert.ok(complexHtml.includes('data-testid="imggen-moss-lora-show-all"'));

    // 3) P1-05 drifted slot (name/kind mismatch) + P1-01 crossOriginNeedsKey + P2-01 invalid custom size
    const driftAndCrossOriginHtml = renderToStaticMarkup(
      React.createElement(sectionMod.MossImageSettingsSection, {
        config: makeConfig({
          has_api_key: true,
          api_key_hint: '****abcd',
          base_url: 'https://custom-relay.example.com',
          size: '770x1024',
          loras: [
            {
              slot: 1,
              strength: 0.6,
              name: '旧目录槽位 · 水墨画风 v1',
              kind: 'standard',
              scope: 'public',
            },
            {
              slot: 2,
              strength: 0.8,
              name: '细节修正与构图 · 测试项 2',
              kind: 'edit',
              scope: 'public',
            },
          ],
        }),
        onChange: () => {},
        apiKeyDraft: '',
        onApiKeyDraftChange: () => {},
        clearApiKey: false,
        onClearApiKeyChange: () => {},
        onFetchLoras: async () => sampleCatalog,
        onCustomSizeErrorChange: () => {},
        onAcceptDriftedLora: () => {},
        crossOriginNeedsKey: true,
        catalog: sampleCatalog,
        fetchingLoras: false,
        loraError: null,
      }),
    );

    // P1-05: Name-drifted slot preserves original title and renders role="alert" + explicit accept button
    assert.ok(driftAndCrossOriginHtml.includes('data-testid="imggen-moss-lora-drift-1"'));
    assert.ok(driftAndCrossOriginHtml.includes('data-testid="imggen-moss-lora-accept-1"'));
    assert.ok(driftAndCrossOriginHtml.includes('确认替换为当前项'));
    assert.ok(driftAndCrossOriginHtml.includes('目录槽位已变更为「风格渲染 · 2.5D 风格（Okitatsuki）」（原为「旧目录槽位 · 水墨画风 v1」）'));
    // P1-05: Kind-drifted slot also triggers role="alert" + accept button
    assert.ok(driftAndCrossOriginHtml.includes('data-testid="imggen-moss-lora-drift-2"'));
    assert.ok(driftAndCrossOriginHtml.includes('data-testid="imggen-moss-lora-accept-2"'));
    assert.ok(driftAndCrossOriginHtml.includes('类型已变更'));
    // P1-01: Cross-origin base_url warning alert + aria-invalid on API Key input
    assert.ok(driftAndCrossOriginHtml.includes('data-testid="imggen-moss-cross-origin-key-alert"'));
    assert.ok(
      driftAndCrossOriginHtml.includes(
        '接口已切换到新站点，需重新输入该站点 API Key 才能拉取目录或保存',
      ),
    );
    assert.match(
      driftAndCrossOriginHtml,
      /data-testid="imggen-moss-api-key"[^>]*aria-invalid="true"/,
    );
    // P2-01: Non-16-aligned custom size selects __custom__, opens custom inputs, and renders validation alert
    const driftSizeSelectMatch =
      /<select\b[^>]*data-testid="imggen-moss-size-select"[^>]*>([\s\S]*?)<\/select>/.exec(
        driftAndCrossOriginHtml,
      );
    assert.ok(driftSizeSelectMatch, 'Custom size render must include size <select>');
    assert.match(
      driftSizeSelectMatch[1],
      new RegExp(
        `<option\\b(?=[^>]*\\bvalue="${MOSS_CUSTOM_SIZE_OPTION_VALUE}")(?=[^>]*\\bselected(?:="")?)[^>]*>`,
      ),
      'Non-preset size 770x1024 must select the custom size option in <select>',
    );
    assert.ok(driftAndCrossOriginHtml.includes('data-testid="imggen-moss-custom-width"'));
    assert.ok(driftAndCrossOriginHtml.includes('data-testid="imggen-moss-custom-height"'));
    assert.ok(driftAndCrossOriginHtml.includes('宽度和高度均须为 16 的倍数'));
  } finally {
    await server.close();
  }
});
