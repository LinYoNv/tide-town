import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';
import {
  DEFAULT_MOSS_BASE_URL,
  DEFAULT_MOSS_IMAGE_CONFIG,
  DEFAULT_MOSS_MODEL,
  DEFAULT_MOSS_SIZE,
  MOSS_SAMPLERS,
  MOSS_SCHEDULERS,
  MOSS_SIZE_PRESETS,
  type MossImageBackendConfig,
  type MossLoraCatalogItem,
  type MossLoraCatalogResponse,
  type MossLoraSelection,
} from '../mossImageHelpers.ts';

// Allow Node's native TS loader to resolve extensionless relative TS imports inside imageGenApi.ts & api.ts
registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context);
    } catch (err) {
      if (
        (specifier.startsWith('./') || specifier.startsWith('../')) &&
        !specifier.endsWith('.ts') &&
        !specifier.endsWith('.tsx') &&
        !specifier.endsWith('.js') &&
        context.parentURL?.startsWith('file:')
      ) {
        const base = path.resolve(path.dirname(fileURLToPath(context.parentURL)), specifier);
        if (fs.existsSync(`${base}.ts`)) {
          return nextResolve(`${specifier}.ts`, context);
        }
      }
      throw err;
    }
  },
});

const {
  DEFAULT_IMAGE_GEN_CONFIG,
  FALLBACK_IMAGE_GEN_PRESETS,
  imageGenApi,
  normalizeImageGenConfig,
  normalizeMossLoraCatalogResponse,
} = await import('../imageGenApi.ts');

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

function makeMossConfig(overrides: Partial<MossImageBackendConfig> = {}): MossImageBackendConfig {
  return {
    ...DEFAULT_MOSS_IMAGE_CONFIG,
    post: { ...(overrides.post ?? {}) },
    loras: overrides.loras ? [...overrides.loras] : [],
    ...overrides,
  };
}

function makeCatalog(
  items: MossLoraCatalogItem[],
  overrides: Partial<MossLoraCatalogResponse> = {},
): MossLoraCatalogResponse {
  return {
    ok: true,
    model: 'moss-image',
    group: 'MOSS',
    catalog_version: 'ver-next-002',
    max_mix: 32,
    total: items.length,
    public_count: items.filter((i) => i.scope !== 'hidden').length,
    hidden_count: items.filter((i) => i.scope === 'hidden').length,
    edit_count: items.filter((i) => i.kind === 'edit').length,
    items,
    message: '',
    ...overrides,
  };
}

test('normalizeImageGenConfig deserializes full moss_image config, sanitizes post/loras/nullables, and sets configured_backends.moss_image', () => {
  const cfg = normalizeImageGenConfig({
    enabled: true,
    active_backend: 'moss_image',
    request_timeout: 450,
    sta1n: { base_url: 'https://sta1n.example.com', has_token: true },
    nai_native: { has_api_key: false },
    gpt_image: { has_api_key: true },
    moss_image: {
      base_url: 'https://aiapi.starbridge.zone',
      has_api_key: true,
      api_key_hint: '****9a8b',
      model: 'moss-image',
      group: 'MOSS',
      size: '1024x1536',
      quality: 'HIGH',
      quality_preset: 'default',
      negative_preset: 'clean',
      negative_prompt: '  custom tag, keep spaces  ',
      seed: 0,
      steps: '25',
      cfg: 2.5,
      shift: 6.5,
      sampler: 'res_multistep',
      scheduler: 'beta57',
      detail_amount: 0.12,
      post: {
        bloom: 0.35,
        lut: 0,
        natural_look: -0.2,
        grain: 1.5,
        lens: true,
        unknown_key: 0.8,
      },
      edit_strength: 1.2,
      auto_high_on_edit: false,
      enable_char_reference: false,
      enable_user_char_reference: true,
      loras: [
        {
          slot: 1,
          strength: -0.75,
          name: '风格渲染 · 2.5D',
          kind: 'standard',
          scope: 'public',
        },
        {
          slot: 1, // duplicate slot should be dropped
          strength: 0.5,
          name: '重复槽位',
        },
        {
          slot: 0, // invalid slot should be dropped
          strength: 0.6,
        },
        {
          slot: '85',
          strength: 1,
          name: 'Moss-Image-Edit · 二次元',
          kind: 'edit',
          scope: 'hidden',
          edit_format: 'ai-toolkit',
          max_references: 1,
        },
        {
          slot: 88,
          strength: -0.5, // negative strength on edit LoRA falls back to 1
          name: '非法负权编辑',
          kind: 'edit',
        },
      ],
      lora_catalog_version: 'e1-b8f507e08f4e',
      proxy_url: 'socks5h://127.0.0.1:1080',
    },
    presets: {
      moss_models: ['moss-image'],
      moss_sizes: ['768x1024', '1024x1536'],
      moss_quick_base_urls: [
        { id: 'main', label: '星桥主线路', url: 'https://aiapi.starbridge.zone' },
      ],
    },
  });

  assert.equal(cfg.active_backend, 'moss_image');
  assert.equal(cfg.request_timeout, 450);
  assert.equal(cfg.configured_backends?.moss_image, true);
  assert.equal(cfg.configured_backends?.sta1n, true);
  assert.equal(cfg.configured_backends?.nai_native, false);
  assert.equal(cfg.configured_backends?.gpt_image, true);

  assert.equal(cfg.moss_image.base_url, 'https://aiapi.starbridge.zone');
  assert.equal(cfg.moss_image.has_api_key, true);
  assert.equal(cfg.moss_image.api_key_hint, '****9a8b');
  assert.equal(cfg.moss_image.model, 'moss-image');
  assert.equal(cfg.moss_image.group, 'MOSS');
  assert.equal(cfg.moss_image.size, '1024x1536');
  assert.equal(cfg.moss_image.quality, 'high');
  assert.equal(cfg.moss_image.quality_preset, 'default');
  assert.equal(cfg.moss_image.negative_preset, 'clean');
  assert.equal(cfg.moss_image.negative_prompt, '  custom tag, keep spaces  ');
  assert.equal(cfg.moss_image.seed, 0);
  assert.equal(cfg.moss_image.steps, 25);
  assert.equal(cfg.moss_image.cfg, 2.5);
  assert.equal(cfg.moss_image.shift, 6.5);
  assert.equal(cfg.moss_image.sampler, 'res_multistep');
  assert.equal(cfg.moss_image.scheduler, 'beta57');
  assert.equal(cfg.moss_image.detail_amount, 0.12);
  assert.deepEqual(cfg.moss_image.post, { bloom: 0.35, grain: 1 });
  assert.equal(cfg.moss_image.edit_strength, 1.2);
  assert.equal(cfg.moss_image.auto_high_on_edit, false);
  assert.equal(cfg.moss_image.enable_char_reference, false);
  assert.equal(cfg.moss_image.enable_user_char_reference, true);
  assert.equal(cfg.moss_image.lora_catalog_version, 'e1-b8f507e08f4e');
  assert.equal(cfg.moss_image.proxy_url, 'socks5h://127.0.0.1:1080');

  assert.equal(cfg.moss_image.loras.length, 3);
  assert.deepEqual(cfg.moss_image.loras[0], {
    slot: 1,
    strength: -0.75,
    name: '风格渲染 · 2.5D',
    kind: 'standard',
    scope: 'public',
    edit_format: null,
    max_references: null,
  });
  assert.deepEqual(cfg.moss_image.loras[1], {
    slot: 85,
    strength: 1,
    name: 'Moss-Image-Edit · 二次元',
    kind: 'edit',
    scope: 'hidden',
    edit_format: 'ai-toolkit',
    max_references: 1,
  });
  assert.equal(cfg.moss_image.loras[2].slot, 88);
  assert.equal(cfg.moss_image.loras[2].strength, 1);

  assert.deepEqual(cfg.presets.moss_sizes, ['768x1024', '1024x1536']);
  assert.deepEqual(cfg.presets.moss_relay_urls, [
    { id: 'main', label: '星桥主线路', base_url: 'https://aiapi.starbridge.zone', note: undefined },
  ]);
});

test('normalizeImageGenConfig falls back cleanly when moss_image or moss presets are absent or malformed', () => {
  const cfg = normalizeImageGenConfig({
    active_backend: 'unknown_backend',
    moss_image: {
      steps: false,
      cfg: '   ',
      shift: true,
      detail_amount: 0,
      seed: -99,
      quality: 'ultra',
      quality_preset: 'bad',
      negative_preset: 'bad',
    },
    configured_backends: {
      nai_native: false,
      sta1n: false,
      gpt_image: false,
    },
  });

  assert.equal(cfg.active_backend, 'sta1n');
  assert.equal(cfg.configured_backends?.moss_image, false);
  assert.equal(cfg.moss_image.base_url, DEFAULT_MOSS_BASE_URL);
  assert.equal(cfg.moss_image.model, DEFAULT_MOSS_MODEL);
  assert.equal(cfg.moss_image.size, DEFAULT_MOSS_SIZE);
  assert.equal(cfg.moss_image.quality, 'medium');
  assert.equal(cfg.moss_image.quality_preset, 'none');
  assert.equal(cfg.moss_image.negative_preset, 'none');
  assert.equal(cfg.moss_image.seed, -1);
  assert.equal(cfg.moss_image.steps, null);
  assert.equal(cfg.moss_image.cfg, null);
  assert.equal(cfg.moss_image.shift, null);
  assert.equal(cfg.moss_image.detail_amount, null);
  assert.deepEqual(cfg.moss_image.post, {});
  assert.deepEqual(cfg.moss_image.loras, []);
  assert.equal(cfg.moss_image.auto_high_on_edit, true);
  assert.equal(cfg.moss_image.enable_char_reference, true);
  assert.equal(cfg.moss_image.enable_user_char_reference, false);

  const explicitFalse = normalizeImageGenConfig({
    moss_image: { has_api_key: true },
    configured_backends: { moss_image: false },
  });
  assert.equal(explicitFalse.configured_backends?.moss_image, false);

  assert.deepEqual(cfg.presets.moss_models, FALLBACK_IMAGE_GEN_PRESETS.moss_models);
  assert.equal(cfg.presets.moss_sizes.length, MOSS_SIZE_PRESETS.length);
  assert.equal(cfg.presets.moss_samplers.length, MOSS_SAMPLERS.length);
  assert.equal(cfg.presets.moss_schedulers.length, MOSS_SCHEDULERS.length);
  assert.deepEqual(cfg.presets.moss_qualities, ['medium', 'high', 'max']);
  assert.deepEqual(cfg.presets.moss_quality_presets, ['none', 'default']);
  assert.deepEqual(cfg.presets.moss_negative_presets, ['none', 'default', 'clean']);
  assert.equal(cfg.presets.moss_relay_urls.length, 3);
  assert.equal(DEFAULT_IMAGE_GEN_CONFIG.configured_backends?.moss_image, false);
});

test('normalizeMossLoraCatalogResponse and imageGenApi.fetchMossLoras normalize catalog and POST /api/image-gen/moss/loras [STUB fetch]', async () => {
  const normalized = normalizeMossLoraCatalogResponse({
    ok: true,
    model: 'moss-image',
    group: 'MOSS',
    catalog_version: 'ver-123',
    items: [
      { slot: 1, name: '风格渲染 · 水彩', scope: 'public', kind: 'standard', default_strength: 0.7 },
      { slot: 1, name: '重复跳过' },
      { slot: -2, name: '非法跳过' },
      {
        slot: 85,
        name: 'Moss-Image-Edit · 二次元',
        scope: 'hidden',
        kind: 'edit',
        edit_format: 'ai-toolkit',
        max_references: 1,
        default_strength: 0,
      },
    ],
  });

  assert.equal(normalized.ok, true);
  assert.equal(normalized.group, 'MOSS');
  assert.equal(normalized.catalog_version, 'ver-123');
  assert.equal(normalized.max_mix, 32);
  assert.equal(normalized.total, 2);
  assert.equal(normalized.public_count, 1);
  assert.equal(normalized.hidden_count, 1);
  assert.equal(normalized.edit_count, 1);
  assert.equal(normalized.items[1].default_strength, 1);
  assert.equal(normalized.items[1].edit_format, 'ai-toolkit');
  assert.equal(normalized.items[1].max_references, 1);

  // [STUB] Verify REST transport contract for imageGenApi.fetchMossLoras
  const prevFetch = globalThis.fetch;
  let capturedUrl = '';
  let capturedMethod = '';
  let capturedBody = '';
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    capturedUrl = String(input);
    capturedMethod = init?.method ?? 'GET';
    capturedBody = typeof init?.body === 'string' ? init.body : '';
    return new Response(
      JSON.stringify({
        ok: true,
        model: 'moss-image',
        group: 'MOSS',
        catalog_version: 'e1-abc',
        max_mix: 32,
        total: 116,
        public_count: 86,
        hidden_count: 30,
        edit_count: 2,
        items: [
          {
            slot: 1,
            name: '风格渲染 · 2.5D',
            available: true,
            default_strength: 0.6,
            scope: 'public',
            kind: 'standard',
          },
        ],
        message: '',
      }),
      { status: 200, headers: { 'Content-Type': 'application/json' } },
    );
  }) as typeof fetch;

  try {
    const res = await imageGenApi.fetchMossLoras({
      base_url: 'https://api.starbridge.zone',
      model: 'moss-image',
      group: 'MOSS',
      proxy_url: '',
      api_key: 'fixture-moss-token-001',
    });
    assert.ok(capturedUrl.endsWith('/api/image-gen/moss/loras'));
    assert.equal(capturedMethod, 'POST');
    assert.deepEqual(JSON.parse(capturedBody), {
      base_url: 'https://api.starbridge.zone',
      model: 'moss-image',
      group: 'MOSS',
      proxy_url: '',
      api_key: 'fixture-moss-token-001',
    });
    assert.equal(res.ok, true);
    assert.equal(res.total, 116);
    assert.equal(res.hidden_count, 30);
    assert.equal(res.catalog_version, 'e1-abc');
  } finally {
    globalThis.fetch = prevFetch;
  }
});

test('ImageGenSettingsPanel covers P1-05 safe LoRA reconciliation, P1-01 cross-origin guard, P2-01 custom size block, payload, and SSR', async () => {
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
    const routerMod = (await server.ssrLoadModule('react-router-dom')) as {
      MemoryRouter: React.ComponentType<{ children?: React.ReactNode }>;
    };
    const panelMod = (await server.ssrLoadModule(
      '/src/components/ImageGenSettingsPanel.tsx',
    )) as {
      BACKENDS: Array<{ id: string; label: string; desc: string }>;
      EMPTY_SECRETS: Record<string, string | boolean>;
      ImageGenSettingsPanel: React.ComponentType<{ characters?: unknown[] }>;
      isNaiImageGenBackend: (backend: string) => boolean;
      isBackendConfigured: (cfg: unknown, secrets: unknown, id: string) => boolean;
      isSameOrTrustedMossOrigin: (savedUrl: string, targetUrl: string) => boolean;
      isMossCrossOriginKeyRequired: (params: {
        savedBaseUrl: string;
        draftBaseUrl: string;
        hasApiKey: boolean;
        apiKeyDraft: string;
        clearApiKey: boolean;
      }) => boolean;
      shouldInvalidateMossCatalogOnPatch: (
        current: MossImageBackendConfig,
        patch: Partial<MossImageBackendConfig>,
      ) => boolean;
      reconcileMossLorasWithCatalog: (
        selected: MossLoraSelection[],
        catalog: MossLoraCatalogResponse,
      ) => {
        loras: MossLoraSelection[];
        autoRemappedCount: number;
        unresolvedSlots: number[];
        canCommitCatalogVersion: boolean;
      };
      acceptDriftedMossLora: (
        mossCfg: MossImageBackendConfig,
        slot: number,
        item: MossLoraCatalogItem,
        catalog: MossLoraCatalogResponse | null,
      ) => MossImageBackendConfig;
      applyMossLorasPatchWithCatalogSync: (
        mossCfg: MossImageBackendConfig,
        nextLoras: MossLoraSelection[],
        catalog: MossLoraCatalogResponse | null,
      ) => MossImageBackendConfig;
      validateMossConfigBeforeSave: (
        mossCfg: MossImageBackendConfig,
        opts?: {
          catalog?: MossLoraCatalogResponse | null;
          customSizeError?: string | null;
          crossOriginNeedsKey?: boolean;
        },
      ) => string | null;
      buildImageGenUpdatePayload: (cfg: unknown, secrets: unknown) => Record<string, unknown>;
    };

    // 1) 4 independent backends with exact MOSS metadata + NAI backend classifier
    assert.deepEqual(
      panelMod.BACKENDS.map((b) => b.id),
      ['sta1n', 'nai_native', 'gpt_image', 'moss_image'],
    );
    assert.deepEqual(panelMod.BACKENDS[3], {
      id: 'moss_image',
      label: 'MOSS Image',
      desc: '星桥自部署 · LoRA',
    });
    assert.equal(panelMod.isNaiImageGenBackend('sta1n'), true);
    assert.equal(panelMod.isNaiImageGenBackend('nai_native'), true);
    assert.equal(panelMod.isNaiImageGenBackend('gpt_image'), false);
    assert.equal(panelMod.isNaiImageGenBackend('moss_image'), false);

    // 2) isBackendConfigured supports moss_image independently
    const cfgWithMoss = normalizeImageGenConfig({
      moss_image: { has_api_key: true },
      gpt_image: { has_api_key: false },
    });
    assert.equal(
      panelMod.isBackendConfigured(cfgWithMoss, panelMod.EMPTY_SECRETS, 'moss_image'),
      true,
    );
    assert.equal(
      panelMod.isBackendConfigured(
        cfgWithMoss,
        { ...panelMod.EMPTY_SECRETS, clearMossKey: true },
        'moss_image',
      ),
      false,
    );

    // 3) P1-01: Origin normalization & Starbridge trusted HTTPS route equivalence vs cross-origin / HTTP downgrade
    assert.equal(
      panelMod.isSameOrTrustedMossOrigin(
        'https://api.starbridge.zone',
        'https://aiapi.starbridge.zone/v1',
      ),
      true,
    );
    assert.equal(
      panelMod.isSameOrTrustedMossOrigin(
        'https://aiapi.starbridge.zone',
        'https://ai-api.starbridge.zone',
      ),
      true,
    );
    assert.equal(
      panelMod.isSameOrTrustedMossOrigin(
        'https://api.starbridge.zone',
        'http://api.starbridge.zone',
      ),
      false,
    );
    assert.equal(
      panelMod.isSameOrTrustedMossOrigin(
        'https://api.starbridge.zone',
        'https://mirror.example.com',
      ),
      false,
    );
    assert.equal(
      panelMod.isMossCrossOriginKeyRequired({
        savedBaseUrl: 'https://api.starbridge.zone',
        draftBaseUrl: 'https://mirror.example.com',
        hasApiKey: true,
        apiKeyDraft: '',
        clearApiKey: false,
      }),
      true,
    );
    assert.equal(
      panelMod.isMossCrossOriginKeyRequired({
        savedBaseUrl: 'https://api.starbridge.zone',
        draftBaseUrl: 'https://mirror.example.com',
        hasApiKey: true,
        apiKeyDraft: 'fixture-moss-token-new',
        clearApiKey: false,
      }),
      false,
    );
    assert.equal(
      panelMod.isMossCrossOriginKeyRequired({
        savedBaseUrl: 'https://api.starbridge.zone',
        draftBaseUrl: 'https://aiapi.starbridge.zone',
        hasApiKey: true,
        apiKeyDraft: '',
        clearApiKey: false,
      }),
      false,
    );

    // 4) P1-05: Safe LoRA reconciliation — never silently overwrites drifted slot identity;
    //    auto-remaps unique name+kind match (including swaps); defers catalog_version until conflicts clear
    const driftedCatalog = makeCatalog([
      {
        slot: 1,
        name: '风格渲染 · 全新模型 X', // slot 1 changed identity!
        available: true,
        default_strength: 0.7,
        scope: 'public',
        kind: 'standard',
      },
      {
        slot: 12,
        name: '风格渲染 · 水彩旧名', // moved from slot 2 -> slot 12 uniquely
        available: true,
        default_strength: 0.65,
        scope: 'hidden',
        kind: 'standard',
      },
      {
        slot: 85,
        name: 'Moss-Image-Edit · 人物一致性二次元 v2',
        available: true,
        default_strength: 1,
        scope: 'public',
        kind: 'edit',
        edit_format: 'ai-toolkit',
        max_references: 1,
      },
    ]);

    const driftedSelected: MossLoraSelection[] = [
      { slot: 1, strength: 0.8, name: '风格渲染 · 2.5D 旧模型', kind: 'standard', scope: 'public' },
      { slot: 2, strength: 0.55, name: '风格渲染 · 水彩旧名', kind: 'standard', scope: 'public' },
      { slot: 85, strength: 1, name: 'Moss-Image-Edit · 人物一致性二次元 v2', kind: 'edit', scope: 'public' },
    ];
    const reconDrifted = panelMod.reconcileMossLorasWithCatalog(driftedSelected, driftedCatalog);
    // Slot 1 MUST NOT be overwritten with '全新模型 X'
    assert.equal(reconDrifted.loras[0].slot, 1);
    assert.equal(reconDrifted.loras[0].name, '风格渲染 · 2.5D 旧模型');
    // Slot 2 uniquely remapped to slot 12 by name + kind, keeping user strength 0.55
    assert.equal(reconDrifted.loras[1].slot, 12);
    assert.equal(reconDrifted.loras[1].strength, 0.55);
    assert.equal(reconDrifted.loras[1].scope, 'hidden');
    // Slot 85 exact hit updated with edit_format & max_references
    assert.equal(reconDrifted.loras[2].edit_format, 'ai-toolkit');
    assert.equal(reconDrifted.loras[2].max_references, 1);
    assert.equal(reconDrifted.autoRemappedCount, 1);
    assert.deepEqual(reconDrifted.unresolvedSlots, [1]);
    assert.equal(reconDrifted.canCommitCatalogVersion, false);

    // Swap test: slot 1 <-> slot 2 swapped cleanly without collision
    const swapCatalog = makeCatalog([
      { slot: 1, name: '画师 · B', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
      { slot: 2, name: '画师 · A', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
    ]);
    const swapRecon = panelMod.reconcileMossLorasWithCatalog(
      [
        { slot: 1, strength: 0.5, name: '画师 · A', kind: 'standard', scope: 'public' },
        { slot: 2, strength: 0.7, name: '画师 · B', kind: 'standard', scope: 'public' },
      ],
      swapCatalog,
    );
    assert.equal(swapRecon.autoRemappedCount, 2);
    assert.deepEqual(swapRecon.unresolvedSlots, []);
    assert.equal(swapRecon.canCommitCatalogVersion, true);
    assert.equal(swapRecon.loras[0].slot, 2);
    assert.equal(swapRecon.loras[1].slot, 1);

    // Ambiguous duplicate name, kind drift, remap-target collision, and legacy unnamed slot rules
    const edgeCatalog = makeCatalog([
      { slot: 3, name: '画师 · 重名风格', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
      { slot: 4, name: '画师 · 重名风格', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
      { slot: 5, name: '同名改类型', available: true, default_strength: 1, scope: 'public', kind: 'edit' },
      { slot: 6, name: '无历史名命中项', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
      { slot: 7, name: '待迁移但被占用', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
    ]);
    const edgeRecon = panelMod.reconcileMossLorasWithCatalog(
      [
        { slot: 10, strength: 0.6, name: '画师 · 重名风格', kind: 'standard' }, // 2 candidates -> unresolved
        { slot: 5, strength: 0.6, name: '同名改类型', kind: 'standard' }, // kind changed standard -> edit -> unresolved
        { slot: 6, strength: 0.5, kind: 'standard' }, // unnamed + matching kind -> resolved
        { slot: 8, strength: 0.6, name: '待迁移但被占用', kind: 'standard' }, // wants slot 7, but slot 7 is held by unresolved item
        { slot: 7, strength: 0.6, name: '已下架占位项', kind: 'standard' }, // unresolved -> holds slot 7
      ],
      edgeCatalog,
    );
    assert.equal(edgeRecon.autoRemappedCount, 0);
    assert.deepEqual(edgeRecon.unresolvedSlots, [10, 5, 8, 7]);
    assert.equal(edgeRecon.canCommitCatalogVersion, false);
    assert.equal(edgeRecon.loras[2].name, '无历史名命中项');
    assert.equal(edgeRecon.loras[1].kind, 'standard'); // never overwritten to 'edit'
    assert.equal(new Set(edgeRecon.loras.map((l) => l.slot)).size, 5); // zero duplicate slots

    // Accepting drifted slot explicitly updates metadata + default strength AND commits catalog_version
    const cfgBeforeAccept = makeMossConfig({
      lora_catalog_version: 'ver-old-001',
      loras: reconDrifted.loras,
    });
    const cfgAfterAccept = panelMod.acceptDriftedMossLora(
      cfgBeforeAccept,
      1,
      driftedCatalog.items[0],
      driftedCatalog,
    );
    assert.equal(cfgAfterAccept.loras[0].name, '风格渲染 · 全新模型 X');
    assert.equal(cfgAfterAccept.loras[0].strength, 0.7);
    assert.equal(cfgAfterAccept.lora_catalog_version, 'ver-next-002');

    // Removing the conflicted slot via loras patch also commits catalog_version automatically
    const cfgAfterRemove = panelMod.applyMossLorasPatchWithCatalogSync(
      cfgBeforeAccept,
      cfgBeforeAccept.loras.filter((l) => l.slot !== 1),
      driftedCatalog,
    );
    assert.equal(cfgAfterRemove.lora_catalog_version, 'ver-next-002');

    // Codex P1-05 regression: collision -> remove blocker -> atomic remap + commit catalog_version -> save payload
    // v1: #1=A, #2=B  ==>  v2: #1=C, #2=A
    const v2CollisionCatalog = makeCatalog(
      [
        { slot: 1, name: '风格渲染 · C', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
        { slot: 2, name: '风格渲染 · A', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
      ],
      { catalog_version: 'v2' },
    );
    const v1Selected: MossLoraSelection[] = [
      { slot: 1, strength: 0.75, name: '风格渲染 · A', kind: 'standard', scope: 'public' },
      { slot: 2, strength: 0.5, name: '风格渲染 · B', kind: 'standard', scope: 'public' },
    ];
    const initialBlocked = panelMod.reconcileMossLorasWithCatalog(v1Selected, v2CollisionCatalog);
    assert.equal(initialBlocked.autoRemappedCount, 0);
    assert.deepEqual(initialBlocked.unresolvedSlots, [1, 2]);
    assert.equal(initialBlocked.canCommitCatalogVersion, false);

    // Removing blocker B (#2) MUST atomically remap A (#1 -> #2) AND commit 'v2' together
    const cfgBlocked = makeMossConfig({
      lora_catalog_version: 'v1',
      loras: initialBlocked.loras,
    });
    const cfgAfterRemovingB = panelMod.applyMossLorasPatchWithCatalogSync(
      cfgBlocked,
      cfgBlocked.loras.filter((l) => l.slot !== 2),
      v2CollisionCatalog,
    );
    assert.equal(cfgAfterRemovingB.lora_catalog_version, 'v2');
    assert.equal(cfgAfterRemovingB.loras.length, 1);
    assert.equal(cfgAfterRemovingB.loras[0].slot, 2);
    assert.equal(cfgAfterRemovingB.loras[0].name, '风格渲染 · A');
    assert.equal(cfgAfterRemovingB.loras[0].strength, 0.75);
    assert.equal(
      panelMod.validateMossConfigBeforeSave(cfgAfterRemovingB, { catalog: v2CollisionCatalog }),
      null,
    );
    const payloadAfterRemovingB = panelMod.buildImageGenUpdatePayload(
      normalizeImageGenConfig({ active_backend: 'moss_image', moss_image: cfgAfterRemovingB }),
      panelMod.EMPTY_SECRETS,
    );
    const payloadLoras = (payloadAfterRemovingB.moss_image as { loras: MossLoraSelection[] }).loras;
    assert.equal(payloadLoras.length, 1);
    assert.equal(payloadLoras[0].slot, 2);
    assert.equal(
      (payloadAfterRemovingB.moss_image as { lora_catalog_version: string }).lora_catalog_version,
      'v2',
    );

    // Unapplied pending remap (autoRemappedCount > 0) MUST be blocked by validateMossConfigBeforeSave
    const unappliedRemapCfg = makeMossConfig({
      lora_catalog_version: 'v1',
      loras: [{ slot: 1, strength: 0.75, name: '风格渲染 · A', kind: 'standard', scope: 'public' }],
    });
    const unappliedRemapErr = panelMod.validateMossConfigBeforeSave(unappliedRemapCfg, {
      catalog: v2CollisionCatalog,
    });
    assert.ok(unappliedRemapErr && unappliedRemapErr.includes('槽号'));

    // acceptDriftedMossLora also atomically remaps newly-unblocked slots alongside accepting a drifted slot
    const v3CascadeCatalog = makeCatalog(
      [
        { slot: 1, name: '风格渲染 · C', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
        { slot: 2, name: '风格渲染 · D', available: true, default_strength: 0.7, scope: 'public', kind: 'standard' },
        { slot: 3, name: '风格渲染 · A', available: true, default_strength: 0.6, scope: 'public', kind: 'standard' },
      ],
      { catalog_version: 'v3' },
    );
    const cfgBeforeCascadeAccept = makeMossConfig({
      lora_catalog_version: 'v1',
      loras: [
        { slot: 1, strength: 0.8, name: '风格渲染 · A', kind: 'standard', scope: 'public' },
        { slot: 2, strength: 0.5, name: '风格渲染 · B', kind: 'standard', scope: 'public' },
      ],
    });
    const cfgAfterCascadeAccept = panelMod.acceptDriftedMossLora(
      cfgBeforeCascadeAccept,
      2,
      v3CascadeCatalog.items[1],
      v3CascadeCatalog,
    );
    assert.equal(cfgAfterCascadeAccept.lora_catalog_version, 'v3');
    assert.deepEqual(
      cfgAfterCascadeAccept.loras.map((l) => ({ slot: l.slot, name: l.name })),
      [
        { slot: 3, name: '风格渲染 · A' },
        { slot: 2, name: '风格渲染 · D' },
      ],
    );

    // Endpoint/model/group change invalidates stale catalog; quality/size does not
    const baseCfg = makeMossConfig({ base_url: 'https://api.starbridge.zone', model: 'moss-image', group: 'MOSS' });
    assert.equal(panelMod.shouldInvalidateMossCatalogOnPatch(baseCfg, { base_url: 'https://aiapi.starbridge.zone' }), true);
    assert.equal(panelMod.shouldInvalidateMossCatalogOnPatch(baseCfg, { model: 'moss-image-v2' }), true);
    assert.equal(panelMod.shouldInvalidateMossCatalogOnPatch(baseCfg, { group: '自部署' }), true);
    assert.equal(panelMod.shouldInvalidateMossCatalogOnPatch(baseCfg, { quality: 'high', size: '1024x1536' }), false);

    // 5) validateMossConfigBeforeSave enforces P1-01, P1-05, P2-01, size, budget, and LoRA rules
    assert.equal(panelMod.validateMossConfigBeforeSave(makeMossConfig()), null);
    assert.equal(
      panelMod.validateMossConfigBeforeSave(makeMossConfig({ size: '3840x2160', quality: 'max' })),
      null,
    );

    const crossOriginErr = panelMod.validateMossConfigBeforeSave(makeMossConfig(), {
      crossOriginNeedsKey: true,
    });
    assert.ok(crossOriginErr && crossOriginErr.includes('API Key'));

    const customSizeErr = panelMod.validateMossConfigBeforeSave(makeMossConfig(), {
      customSizeError: '宽度和高度均须为 16 的倍数',
    });
    assert.ok(customSizeErr && customSizeErr.includes('16'));

    const driftedSaveErr = panelMod.validateMossConfigBeforeSave(cfgBeforeAccept, {
      catalog: driftedCatalog,
    });
    assert.ok(driftedSaveErr && driftedSaveErr.includes('#1') && driftedSaveErr.includes('确认替换或移除'));

    assert.equal(
      panelMod.validateMossConfigBeforeSave(cfgAfterAccept, { catalog: driftedCatalog }),
      null,
    );

    const badAlignErr = panelMod.validateMossConfigBeforeSave(makeMossConfig({ size: '770x1024' }));
    assert.ok(badAlignErr && badAlignErr.includes('16'));

    const badPixelsErr = panelMod.validateMossConfigBeforeSave(
      makeMossConfig({ size: '4096x4096' }),
    );
    assert.ok(badPixelsErr && badPixelsErr.includes('3840'));

    const overBudgetErr = panelMod.validateMossConfigBeforeSave(
      makeMossConfig({ quality: 'medium', steps: 15 }),
    );
    assert.ok(overBudgetErr && overBudgetErr.includes('算力超限') && overBudgetErr.includes('high'));

    const badEditWeightErr = panelMod.validateMossConfigBeforeSave(
      makeMossConfig({
        loras: [{ slot: 85, strength: -0.5, kind: 'edit', name: '编辑' }],
      }),
    );
    assert.ok(badEditWeightErr && badEditWeightErr.includes('#85'));

    // 6) buildImageGenUpdatePayload serializes full moss_image patch + fixture key/clear_api_key + cleaned post
    //    AND preserves all NAI artist slots / sampling parameters intact when saving moss_image
    const fullDraft = normalizeImageGenConfig({
      enabled: true,
      active_backend: 'moss_image',
      request_timeout: 900,
      artist_preset: 'custom',
      custom_artist: 'artist:retained_custom_style',
      enable_artist_slots: true,
      active_artist_slot: 'slot_keep_1',
      artist_slots: [
        {
          id: 'slot_keep_1',
          name: ' 保留画风槽位 ',
          model: ' nai-diffusion-4-5-full ',
          artists: 'artist:alpha, best quality',
        },
      ],
      negative_prompt: 'lowres, bad anatomy, keep_nai_negative',
      resolution: 'portrait_large',
      steps: 28,
      scale: 5.5,
      cfg_rescale: 0.15,
      sampler: 'k_euler_ancestral',
      noise_schedule: 'karras',
      seed: 7788,
      moss_image: {
        base_url: ' https://aiapi.starbridge.zone ',
        model: 'moss-image',
        group: ' MOSS ',
        size: '1024x1536',
        quality: 'high',
        quality_preset: 'default',
        negative_preset: 'default',
        negative_prompt: '  keep leading spaces  ',
        seed: 42,
        steps: 25,
        cfg: 2.5,
        shift: 5,
        sampler: 'res_multistep',
        scheduler: 'beta57',
        detail_amount: 0.12,
        post: { bloom: 0.25, grain: 0 },
        edit_strength: 1.0,
        auto_high_on_edit: true,
        enable_char_reference: true,
        enable_user_char_reference: true,
        loras: [{ slot: 1, strength: 0.6, name: '2.5D', kind: 'standard', scope: 'public' }],
        lora_catalog_version: ' e1-ver ',
        proxy_url: ' socks5h://127.0.0.1:1080 ',
      },
    });

    const payloadWithKey = panelMod.buildImageGenUpdatePayload(fullDraft, {
      ...panelMod.EMPTY_SECRETS,
      mossKey: ' fixture-moss-token-demo ',
    });
    const mossPatch = payloadWithKey.moss_image as Record<string, unknown>;
    assert.equal(payloadWithKey.active_backend, 'moss_image');
    assert.equal(payloadWithKey.request_timeout, 900);
    assert.equal(mossPatch.base_url, 'https://aiapi.starbridge.zone');
    assert.equal(mossPatch.api_key, 'fixture-moss-token-demo');
    assert.equal('clear_api_key' in mossPatch, false);
    assert.equal(mossPatch.group, 'MOSS');
    assert.equal(mossPatch.negative_prompt, '  keep leading spaces  ');
    assert.deepEqual(mossPatch.post, { bloom: 0.25 });
    assert.equal(mossPatch.lora_catalog_version, 'e1-ver');
    assert.equal(mossPatch.proxy_url, 'socks5h://127.0.0.1:1080');
    assert.equal(Array.isArray(mossPatch.loras), true);

    // NAI fields remain completely intact when saving under moss_image
    assert.equal(payloadWithKey.artist_preset, 'custom');
    assert.equal(payloadWithKey.custom_artist, 'artist:retained_custom_style');
    assert.equal(payloadWithKey.enable_artist_slots, true);
    assert.equal(payloadWithKey.active_artist_slot, 'slot_keep_1');
    assert.deepEqual(payloadWithKey.artist_slots, [
      {
        id: 'slot_keep_1',
        name: '保留画风槽位',
        model: 'nai-diffusion-4-5-full',
        artists: 'artist:alpha, best quality',
      },
    ]);
    assert.equal(payloadWithKey.negative_prompt, 'lowres, bad anatomy, keep_nai_negative');
    assert.equal(payloadWithKey.resolution, 'portrait_large');
    assert.equal(payloadWithKey.steps, 28);
    assert.equal(payloadWithKey.scale, 5.5);
    assert.equal(payloadWithKey.cfg_rescale, 0.15);
    assert.equal(payloadWithKey.sampler, 'k_euler_ancestral');
    assert.equal(payloadWithKey.noise_schedule, 'karras');
    assert.equal(payloadWithKey.seed, 7788);

    const payloadWithClear = panelMod.buildImageGenUpdatePayload(fullDraft, {
      ...panelMod.EMPTY_SECRETS,
      clearMossKey: true,
    });
    const mossClearPatch = payloadWithClear.moss_image as Record<string, unknown>;
    assert.equal(mossClearPatch.clear_api_key, true);
    assert.equal('api_key' in mossClearPatch, false);

    // 7) SSR smoke test for ImageGenSettingsPanel + DisclosureSection mobile overflow guard
    const ssrHtml = renderToStaticMarkup(
      React.createElement(
        routerMod.MemoryRouter,
        null,
        React.createElement(panelMod.ImageGenSettingsPanel, { characters: [] }),
      ),
    );
    assert.ok(ssrHtml.includes('正在加载生图引擎配置'));

    const disclosureMod = (await server.ssrLoadModule(
      '/src/components/ui/DisclosureSection.tsx',
    )) as {
      DisclosureSection: React.ComponentType<{
        title: string;
        description?: string;
        summary?: React.ReactNode;
        badge?: React.ReactNode;
        testId?: string;
        children?: React.ReactNode;
      }>;
    };
    const longBadgeText =
      '超长状态徽章文本用于验证390px移动端自动换行且绝不撑爆容器遮挡右侧折叠箭头按钮';
    const disclosureHtml = renderToStaticMarkup(
      React.createElement(
        disclosureMod.DisclosureSection,
        {
          testId: 'test-overflow-disclosure',
          title: '高级采样参数与超长无空格标题验证MobileOverflowGuard',
          description: '验证移动端标题与徽章不会越界',
          summary: '28 步 · CFG 5.5 · k_euler_ancestral',
          badge: React.createElement(
            'span',
            {
              'data-testid': 'test-long-badge-inner',
              className: 'whitespace-nowrap rounded-full px-2 py-0.5 text-[10px]',
            },
            longBadgeText,
          ),
        },
        React.createElement('div', null, 'inner body'),
      ),
    );

    const summaryTagMatch = disclosureHtml.match(
      /<summary[^>]*data-testid="test-overflow-disclosure-summary"[^>]*>/,
    );
    assert.ok(summaryTagMatch, 'DisclosureSection must render summary with testId');
    assert.equal(
      summaryTagMatch[0].includes('overflow-hidden'),
      false,
      'DisclosureSection <summary> must not use overflow-hidden (preserves focus-visible outline)',
    );

    const badgeWrapperMatch = disclosureHtml.match(
      /<span class="([^"]*)"><span data-testid="test-long-badge-inner"/,
    );
    assert.ok(badgeWrapperMatch, 'DisclosureSection must wrap badge in a flex-safe span');
    const badgeWrapperClass = badgeWrapperMatch[1];
    assert.equal(
      badgeWrapperClass.includes('shrink-0'),
      false,
      'DisclosureSection badge wrapper must not include shrink-0',
    );
    assert.ok(badgeWrapperClass.includes('max-w-full'));
    assert.ok(badgeWrapperClass.includes('min-w-0'));
    assert.ok(badgeWrapperClass.includes('[&amp;&gt;*]:max-w-full') || badgeWrapperClass.includes('[&>*]:max-w-full'));
    assert.ok(
      badgeWrapperClass.includes('[&amp;&gt;*]:whitespace-normal') ||
        badgeWrapperClass.includes('[&>*]:whitespace-normal'),
    );
    assert.ok(
      badgeWrapperClass.includes('[&amp;&gt;*]:break-words') ||
        badgeWrapperClass.includes('[&>*]:break-words'),
    );

    const titleMatch = disclosureHtml.match(
      /<span class="([^"]*)">高级采样参数与超长无空格标题验证MobileOverflowGuard<\/span>/,
    );
    assert.ok(titleMatch && titleMatch[1].includes('break-words'));
    assert.ok(disclosureHtml.includes(longBadgeText));
    assert.ok(
      disclosureHtml.includes('w-6 h-6') && disclosureHtml.includes('shrink-0'),
      'Chevron button must retain fixed w-6 h-6 shrink-0 geometry',
    );

    // 8) Static wiring & theme-token verification on ImageGenSettingsPanel.tsx + DisclosureSection.tsx
    const panelSrc = fs.readFileSync(
      path.join(FRONTEND_ROOT, 'src', 'components', 'ImageGenSettingsPanel.tsx'),
      'utf8',
    );
    const disclosureSrc = fs.readFileSync(
      path.join(FRONTEND_ROOT, 'src', 'components', 'ui', 'DisclosureSection.tsx'),
      'utf8',
    );
    assert.ok(panelSrc.includes('四套渠道密钥与参数独立保存'));
    assert.ok(panelSrc.includes("editingBackend === 'moss_image'"));
    assert.ok(panelSrc.includes('<MossImageSettingsSection'));
    assert.ok(panelSrc.includes('onCustomSizeErrorChange={setMossCustomSizeError}'));
    assert.ok(panelSrc.includes('onAcceptDriftedLora={handleAcceptDriftedLora}'));
    assert.ok(panelSrc.includes('crossOriginNeedsKey={mossCrossOriginNeedsKey}'));
    assert.ok(panelSrc.includes('max={900}'));
    assert.ok(panelSrc.includes('imggen-backend-${b.id}'));

    // Removed overflow hint badges and redundant context flags must stay absent
    assert.equal(panelSrc.includes('当前为 MOSS Image（MOSS 参数请在上方渠道卡片配置）'), false);
    assert.equal(panelSrc.includes('当前为 GPT Image'), false);
    assert.equal(panelSrc.includes('imggen-artist-moss-hint-badge'), false);
    assert.equal(panelSrc.includes('imggen-sampling-moss-hint-badge'), false);
    assert.equal(panelSrc.includes('isMossContext'), false);
    assert.equal(panelSrc.includes('isGptOnlyContext'), false);

    // Card ② NAI gating, dynamic header copy, and active artist chip
    assert.ok(panelSrc.includes('const isEditingNaiBackend = isNaiImageGenBackend(editingBackend);'));
    assert.ok(panelSrc.includes('② NAI 画风参数与全局保存'));
    assert.ok(panelSrc.includes('② 引擎维护与全局保存'));
    assert.ok(
      panelSrc.includes(
        'NAI 画风槽位、采样细项与缓存维护已按需折叠，全部渠道参数始终参与统一保存',
      ),
    );
    assert.ok(
      panelSrc.includes(
        '${editingBackendMeta.label} 可调参数均在上方渠道配置中管理；此处配置全局超时、缓存并统一保存',
      ),
    );
    assert.match(
      panelSrc,
      /\{isEditingNaiBackend && draft\.enable_artist_slots && activeSlotObj && \(\s*<span\s+data-testid="imggen-active-artist-chip"\s+className="[^"]*max-w-full[^"]*"/,
      'Active artist chip must be gated by isEditingNaiBackend and include max-w-full overflow guard',
    );

    // Both NAI disclosures must live strictly inside the {isEditingNaiBackend && (...)} block,
    // while maintenance disclosure remains outside and always visible across all 4 channels
    const naiGateIdx = panelSrc.indexOf('{isEditingNaiBackend && (');
    const artistDiscIdx = panelSrc.indexOf('testId="imggen-artist-slots-disclosure"');
    const samplingDiscIdx = panelSrc.indexOf('testId="imggen-sampling-advanced-disclosure"');
    const maintenanceDiscIdx = panelSrc.indexOf('testId="imggen-maintenance-disclosure"');
    assert.ok(naiGateIdx > 0, 'Missing {isEditingNaiBackend && ( gate around NAI disclosures');
    assert.ok(artistDiscIdx > naiGateIdx, 'Artist slots disclosure must be inside isEditingNaiBackend gate');
    assert.ok(
      samplingDiscIdx > artistDiscIdx,
      'Sampling advanced disclosure must be inside isEditingNaiBackend gate',
    );
    const betweenSamplingAndMaintenance = panelSrc.slice(samplingDiscIdx, maintenanceDiscIdx);
    assert.match(
      betweenSamplingAndMaintenance,
      /<\/>\s*\)\}/,
      'isEditingNaiBackend gate must close before imggen-maintenance-disclosure',
    );
    const naiGateBody = panelSrc.slice(naiGateIdx, maintenanceDiscIdx);
    assert.equal(
      /\bbadge\s*=/.test(naiGateBody),
      false,
      'NAI disclosures inside Card ② must not pass badge prop',
    );
    assert.ok(maintenanceDiscIdx > samplingDiscIdx);

    // Edge guard: saving with invalid NAI artist slots from a non-NAI tab switches back to NAI & expands slots
    assert.ok(
      panelSrc.includes(
        "setEditingBackend(draft.active_backend === 'nai_native' ? 'nai_native' : 'sta1n')",
      ),
      'handleSave must switch back to an NAI backend when artist slot validation fails on non-NAI tab',
    );

    // Unconditional MOSS save gate regardless of active_backend / editingBackend tab
    assert.match(
      panelSrc,
      /const handleSave = async \(\) => \{\s*const mossErr = validateMossConfigBeforeSave\(/,
      'handleSave must invoke validateMossConfigBeforeSave unconditionally across all tabs',
    );
    // Unconfigured/default moss_image on sta1n tab passes validation cleanly
    const defaultSta1nCfg = normalizeImageGenConfig({ active_backend: 'sta1n' });
    assert.equal(panelMod.validateMossConfigBeforeSave(defaultSta1nCfg.moss_image), null);
    // Even on sta1n tab, unresolved MOSS catalog conflict still blocks save
    assert.ok(
      panelMod.validateMossConfigBeforeSave(cfgBlocked, { catalog: v2CollisionCatalog }),
      'Unresolved MOSS conflicts must block save even when sta1n is active/editing',
    );

    const worldThemesCss = fs.readFileSync(
      path.join(FRONTEND_ROOT, 'src', 'styles', 'world-themes.css'),
      'utf8',
    );
    const tokenRe =
      /(?:[a-z0-9-]+:)*(?:(?:bg|text|border|ring|outline|divide|from|via|to|accent)-\[#[0-9A-Fa-f]{3,8}\](?:\/\d+)?|(?:bg|ring)-white(?:\/\d+)?)/g;
    for (const [fileLabel, src] of [
      ['ImageGenSettingsPanel.tsx', panelSrc],
      ['DisclosureSection.tsx', disclosureSrc],
    ] as const) {
      const usedTokens = new Set(Array.from(src.matchAll(tokenRe), (m) => m[0]));
      const unmapped = Array.from(usedTokens).filter(
        (token) => !worldThemesCss.includes(`[class~="${token}"]`),
      );
      assert.deepEqual(
        unmapped,
        [],
        `${fileLabel} uses unmapped dark-theme color tokens: ${unmapped.join(', ')}`,
      );
    }
  } finally {
    await server.close();
  }
});
