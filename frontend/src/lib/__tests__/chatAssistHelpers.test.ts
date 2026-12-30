import assert from 'node:assert/strict';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import {
  CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH,
  CHAT_ASSIST_PROMPT_PRESETS,
  DEFAULT_CHAT_ASSIST_PRESET,
  getChatAssistPresetMeta,
  normalizeChatAssistPreset,
} from '../chatAssistPresets.ts';
import type {
  ChatAssistPromptPreset,
  ChatAssistRequest,
  ChatAssistResponse,
  SystemConfig,
  WorldSummary,
} from '../types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '../../..');

function createFrontendViteServer() {
  return createServer({
    root: FRONTEND_ROOT,
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true, include: [] },
    server: { middlewareMode: true, hmr: false },
  });
}

function makeWorld(id: string, name: string): WorldSummary {
  return {
    id,
    name,
    badge_char: name[0] ?? '潮',
    subtitle: '',
    genre_style: 'slice_of_life',
    theme_key: 'warm_paper',
    visual_style_prompt: '',
    default_spawn_room_id: 'home_living',
    user_bedroom_room_id: 'home_bedroom',
    home_place_id: 'home',
    is_builtin: false,
    is_active: true,
  };
}

test('CHAT_ASSIST_PROMPT_PRESETS defines all 5 presets completely with expected order, copy, and limits', () => {
  assert.equal(DEFAULT_CHAT_ASSIST_PRESET, 'auto');
  assert.equal(CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH, 2000);

  const expectedIds: ChatAssistPromptPreset[] = [
    'auto',
    'immersive_rp',
    'casual_daily',
    'concise_short',
    'custom',
  ];
  assert.deepEqual(
    CHAT_ASSIST_PROMPT_PRESETS.map((p) => p.id),
    expectedIds,
  );

  assert.equal(CHAT_ASSIST_PROMPT_PRESETS[0].label, '自动适配当面/手机（推荐）');
  assert.equal(CHAT_ASSIST_PROMPT_PRESETS[1].label, '沉浸 RP 细腻扩写');
  assert.equal(CHAT_ASSIST_PROMPT_PRESETS[2].label, '轻松日常口语');
  assert.equal(CHAT_ASSIST_PROMPT_PRESETS[3].label, '极简短句防词穷');
  assert.equal(CHAT_ASSIST_PROMPT_PRESETS[4].label, '自定义扩写提示词');

  for (const preset of CHAT_ASSIST_PROMPT_PRESETS) {
    assert.ok(preset.label.trim().length > 0, `preset ${preset.id} must have non-empty label`);
    assert.ok(
      preset.shortLabel.trim().length > 0,
      `preset ${preset.id} must have non-empty shortLabel`,
    );
    assert.ok(
      preset.description.trim().length > 0,
      `preset ${preset.id} must have non-empty description`,
    );
    if (preset.id === 'custom') {
      assert.equal(preset.templatePrompt, '');
    } else {
      assert.ok(
        preset.templatePrompt.trim().length > 0,
        `built-in preset ${preset.id} must provide a non-empty templatePrompt`,
      );
      assert.ok(
        preset.templatePrompt.length <= CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH,
        `built-in preset ${preset.id} templatePrompt must fit within max length`,
      );
    }
  }
});

test('normalizeChatAssistPreset and getChatAssistPresetMeta handle valid, noisy, and invalid inputs safely', () => {
  for (const id of ['auto', 'immersive_rp', 'casual_daily', 'concise_short', 'custom'] as const) {
    assert.equal(normalizeChatAssistPreset(id), id);
    assert.equal(normalizeChatAssistPreset(`  ${id.toUpperCase()}  `), id);
    const meta = getChatAssistPresetMeta(id);
    assert.equal(meta.id, id);
  }

  for (const bad of ['', '   ', 'unknown_preset', 'rp', null, undefined, 0, 42, true, {}, []]) {
    assert.equal(
      normalizeChatAssistPreset(bad),
      'auto',
      `expected invalid input ${String(bad)} to normalize to 'auto'`,
    );
    assert.equal(getChatAssistPresetMeta(bad).id, 'auto');
  }
});

test('normalizeSystemConfig normalizes chat_assist_prompt_preset and preserves chat_assist_custom_prompt verbatim', async () => {
  const server = await createFrontendViteServer();
  try {
    const apiMod = (await server.ssrLoadModule('/src/lib/api.ts')) as {
      normalizeSystemConfig: (raw: Record<string, unknown>) => SystemConfig;
    };

    // 1) Defaults when omitted
    const defaultsCfg = apiMod.normalizeSystemConfig({});
    assert.equal(defaultsCfg.chat_assist_prompt_preset, 'auto');
    assert.equal(defaultsCfg.chat_assist_custom_prompt, '');

    // 2) Invalid preset and non-string custom prompt fall back cleanly
    const fallbackCfg = apiMod.normalizeSystemConfig({
      chat_assist_prompt_preset: 'nonexistent',
      chat_assist_custom_prompt: 12345,
    });
    assert.equal(fallbackCfg.chat_assist_prompt_preset, 'auto');
    assert.equal(fallbackCfg.chat_assist_custom_prompt, '');

    // 3) Verbatim preservation of leading/trailing spaces, tabs, and newlines (NEVER trimmed!)
    const rawCustomPrompt = '  第一行规则：\n\t- 保留口语停顿  \n\n结尾空行与空格   ';
    const customCfg = apiMod.normalizeSystemConfig({
      config: {
        chat_assist_prompt_preset: 'custom',
        chat_assist_custom_prompt: rawCustomPrompt,
      },
    });
    assert.equal(customCfg.chat_assist_prompt_preset, 'custom');
    assert.equal(customCfg.chat_assist_custom_prompt, rawCustomPrompt);

    // 4) Built-in preset normalization with surrounding whitespace/case
    const noisyPresetCfg = apiMod.normalizeSystemConfig({
      chat_assist_prompt_preset: '  Casual_Daily ',
      chat_assist_custom_prompt: '   ',
    });
    assert.equal(noisyPresetCfg.chat_assist_prompt_preset, 'casual_daily');
    assert.equal(noisyPresetCfg.chat_assist_custom_prompt, '   ');
  } finally {
    await server.close();
  }
});

test('api.chatAssist sends POST /api/chat/assist with payload and forwards AbortSignal cleanly', async () => {
  const server = await createFrontendViteServer();
  const originalFetch = globalThis.fetch;

  try {
    const apiMod = (await server.ssrLoadModule('/src/lib/api.ts')) as {
      ApiError: new (status: number, code: string, message: string, detail?: unknown) => Error & {
        status: number;
        code: string;
      };
      api: {
        chatAssist: (payload: ChatAssistRequest, signal?: AbortSignal) => Promise<ChatAssistResponse>;
      };
    };

    // 1) Normal POST request with full payload and verbatim response text
    const capturedCalls: Array<{ url: string; init?: RequestInit }> = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedCalls.push({ url: String(input), init });
      return new Response(
        JSON.stringify({
          text: '  嗯，那我们现在就过去看看吧。  ',
          mode: 'expand',
          preset: 'immersive_rp',
          purpose: 'chat_assist',
          model: 'gpt-4o-mini',
        }),
        {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        },
      );
    }) as typeof fetch;

    const reqPayload: ChatAssistRequest = {
      room_key: 'room:home_living',
      draft: '走吧去看看',
      reply_to_message_id: 42,
      preset_override: 'immersive_rp',
    };
    const res = await apiMod.api.chatAssist(reqPayload);
    assert.equal(capturedCalls.length, 1);
    assert.equal(capturedCalls[0].url, '/api/chat/assist');
    assert.equal(capturedCalls[0].init?.method, 'POST');
    assert.equal(capturedCalls[0].init?.credentials, 'include');
    const sentHeaders = new Headers(capturedCalls[0].init?.headers);
    assert.equal(sentHeaders.get('content-type'), 'application/json');
    assert.deepEqual(JSON.parse(String(capturedCalls[0].init?.body)), reqPayload);
    assert.deepEqual(res, {
      text: '  嗯，那我们现在就过去看看吧。  ',
      mode: 'expand',
      preset: 'immersive_rp',
      purpose: 'chat_assist',
      model: 'gpt-4o-mini',
    });

    // 2) AbortSignal propagation: caller abort cancels underlying fetch signal and re-throws AbortError (not NETWORK_ERROR)
    let observedFetchSignal: AbortSignal | undefined;
    globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) => {
      observedFetchSignal = init?.signal ?? undefined;
      return new Promise<Response>((_resolve, reject) => {
        if (observedFetchSignal?.aborted) {
          reject(new DOMException('The operation was aborted.', 'AbortError'));
          return;
        }
        observedFetchSignal?.addEventListener(
          'abort',
          () => {
            reject(new DOMException('The operation was aborted.', 'AbortError'));
          },
          { once: true },
        );
      });
    }) as typeof fetch;

    const controller = new AbortController();
    const pending = apiMod.api.chatAssist({ room_key: 'phone:dm:char_a' }, controller.signal);
    assert.ok(observedFetchSignal, 'fetch must receive an AbortSignal');
    assert.equal(observedFetchSignal.aborted, false);
    controller.abort();
    assert.equal(observedFetchSignal.aborted, true);

    await assert.rejects(
      pending,
      (err: unknown) =>
        err instanceof DOMException &&
        err.name === 'AbortError' &&
        !(err instanceof apiMod.ApiError),
      'Aborting caller signal must reject with AbortError rather than ApiError(NETWORK_ERROR)',
    );

    // 3) Already-aborted signal immediately aborts without hanging
    const preAborted = new AbortController();
    preAborted.abort();
    await assert.rejects(
      apiMod.api.chatAssist({ room_key: 'room:home_living' }, preAborted.signal),
      (err: unknown) => err instanceof DOMException && err.name === 'AbortError',
    );

    // 4) Structured backend error preserves ApiError code and HTTP status
    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          error: { code: 'ERR_CHAT_ASSIST_EMPTY', message: '模型未生成有效内容，请重试' },
        }),
        {
          status: 502,
          headers: { 'Content-Type': 'application/json' },
        },
      )) as typeof fetch;

    await assert.rejects(
      apiMod.api.chatAssist({ room_key: 'room:home_living' }),
      (err: unknown) =>
        err instanceof apiMod.ApiError &&
        err.status === 502 &&
        err.code === 'ERR_CHAT_ASSIST_EMPTY',
    );
  } finally {
    globalThis.fetch = originalFetch;
    await server.close();
  }
});

test('appStore subscribes to user.moved WS events, guards world_id/auth, and triggers immediate refreshWorld on joint_move', async () => {
  const server = await createFrontendViteServer();
  const originalFetch = globalThis.fetch;

  try {
    const { useAppStore } = (await server.ssrLoadModule('/src/stores/appStore.ts')) as {
      useAppStore: typeof import('../../stores/appStore.ts').useAppStore;
    };
    const { townWs } = (await server.ssrLoadModule('/src/lib/ws.ts')) as {
      townWs: { listeners: Set<(msg: Record<string, unknown>) => void> };
    };
    const { normalizeSystemConfig } = (await server.ssrLoadModule('/src/lib/api.ts')) as {
      normalizeSystemConfig: (raw: Record<string, unknown>) => SystemConfig;
    };

    const emitWs = (msg: Record<string, unknown>) => {
      for (const listener of townWs.listeners) {
        listener(msg);
      }
    };

    const fetchedUrls: string[] = [];
    let resolvePlacesFetch: (() => void) | null = null;
    const jointRefreshDone = new Promise<void>((resolve) => {
      resolvePlacesFetch = resolve;
    });

    globalThis.fetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      fetchedUrls.push(url);
      if (url.startsWith('/api/places')) {
        return new Response(
          JSON.stringify({
            world_id: 'w_tide',
            user_room_id: 'home_living',
            places: [],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      if (url.startsWith('/api/characters')) {
        queueMicrotask(() => resolvePlacesFetch?.());
        return new Response(
          JSON.stringify([
            {
              id: 'char_a',
              name: '小满',
              aliases: [],
              avatar_url: null,
              short_bio: '',
              persona_text: '',
              room_id: 'home_living',
              room_name: '客厅',
              place_id: 'home',
              place_name: '家里',
              activity_text: '和主角在一起',
              same_room_as_user: true,
              enabled: true,
            },
          ]),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      return new Response(JSON.stringify({}), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    }) as typeof fetch;

    const baseSysCfg = normalizeSystemConfig({ user_room_id: 'home_bedroom' });
    useAppStore.setState({
      authStatus: 'authenticated',
      activeWorld: makeWorld('w_tide', '潮汐小镇'),
      userRoomId: 'home_bedroom',
      systemConfig: baseSysCfg,
      places: [],
      characters: [],
    });

    // 1) Mismatched world_id must be ignored completely
    emitWs({
      type: 'user.moved',
      world_id: 'w_other',
      from_room_id: 'home_bedroom',
      to_room_id: 'other_room',
      user_room_id: 'other_room',
      source: 'joint_move',
    });
    assert.equal(useAppStore.getState().userRoomId, 'home_bedroom');
    assert.equal(useAppStore.getState().systemConfig?.user_room_id, 'home_bedroom');
    assert.equal(fetchedUrls.length, 0);

    // 2) Unauthenticated state must be ignored completely
    useAppStore.setState({ authStatus: 'unauthenticated' });
    emitWs({
      type: 'user.moved',
      world_id: 'w_tide',
      to_room_id: 'home_kitchen',
      source: 'manual',
    });
    assert.equal(useAppStore.getState().userRoomId, 'home_bedroom');
    assert.equal(fetchedUrls.length, 0);

    // 3) Authenticated manual user.moved updates userRoomId & systemConfig.user_room_id immediately (no extra refreshWorld)
    useAppStore.setState({ authStatus: 'authenticated' });
    emitWs({
      type: 'user.moved',
      world_id: 'w_tide',
      from_room_id: 'home_bedroom',
      to_room_id: 'home_kitchen',
      source: 'manual',
    });
    assert.equal(useAppStore.getState().userRoomId, 'home_kitchen');
    assert.equal(useAppStore.getState().systemConfig?.user_room_id, 'home_kitchen');
    assert.equal(fetchedUrls.length, 0);

    // 4) Fallback to user_room_id when to_room_id is absent
    emitWs({
      type: 'user.moved',
      world_id: 'w_tide',
      user_room_id: 'home_study',
      source: 'manual',
    });
    assert.equal(useAppStore.getState().userRoomId, 'home_study');
    assert.equal(useAppStore.getState().systemConfig?.user_room_id, 'home_study');
    assert.equal(fetchedUrls.length, 0);

    // 5) joint_move updates store room immediately AND triggers refreshWorld({ immediate: true })
    emitWs({
      type: 'user.moved',
      world_id: 'w_tide',
      from_room_id: 'home_study',
      to_room_id: 'home_living',
      user_room_id: 'home_living',
      source: 'joint_move',
      companion_char_ids: ['char_a'],
      companion_names: ['小满'],
    });
    assert.equal(useAppStore.getState().userRoomId, 'home_living');
    assert.equal(useAppStore.getState().systemConfig?.user_room_id, 'home_living');

    await jointRefreshDone;
    // Wait a tick for store state commit after Promise.all resolves
    await new Promise((r) => setTimeout(r, 20));
    assert.ok(
      fetchedUrls.some((u) => u.startsWith('/api/places')),
      'joint_move must immediately request /api/places via refreshWorld({ immediate: true })',
    );
    assert.ok(
      fetchedUrls.some((u) => u.startsWith('/api/characters')),
      'joint_move must immediately request /api/characters via refreshWorld({ immediate: true })',
    );
    assert.equal(useAppStore.getState().characters[0]?.room_id, 'home_living');
    assert.equal(useAppStore.getState().characters[0]?.same_room_as_user, true);

    // Clean up store auth state
    useAppStore.setState({ authStatus: 'unauthenticated' });
  } finally {
    globalThis.fetch = originalFetch;
    await server.close();
  }
});
