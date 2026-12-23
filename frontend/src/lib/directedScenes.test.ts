import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

// Allow Node's native --experimental-strip-types loader to resolve bundler-style extensionless
// relative TypeScript imports (e.g. `./api`, `./chatStreamMerge`) inside app modules.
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
        if (existsSync(`${base}.ts`)) {
          return nextResolve(`${specifier}.ts`, context);
        }
      }
      throw err;
    }
  },
});

const {
  cancelDirectedScene,
  createDirectedScene,
  formatSceneClockTime,
  formatSceneTimeStamp,
  getDirectedScene,
  isActiveDirectedSceneStatus,
  listDirectedScenes,
  normalizeDirectedScene,
  normalizeDirectedSceneDetail,
  parseDirectedSceneSsePayload,
  resolveReportBadgeLabel,
  resolveSceneStatusLabel,
  resolveTransportLabel,
} = await import('./directedScenes.ts');

function makeRawScene(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    scene_id: 'scene_001',
    world_id: 'tide_town',
    initiator_id: 'char_a',
    target_id: 'char_b',
    transport: 'move',
    room_id: 'home_living',
    directive: '  帮我问一下晚饭想吃什么  ',
    status: 'running',
    report_status: 'pending',
    report_policy: 'auto',
    report_reason: '',
    wake_target: false,
    source_message_id: 42,
    source_room_key: 'room:home_study',
    report_message_id: null,
    error: '',
    created_at: '2026-12-23T08:05:00.000Z',
    updated_at: '2026-12-23T08:06:00.000Z',
    expires_at: null,
    ...overrides,
  };
}

async function withMockedFetch<T>(
  handler: (url: string, init?: RequestInit) => Response | Promise<Response>,
  fn: () => Promise<T>,
): Promise<T> {
  const prevFetch = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url =
      typeof input === 'string'
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;
    return handler(url, init);
  }) as typeof fetch;
  try {
    return await fn();
  } finally {
    globalThis.fetch = prevFetch;
  }
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

test('normalizeDirectedScene parses valid fields, preserves verbatim directive, and rejects malformed inputs', () => {
  const normalized = normalizeDirectedScene(
    makeRawScene({
      wake_target: 1,
      source_message_id: '88',
      report_message_id: 99,
      expires_at: '2026-12-23T09:05:00.000Z',
    }),
  );
  assert.ok(normalized);
  assert.equal(normalized.scene_id, 'scene_001');
  assert.equal(normalized.world_id, 'tide_town');
  assert.equal(normalized.transport, 'move');
  assert.equal(normalized.room_id, 'home_living');
  // Never strip user directive text
  assert.equal(normalized.directive, '  帮我问一下晚饭想吃什么  ');
  assert.equal(normalized.wake_target, true);
  assert.equal(normalized.source_message_id, 88);
  assert.equal(normalized.report_message_id, 99);
  assert.equal(normalized.expires_at, '2026-12-23T09:05:00.000Z');

  // Defaults safely when optional / invalid enum fields arrive
  const fallback = normalizeDirectedScene({
    scene_id: 'scene_min',
    transport: 'teleport',
    status: 'mystery',
    report_status: 'unknown',
    report_policy: 'custom',
    source_message_id: 'not-a-number',
    room_id: '   ',
  });
  assert.ok(fallback);
  assert.equal(fallback.transport, 'phone');
  assert.equal(fallback.status, 'waiting');
  assert.equal(fallback.report_status, 'pending');
  assert.equal(fallback.report_policy, 'auto');
  assert.equal(fallback.source_message_id, null);
  assert.equal(fallback.room_id, null);

  // Rejects non-objects or missing scene_id
  assert.equal(normalizeDirectedScene(null), null);
  assert.equal(normalizeDirectedScene(undefined), null);
  assert.equal(normalizeDirectedScene([]), null);
  assert.equal(normalizeDirectedScene({}), null);
  assert.equal(normalizeDirectedScene({ scene_id: '   ' }), null);
});

test('normalizeDirectedSceneDetail defensively filters null and non-object message items', () => {
  const detail = normalizeDirectedSceneDetail({
    ...makeRawScene({ status: 'completed', report_status: 'sent' }),
    messages: [
      null,
      undefined,
      'broken-entry',
      42,
      ['nested-array'],
      {
        id: 101,
        seq: 10,
        channel: 'in_person',
        room_key: 'room:home_living',
        room_id: 'home_living',
        sender_type: 'character',
        sender_id: 'char_a',
        content: '你好，替人来问问晚饭想吃什么！',
        thought_content: '先把话带到。',
        created_at: '2026-12-23T08:05:30.000Z',
      },
    ],
    report_message: {
      id: 202,
      seq: 20,
      channel: 'phone',
      room_key: 'phone:dm:char_a',
      sender_type: 'character',
      sender_id: 'char_a',
      content: '已经帮你问好啦，想吃番茄牛腩。',
      created_at: '2026-12-23T08:07:00.000Z',
    },
  });

  assert.ok(detail);
  assert.equal(detail.messages.length, 1);
  assert.equal(detail.messages[0]?.id, 101);
  assert.equal(detail.messages[0]?.content, '你好，替人来问问晚饭想吃什么！');
  assert.equal(detail.messages[0]?.thought_content, '先把话带到。');
  assert.ok(detail.report_message);
  assert.equal(detail.report_message?.id, 202);
  assert.equal(detail.report_message?.content, '已经帮你问好啦，想吃番茄牛腩。');

  // Non-array messages and non-object report_message degrade cleanly without throwing
  const degraded = normalizeDirectedSceneDetail({
    ...makeRawScene(),
    messages: 'not-an-array',
    report_message: 'not-an-object',
  });
  assert.ok(degraded);
  assert.deepEqual(degraded.messages, []);
  assert.equal(degraded.report_message, null);
});

test('formatSceneTimeStamp and formatSceneClockTime safely format valid dates and reject invalid dates', () => {
  const localSample = new Date(2026, 11, 5, 9, 7, 0).toISOString();
  assert.equal(formatSceneTimeStamp(localSample), '12/05 09:07');
  assert.equal(formatSceneClockTime(localSample), '09:07');

  for (const invalid of ['', '   ', null, undefined, 'not-a-date', '2026-99-99T99:99:99Z']) {
    assert.equal(formatSceneTimeStamp(invalid), '');
    assert.equal(formatSceneClockTime(invalid), '');
  }
});

test('resolveReportBadgeLabel differentiates pending by scene status and falls back to raw value', () => {
  assert.equal(resolveReportBadgeLabel('pending', 'running'), '等待交流结束');
  assert.equal(resolveReportBadgeLabel('pending', 'waiting'), '等待交流结束');
  assert.equal(resolveReportBadgeLabel('pending', 'completed'), '待转告');
  assert.equal(resolveReportBadgeLabel('pending', 'cancelled'), '待转告');
  assert.equal(resolveReportBadgeLabel('pending', 'failed'), '待转告');
  assert.equal(resolveReportBadgeLabel('pending'), '待转告');

  assert.equal(resolveReportBadgeLabel('sent', 'completed'), '已告诉你');
  assert.equal(resolveReportBadgeLabel('withheld', 'completed'), '未主动转告');
  assert.equal(resolveReportBadgeLabel('failed', 'completed'), '汇报未送达');

  // Unknown or prototype property names fall back safely
  assert.equal(resolveReportBadgeLabel('custom_state'), 'custom_state');
  assert.equal(resolveReportBadgeLabel('toString'), 'toString');
});

test('resolveSceneStatusLabel, resolveTransportLabel, and isActiveDirectedSceneStatus handle known and unknown values', () => {
  assert.equal(resolveSceneStatusLabel('running'), '交流中');
  assert.equal(resolveSceneStatusLabel('waiting'), '等待醒来或回复');
  assert.equal(resolveSceneStatusLabel('completed'), '交流结束');
  assert.equal(resolveSceneStatusLabel('cancelled'), '已结束委托');
  assert.equal(resolveSceneStatusLabel('failed'), '交流中断');
  assert.equal(resolveSceneStatusLabel('queued'), 'queued');
  assert.equal(resolveSceneStatusLabel('constructor'), 'constructor');

  assert.equal(resolveTransportLabel('phone'), '手机私聊');
  assert.equal(resolveTransportLabel('in_person'), '同房当面');
  assert.equal(resolveTransportLabel('move'), '前往后当面聊');
  assert.equal(resolveTransportLabel('carrier_pigeon'), 'carrier_pigeon');

  assert.equal(isActiveDirectedSceneStatus('running'), true);
  assert.equal(isActiveDirectedSceneStatus('waiting'), true);
  assert.equal(isActiveDirectedSceneStatus('completed'), false);
  assert.equal(isActiveDirectedSceneStatus('cancelled'), false);
  assert.equal(isActiveDirectedSceneStatus('failed'), false);
});

test('parseDirectedSceneSsePayload parses nested scene payloads and rejects invalid frames', () => {
  const parsed = parseDirectedSceneSsePayload({
    type: 'directed_scene',
    room_key: 'room:home_study',
    initiator_name: '角色甲',
    target_name: '角色乙',
    room_name: '客厅',
    scene: makeRawScene(),
  });
  assert.ok(parsed);
  assert.equal(parsed.scene.scene_id, 'scene_001');
  assert.equal(parsed.roomKey, 'room:home_study');
  assert.equal(parsed.initiatorName, '角色甲');
  assert.equal(parsed.targetName, '角色乙');
  assert.equal(parsed.roomName, '客厅');

  assert.equal(parseDirectedSceneSsePayload({ type: 'directed_scene' }), null);
  assert.equal(parseDirectedSceneSsePayload(null), null);
});

test('listDirectedScenes sends query params and safely handles malformed scene arrays', async () => {
  const seenUrls: string[] = [];

  await withMockedFetch(
    (url) => {
      seenUrls.push(url);
      if (url.includes('status=running')) {
        return jsonResponse({ scenes: 'invalid-not-array' });
      }
      return jsonResponse({
        scenes: [null, { invalid: true }, makeRawScene({ scene_id: 'sc_a' })],
      });
    },
    async () => {
      const list = await listDirectedScenes();
      assert.equal(seenUrls[0], '/api/backstage/scenes?limit=30');
      assert.equal(list.length, 1);
      assert.equal(list[0]?.scene_id, 'sc_a');

      const degraded = await listDirectedScenes({ limit: 10, status: 'running' });
      assert.equal(seenUrls[1], '/api/backstage/scenes?limit=10&status=running');
      assert.deepEqual(degraded, []);
    },
  );
});

test('getDirectedScene, createDirectedScene, and cancelDirectedScene return normalized DirectedSceneDetail', async () => {
  const calls: Array<{ url: string; method: string }> = [];

  await withMockedFetch(
    (url, init) => {
      calls.push({ url, method: init?.method ?? 'GET' });
      if (url.endsWith('/cancel')) {
        return jsonResponse({
          ...makeRawScene({ scene_id: 'sc/1', status: 'cancelled' }),
          messages: [
            null,
            {
              id: 501,
              seq: 5,
              channel: 'phone',
              room_key: 'phone:dm:char_b',
              sender_type: 'character',
              sender_id: 'char_a',
              content: '先不打扰啦。',
              created_at: '2026-12-23T08:06:00.000Z',
            },
          ],
          report_message: null,
        });
      }
      if ((init?.method ?? 'GET') === 'POST') {
        return jsonResponse(
          {
            ...makeRawScene({ scene_id: 'sc_new', status: 'waiting' }),
            messages: [],
            report_message: null,
          },
          201,
        );
      }
      return jsonResponse({
        ...makeRawScene({ scene_id: 'sc/1', status: 'completed' }),
        messages: [
          null,
          {
            id: 500,
            seq: 4,
            channel: 'in_person',
            room_key: 'room:home_living',
            room_id: 'home_living',
            sender_type: 'character',
            sender_id: 'char_b',
            content: '我正准备煮面呢。',
            created_at: '2026-12-23T08:05:40.000Z',
          },
        ],
        report_message: null,
      });
    },
    async () => {
      const detail = await getDirectedScene('sc/1');
      assert.equal(detail.scene_id, 'sc/1');
      assert.equal(detail.messages.length, 1);
      assert.equal(detail.messages[0]?.id, 500);

      const created = await createDirectedScene({
        initiator_id: 'char_a',
        target_id: 'char_b',
        directive: '帮我打听一下近况',
      });
      assert.equal(created.scene_id, 'sc_new');
      assert.equal(created.status, 'waiting');

      const cancelled = await cancelDirectedScene('sc/1');
      assert.equal(cancelled.scene_id, 'sc/1');
      assert.equal(cancelled.status, 'cancelled');
      assert.equal(cancelled.messages.length, 1);
      assert.equal(cancelled.messages[0]?.id, 501);
    },
  );

  assert.deepEqual(calls, [
    { url: '/api/backstage/scenes/sc%2F1', method: 'GET' },
    { url: '/api/backstage/scenes', method: 'POST' },
    { url: '/api/backstage/scenes/sc%2F1/cancel', method: 'POST' },
  ]);
});
