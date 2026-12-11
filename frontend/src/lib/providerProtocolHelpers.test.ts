import assert from 'node:assert/strict';
import test from 'node:test';
import {
  PROTOCOL_OPTIONS,
  PROVIDER_PROTOCOLS,
  formatModelTestBadge,
  formatProtocolBadge,
  getProtocolCapabilities,
  isProviderProtocol,
  mergeModelIds,
  parseModelIds,
  partitionProvidersForPurpose,
  resolveModelCapability,
  resolveSingleOwnerWriteTarget,
} from './providerProtocolHelpers.ts';
import type {
  Provider,
  ProviderKeyGroup,
  ProviderModelTestResult,
  ProviderProtocol,
} from './types.ts';

function makeProvider(id: string, protocol: ProviderProtocol, extra: Partial<Provider> = {}): Provider {
  return {
    id,
    name: id,
    protocol,
    base_url: 'https://example.test/v1',
    is_aether_tunnel: false,
    extra_headers: {},
    models: [],
    enabled: true,
    has_key: false,
    key_hint: null,
    ...extra,
  };
}

function makeGroup(id: string, models: string[], enabled = true): ProviderKeyGroup {
  return {
    id,
    provider_id: 'p',
    name: id,
    has_api_key: true,
    api_key_masked: '****abcd',
    models,
    enabled,
    sort_order: 0,
  };
}

function makeResult(patch: Partial<ProviderModelTestResult>): ProviderModelTestResult {
  return {
    ok: true,
    mode: 'chat',
    provider_id: 'p',
    key_id: null,
    model_id: 'm',
    endpoint_url: null,
    latency_ms: null,
    status_code: 200,
    dimensions: null,
    top_score: null,
    scored_count: null,
    reply_preview: null,
    message: null,
    error: null,
    ...patch,
  };
}

const ids = (list: Provider[]) => list.map((p) => p.id);

test('PROTOCOL_OPTIONS lists exactly the 5 protocols in order, each with a short label', () => {
  assert.deepEqual(
    PROTOCOL_OPTIONS.map((o) => o.value),
    ['openai_chat', 'openai_responses', 'gemini_native', 'openai_embeddings', 'openai_rerank'],
  );
  assert.deepEqual([...PROVIDER_PROTOCOLS], PROTOCOL_OPTIONS.map((o) => o.value));
  assert.equal(PROTOCOL_OPTIONS[3].label, '向量嵌入 · OpenAI Embeddings');
  assert.equal(PROTOCOL_OPTIONS[4].label, '召回重排 · Rerank');
  for (const opt of PROTOCOL_OPTIONS) {
    assert.ok(!opt.label.includes('('), `label must not embed parenthesised hints: ${opt.label}`);
  }
  assert.match(PROTOCOL_OPTIONS[3].modelPlaceholder, /bge-m3/);
  assert.match(PROTOCOL_OPTIONS[4].modelPlaceholder, /reranker/);
});

test('isProviderProtocol accepts the 5 protocols only', () => {
  for (const p of PROVIDER_PROTOCOLS) assert.equal(isProviderProtocol(p), true);
  for (const bad of ['openai', '', null, undefined, 3, 'OPENAI_CHAT']) {
    assert.equal(isProviderProtocol(bad), false);
  }
});

test('formatProtocolBadge covers every protocol', () => {
  assert.equal(formatProtocolBadge('openai_chat'), 'OpenAI Chat');
  assert.equal(formatProtocolBadge('openai_embeddings'), '向量嵌入');
  assert.equal(formatProtocolBadge('openai_rerank'), '召回重排');
});

test('getProtocolCapabilities mirrors the backend capability matrix', () => {
  const matrix = Object.fromEntries(
    PROVIDER_PROTOCOLS.map((p) => {
      const c = getProtocolCapabilities(p);
      return [p, [c.chat, c.embedding, c.rerank]];
    }),
  );
  assert.deepEqual(matrix, {
    openai_chat: [true, true, true],
    openai_responses: [true, true, true],
    gemini_native: [true, true, false],
    openai_embeddings: [false, true, false],
    openai_rerank: [false, false, true],
  });
  assert.equal(getProtocolCapabilities('openai_embeddings').primary, 'embedding');
  assert.deepEqual(getProtocolCapabilities('openai_rerank').labels, ['重排']);
  assert.deepEqual(getProtocolCapabilities('gemini_native').labels, ['对话', '向量']);
});

test('resolveModelCapability: dedicated protocols are authoritative, general ones infer', () => {
  assert.equal(resolveModelCapability('openai_embeddings', 'gpt-4o'), 'embedding');
  assert.equal(resolveModelCapability('openai_rerank', 'anything'), 'rerank');
  assert.equal(resolveModelCapability('openai_chat', 'BAAI/bge-reranker-v2-m3'), 'rerank');
  assert.equal(resolveModelCapability('openai_chat', 'BAAI/bge-m3'), 'embedding');
  assert.equal(resolveModelCapability('openai_chat', 'text-embedding-3-small'), 'embedding');
  assert.equal(resolveModelCapability('openai_chat', 'gpt-4o-mini'), 'chat');
  assert.equal(resolveModelCapability('gemini_native', 'text-embedding-004'), 'embedding');
  // Gemini cannot rerank: a "rerank"-named model stays chat instead of an impossible mode.
  assert.equal(resolveModelCapability('gemini_native', 'some-rerank-model'), 'chat');
});

test('partitionProvidersForPurpose: text purposes keep chat protocols only, flat', () => {
  const list = [
    makeProvider('chat', 'openai_chat'),
    makeProvider('emb', 'openai_embeddings'),
    makeProvider('gem', 'gemini_native'),
    makeProvider('rr', 'openai_rerank'),
    makeProvider('resp', 'openai_responses'),
  ];
  const res = partitionProvidersForPurpose(list, 'chat_main', 'chat');
  assert.equal(res.groups.length, 1);
  assert.equal(res.groups[0].label, null);
  assert.deepEqual(ids(res.groups[0].providers), ['chat', 'gem', 'resp']);
  assert.equal(res.mismatch, null);
});

test('partitionProvidersForPurpose: a mismatched saved selection is kept and flagged', () => {
  const list = [makeProvider('chat', 'openai_chat'), makeProvider('emb', 'openai_embeddings')];
  const res = partitionProvidersForPurpose(list, 'utility_default', 'emb');
  assert.equal(res.mismatch?.id, 'emb');
  assert.deepEqual(ids(res.groups.flatMap((g) => g.providers)), ['chat']);
  // Unknown (deleted) selection is not invented as a mismatch.
  assert.equal(partitionProvidersForPurpose(list, 'chat_main', 'ghost').mismatch, null);
});

test('partitionProvidersForPurpose: embedding puts dedicated first, then compatible', () => {
  const list = [
    makeProvider('chat', 'openai_chat'),
    makeProvider('rr', 'openai_rerank'),
    makeProvider('emb', 'openai_embeddings'),
    makeProvider('gem', 'gemini_native'),
    makeProvider('resp', 'openai_responses'),
  ];
  const res = partitionProvidersForPurpose(list, 'embedding', null);
  assert.deepEqual(
    res.groups.map((g) => [g.key, ids(g.providers)]),
    [
      ['dedicated', ['emb']],
      ['compatible', ['chat', 'gem', 'resp']],
    ],
  );
  assert.equal(partitionProvidersForPurpose(list, 'embedding', 'rr').mismatch?.id, 'rr');
});

test('partitionProvidersForPurpose: rerank excludes gemini and embeddings, drops empty groups', () => {
  const list = [
    makeProvider('chat', 'openai_chat'),
    makeProvider('gem', 'gemini_native'),
    makeProvider('emb', 'openai_embeddings'),
    makeProvider('resp', 'openai_responses'),
  ];
  const res = partitionProvidersForPurpose(list, 'rerank', 'gem');
  assert.deepEqual(
    res.groups.map((g) => [g.key, ids(g.providers)]),
    [['compatible', ['chat', 'resp']]],
  );
  assert.equal(res.mismatch?.id, 'gem');
});

test('formatModelTestBadge: concise success badges per mode', () => {
  assert.equal(formatModelTestBadge(makeResult({ latency_ms: 180.4 })), '✓ 180ms');
  assert.equal(
    formatModelTestBadge(makeResult({ mode: 'embedding', dimensions: 1024, latency_ms: 120 })),
    '✓ 1024维 · 120ms',
  );
  assert.equal(
    formatModelTestBadge(makeResult({ mode: 'rerank', top_score: 0.9612, latency_ms: 140 })),
    '✓ 首项 0.96 · 140ms',
  );
  assert.equal(
    formatModelTestBadge(makeResult({ mode: 'rerank', top_score: 0.00123, latency_ms: 9 })),
    '✓ 首项 0.0012 · 9ms',
  );
  assert.equal(formatModelTestBadge(makeResult({})), '✓ 已连通');
});

test('formatModelTestBadge: short failure summary with status and first error line', () => {
  assert.equal(
    formatModelTestBadge(makeResult({ ok: false, status_code: 401, error: 'Unauthorized\nstack…' })),
    '✗ HTTP 401 · Unauthorized',
  );
  const long = 'x'.repeat(80);
  const badge = formatModelTestBadge(makeResult({ ok: false, status_code: null, error: long }));
  assert.ok(badge.endsWith('…'));
  assert.ok(badge.length <= 2 + 48);
  assert.equal(
    formatModelTestBadge(makeResult({ ok: false, status_code: 0, error: null, message: null })),
    '✗ 连通失败',
  );
});

test('resolveSingleOwnerWriteTarget: 0 / 1 / ≥2 key groups', () => {
  const none = resolveSingleOwnerWriteTarget(makeProvider('p', 'openai_chat', { models: ['a'] }));
  assert.deepEqual(none, { kind: 'provider', models: ['a'] });

  // Sole group is authoritative even when disabled (provider.models union would be empty).
  const sole = makeGroup('g1', ['x', 'y'], false);
  const one = resolveSingleOwnerWriteTarget(
    makeProvider('p', 'openai_chat', { models: [], key_groups: [sole] }),
  );
  assert.equal(one.kind, 'key_group');
  assert.ok(one.kind === 'key_group' && one.keyId === 'g1');
  assert.ok(one.kind === 'key_group' && one.models.join() === 'x,y');

  const multi = resolveSingleOwnerWriteTarget(
    makeProvider('p', 'openai_chat', { key_groups: [makeGroup('g1', []), makeGroup('g2', [])] }),
  );
  assert.equal(multi.kind, 'multi');
  assert.ok(multi.kind === 'multi' && multi.groups.length === 2);
});

test('parseModelIds / mergeModelIds: batch paste, dedupe, preserve order', () => {
  assert.deepEqual(parseModelIds(' a, b\nc，a\r\n\n, '), ['a', 'b', 'c']);
  assert.deepEqual(mergeModelIds(['a', 'b'], ['b', 'c', 'c', 'd']), {
    models: ['a', 'b', 'c', 'd'],
    added: ['c', 'd'],
  });
});
