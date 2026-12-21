import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DECISION_PROTOCOLS,
  GEMINI_DECISION_MODEL_RE,
  PROTOCOL_CATEGORY_GROUPS,
  PROTOCOL_OPTIONS,
  PROVIDER_PROTOCOLS,
  SYSTEMONE_DECISION_MODEL_RE,
  formatModelTestBadge,
  formatProtocolBadge,
  getDecisionProtocolEndpointHint,
  getProtocolCapabilities,
  getProviderDecisionModels,
  getPurposeCapability,
  inferDecisionProtocolForModel,
  isDecisionProtocol,
  isProviderModelCompatibleWithPurpose,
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

test('PROTOCOL_OPTIONS lists exactly the 7 protocols in order, grouped into chat / retrieval / decision', () => {
  assert.deepEqual(
    PROTOCOL_OPTIONS.map((o) => o.value),
    [
      'openai_chat',
      'openai_responses',
      'gemini_native',
      'openai_embeddings',
      'openai_rerank',
      'decision_systemone',
      'decision_gemini',
    ],
  );
  assert.deepEqual([...PROVIDER_PROTOCOLS], PROTOCOL_OPTIONS.map((o) => o.value));
  assert.equal(PROTOCOL_OPTIONS[3].label, '向量嵌入 · OpenAI Embeddings');
  assert.equal(PROTOCOL_OPTIONS[4].label, '召回重排 · Rerank');
  assert.equal(PROTOCOL_OPTIONS[5].label, '决策 · SystemOne / Jev');
  assert.equal(PROTOCOL_OPTIONS[5].hint, '/systemone');
  assert.match(PROTOCOL_OPTIONS[5].subtitle, /\/systemone/);
  assert.equal(PROTOCOL_OPTIONS[6].label, '决策 · Gemini Decisions');
  assert.equal(PROTOCOL_OPTIONS[6].hint, '/v1beta/decisions');
  assert.match(PROTOCOL_OPTIONS[6].subtitle, /\/v1beta\/decisions/);
  for (const opt of PROTOCOL_OPTIONS) {
    assert.ok(!opt.label.includes('('), `label must not embed parenthesised hints: ${opt.label}`);
    assert.ok(opt.subtitle.length > 0);
    assert.ok(opt.baseUrlPlaceholder.startsWith('https://'));
  }
  assert.deepEqual(
    PROTOCOL_CATEGORY_GROUPS.map((g) => [g.category, g.options.map((o) => o.value)]),
    [
      ['chat', ['openai_chat', 'openai_responses', 'gemini_native']],
      ['retrieval', ['openai_embeddings', 'openai_rerank']],
      ['decision', ['decision_systemone', 'decision_gemini']],
    ],
  );
  assert.match(PROTOCOL_OPTIONS[3].modelPlaceholder, /bge-m3/);
  assert.match(PROTOCOL_OPTIONS[4].modelPlaceholder, /reranker/);
  assert.match(PROTOCOL_OPTIONS[5].modelPlaceholder, /jev/i);
  assert.match(PROTOCOL_OPTIONS[6].modelPlaceholder, /gemini-decision/i);
});

test('isProviderProtocol accepts the 7 protocols only and isDecisionProtocol narrows to decision protocols', () => {
  for (const p of PROVIDER_PROTOCOLS) assert.equal(isProviderProtocol(p), true);
  for (const bad of ['openai', '', null, undefined, 3, 'OPENAI_CHAT', 'decision']) {
    assert.equal(isProviderProtocol(bad), false);
  }
  assert.deepEqual([...DECISION_PROTOCOLS], ['decision_systemone', 'decision_gemini']);
  assert.equal(isDecisionProtocol('decision_systemone'), true);
  assert.equal(isDecisionProtocol('decision_gemini'), true);
  assert.equal(isDecisionProtocol('openai_chat'), false);
  assert.equal(isDecisionProtocol('gemini_native'), false);
  assert.equal(isDecisionProtocol(null), false);
});

test('formatProtocolBadge covers every protocol', () => {
  assert.equal(formatProtocolBadge('openai_chat'), 'OpenAI Chat');
  assert.equal(formatProtocolBadge('openai_embeddings'), '向量嵌入');
  assert.equal(formatProtocolBadge('openai_rerank'), '召回重排');
  assert.equal(formatProtocolBadge('decision_systemone'), '决策 · SystemOne');
  assert.equal(formatProtocolBadge('decision_gemini'), '决策 · Gemini');
});

test('getProtocolCapabilities mirrors the backend capability matrix', () => {
  const matrix = Object.fromEntries(
    PROVIDER_PROTOCOLS.map((p) => {
      const c = getProtocolCapabilities(p);
      return [p, [c.chat, c.embedding, c.rerank, c.decision]];
    }),
  );
  assert.deepEqual(matrix, {
    openai_chat: [true, true, true, true],
    openai_responses: [true, true, true, true],
    gemini_native: [true, true, false, true],
    openai_embeddings: [false, true, false, false],
    openai_rerank: [false, false, true, false],
    decision_systemone: [false, false, false, true],
    decision_gemini: [false, false, false, true],
  });
  assert.equal(getProtocolCapabilities('openai_embeddings').primary, 'embedding');
  assert.deepEqual(getProtocolCapabilities('openai_rerank').labels, ['重排']);
  assert.deepEqual(getProtocolCapabilities('gemini_native').labels, ['对话', '向量', '决策']);
  assert.deepEqual(getProtocolCapabilities('openai_responses').labels, ['对话', '向量', '重排', '决策']);
  assert.equal(getProtocolCapabilities('decision_systemone').primary, 'decision');
  assert.deepEqual(getProtocolCapabilities('decision_systemone').labels, ['决策']);
  assert.equal(getProtocolCapabilities('decision_gemini').primary, 'decision');
  assert.deepEqual(getProtocolCapabilities('decision_gemini').labels, ['决策']);
});

test('decision model regexes and inferDecisionProtocolForModel match backend 2B contract', () => {
  for (const model of [
    'gemini-decision-2',
    'gemini-decision-1',
    'gemini-decision',
    'models/gemini-decision-2',
    'google/gemini-decision-2',
    'google:gemini-decision-2',
    'GEMINI_DECISION_2',
    'gemini decision 2',
  ]) {
    assert.equal(GEMINI_DECISION_MODEL_RE.test(model), true, `expected Gemini decision match: ${model}`);
    assert.equal(inferDecisionProtocolForModel('openai_responses', model), 'decision_gemini');
    assert.equal(inferDecisionProtocolForModel('openai_chat', model), 'decision_gemini');
    assert.equal(inferDecisionProtocolForModel('gemini_native', model), 'decision_gemini');
  }

  for (const model of [
    'jev-latest',
    'jev-1.14.0',
    'jev-preview',
    'jev',
    'Decider-Flash -v1.3',
    'decider-flash-v1.3',
    'Decider-Flash-v1.3',
    'typesafe/jev-latest',
  ]) {
    assert.equal(SYSTEMONE_DECISION_MODEL_RE.test(model), true, `expected SystemOne decision match: ${model}`);
    assert.equal(inferDecisionProtocolForModel('openai_responses', model), 'decision_systemone');
    assert.equal(inferDecisionProtocolForModel('openai_chat', model), 'decision_systemone');
    // gemini_native strictly rejects SystemOne / Jev / Decider models.
    assert.equal(inferDecisionProtocolForModel('gemini_native', model), null);
  }

  // Regular chat models and empty inputs must never be recognised as decision models on general protocols.
  for (const nonDecision of [
    'deepseek-v4.1-flash',
    'gemini-4-hydrogen',
    'gemini-4-neon',
    'gemini-2.5-flash',
    'gpt-4o',
    'claude-3.5-sonnet',
    '',
    '   ',
    null,
    undefined,
  ]) {
    assert.equal(inferDecisionProtocolForModel('openai_responses', nonDecision), null);
    assert.equal(inferDecisionProtocolForModel('openai_chat', nonDecision), null);
    assert.equal(inferDecisionProtocolForModel('gemini_native', nonDecision), null);
  }

  // Dedicated decision protocols accept arbitrary custom model IDs.
  assert.equal(inferDecisionProtocolForModel('decision_systemone', 'custom-judge-v1'), 'decision_systemone');
  assert.equal(inferDecisionProtocolForModel('decision_gemini', 'custom-judge-v1'), 'decision_gemini');

  // Retrieval-only protocols never infer a decision protocol.
  assert.equal(inferDecisionProtocolForModel('openai_embeddings', 'gemini-decision-2'), null);
  assert.equal(inferDecisionProtocolForModel('openai_rerank', 'jev-latest'), null);

  assert.equal(getDecisionProtocolEndpointHint('decision_gemini'), '/v1beta/decisions');
  assert.equal(getDecisionProtocolEndpointHint('decision_systemone'), '/systemone');
});

test('resolveModelCapability: dedicated protocols are authoritative, general ones infer decision before retrieval', () => {
  assert.equal(resolveModelCapability('openai_embeddings', 'gpt-4o'), 'embedding');
  assert.equal(resolveModelCapability('openai_embeddings', 'gemini-decision-2'), 'embedding');
  assert.equal(resolveModelCapability('openai_rerank', 'anything'), 'rerank');
  assert.equal(resolveModelCapability('openai_rerank', 'jev-latest'), 'rerank');
  assert.equal(resolveModelCapability('decision_systemone', 'jev-latest'), 'decision');
  assert.equal(resolveModelCapability('decision_systemone', 'Decider-Flash-v1.3'), 'decision');
  assert.equal(resolveModelCapability('decision_gemini', 'gemini-decision-2'), 'decision');

  // General protocols recognise decision models and route them to decision mode.
  assert.equal(resolveModelCapability('openai_responses', 'gemini-decision-2'), 'decision');
  assert.equal(resolveModelCapability('openai_responses', 'models/gemini-decision-2'), 'decision');
  assert.equal(resolveModelCapability('openai_responses', 'jev-latest'), 'decision');
  assert.equal(resolveModelCapability('openai_responses', 'Decider-Flash -v1.3'), 'decision');
  assert.equal(resolveModelCapability('openai_chat', 'gemini-decision-2'), 'decision');
  assert.equal(resolveModelCapability('openai_chat', 'jev-latest'), 'decision');
  assert.equal(resolveModelCapability('openai_chat', 'Decider-Flash -v1.3'), 'decision');
  assert.equal(resolveModelCapability('gemini_native', 'gemini-decision-2'), 'decision');
  // gemini_native refuses SystemOne models so they stay chat rather than an invalid decision mode.
  assert.equal(resolveModelCapability('gemini_native', 'jev-latest'), 'chat');
  assert.equal(resolveModelCapability('gemini_native', 'Decider-Flash -v1.3'), 'chat');

  // Regular chat models remain chat; retrieval patterns remain embedding / rerank.
  assert.equal(resolveModelCapability('openai_responses', 'deepseek-v4.1-flash'), 'chat');
  assert.equal(resolveModelCapability('openai_responses', 'gemini-4-hydrogen'), 'chat');
  assert.equal(resolveModelCapability('openai_responses', 'gemini-4-neon'), 'chat');
  assert.equal(resolveModelCapability('openai_chat', 'BAAI/bge-reranker-v2-m3'), 'rerank');
  assert.equal(resolveModelCapability('openai_chat', 'BAAI/bge-m3'), 'embedding');
  assert.equal(resolveModelCapability('openai_chat', 'text-embedding-3-small'), 'embedding');
  assert.equal(resolveModelCapability('openai_chat', 'gpt-4o-mini'), 'chat');
  assert.equal(resolveModelCapability('gemini_native', 'text-embedding-004'), 'embedding');
  // Gemini cannot rerank: a "rerank"-named model stays chat instead of an impossible mode.
  assert.equal(resolveModelCapability('gemini_native', 'some-rerank-model'), 'chat');
});

test('isProviderModelCompatibleWithPurpose enforces joint (protocol, modelId) guardrails for air_judge_a / b', () => {
  // General protocols + recognised decision models are allowed.
  assert.equal(isProviderModelCompatibleWithPurpose('openai_responses', 'gemini-decision-2', 'air_judge_a'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_responses', 'jev-latest', 'air_judge_b'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_chat', 'Decider-Flash -v1.3', 'air_judge_a'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('gemini_native', 'gemini-decision-2', 'air_judge_a'), true);

  // General protocols + chat models (or wrong decision family on gemini_native) are rejected.
  assert.equal(isProviderModelCompatibleWithPurpose('openai_responses', 'deepseek-v4.1-flash', 'air_judge_a'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_responses', 'gemini-4-hydrogen', 'air_judge_b'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_chat', 'gpt-4o', 'air_judge_a'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('gemini_native', 'jev-latest', 'air_judge_a'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('gemini_native', 'gemini-2.5-flash', 'air_judge_b'), false);

  // Before selecting a modelId, general protocols are selectable; retrieval-only protocols are never selectable.
  assert.equal(isProviderModelCompatibleWithPurpose('openai_responses', null, 'air_judge_a'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_chat', '', 'air_judge_b'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('gemini_native', undefined, 'air_judge_a'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_embeddings', null, 'air_judge_a'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_embeddings', 'gemini-decision-2', 'air_judge_a'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_rerank', 'jev-latest', 'air_judge_b'), false);

  // Dedicated decision protocols allow any custom model ID for air_judge_a / b, never for chat_main.
  assert.equal(isProviderModelCompatibleWithPurpose('decision_systemone', 'custom-id', 'air_judge_a'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('decision_gemini', 'custom-id', 'air_judge_b'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('decision_gemini', 'gemini-decision-2', 'chat_main'), false);

  // Other purposes follow protocol capabilities.
  assert.equal(isProviderModelCompatibleWithPurpose('openai_responses', 'BAAI/bge-m3', 'embedding'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('gemini_native', 'any', 'rerank'), false);
});

test('getProviderDecisionModels extracts only protocol-valid decision models from enabled scopes', () => {
  const mixed = makeProvider('relay', 'openai_responses', {
    models: ['gemini-4-hydrogen', 'gemini-decision-2', 'gpt-4o', 'jev-latest', 'gemini-decision-2'],
  });
  assert.deepEqual(getProviderDecisionModels(mixed), ['gemini-decision-2', 'jev-latest']);

  const gem = makeProvider('gem', 'gemini_native', {
    models: ['gemini-2.5-flash', 'jev-latest', 'gemini-decision-2'],
  });
  assert.deepEqual(getProviderDecisionModels(gem), ['gemini-decision-2']);

  const multiKey = makeProvider('mk', 'openai_chat', {
    models: ['gemini-decision-1'],
    key_groups: [
      makeGroup('g-disabled', ['gemini-decision-1'], false),
      makeGroup('g-chat', ['deepseek-v4.1-flash'], true),
      makeGroup('g-dec', ['Decider-Flash -v1.3', 'gpt-4o'], true),
    ],
  });
  assert.deepEqual(getProviderDecisionModels(multiKey), ['Decider-Flash -v1.3']);
});

test('getPurposeCapability routes air_judge_a / air_judge_b exclusively to decision', () => {
  assert.equal(getPurposeCapability('air_judge_a'), 'decision');
  assert.equal(getPurposeCapability('air_judge_b'), 'decision');
  assert.equal(getPurposeCapability('embedding'), 'embedding');
  assert.equal(getPurposeCapability('rerank'), 'rerank');
  assert.equal(getPurposeCapability('chat_main'), 'chat');
  assert.equal(getPurposeCapability('utility_default'), 'chat');
  assert.equal(getPurposeCapability('schedule_planner'), 'chat');
});

test('partitionProvidersForPurpose: text purposes keep chat protocols only, excluding decision', () => {
  const list = [
    makeProvider('chat', 'openai_chat'),
    makeProvider('emb', 'openai_embeddings'),
    makeProvider('gem', 'gemini_native'),
    makeProvider('rr', 'openai_rerank'),
    makeProvider('resp', 'openai_responses'),
    makeProvider('sys1', 'decision_systemone'),
    makeProvider('dgem', 'decision_gemini'),
  ];
  const res = partitionProvidersForPurpose(list, 'chat_main', 'chat');
  assert.equal(res.groups.length, 1);
  assert.equal(res.groups[0].label, null);
  assert.deepEqual(ids(res.groups[0].providers), ['chat', 'gem', 'resp']);
  assert.equal(res.mismatch, null);
  assert.equal(partitionProvidersForPurpose(list, 'utility_default', 'sys1').mismatch?.id, 'sys1');
});

test('partitionProvidersForPurpose: air_judge_a / b group dedicated decision first, then general compatible (decision-ready first)', () => {
  const list = [
    makeProvider('chat-only', 'openai_responses', { models: ['deepseek-v4.1-flash'] }),
    makeProvider('gem-wrong', 'gemini_native', { models: ['jev-latest', 'gemini-2.5-flash'] }),
    makeProvider('emb', 'openai_embeddings', { models: ['gemini-decision-2'] }),
    makeProvider('rr', 'openai_rerank', { models: ['jev-latest'] }),
    makeProvider('relay-dec', 'openai_responses', { models: ['gemini-4-hydrogen', 'gemini-decision-2'] }),
    makeProvider('sys1', 'decision_systemone', { models: ['jev-latest'] }),
    makeProvider('chat-dec', 'openai_chat', { models: ['Decider-Flash -v1.3'] }),
    makeProvider('dgem', 'decision_gemini', { models: ['gemini-decision-2'] }),
  ];
  const resA = partitionProvidersForPurpose(list, 'air_judge_a', 'sys1');
  assert.deepEqual(
    resA.groups.map((g) => [g.key, g.label, ids(g.providers)]),
    [
      ['dedicated', '专用 · 决策模型', ['sys1', 'dgem']],
      ['compatible', '通用兼容', ['relay-dec', 'chat-dec', 'chat-only', 'gem-wrong']],
    ],
  );
  assert.equal(resA.mismatch, null);

  // Retrieval-only providers are excluded from air_judge_a / b and surfaced as mismatch when selected.
  const mismatchEmb = partitionProvidersForPurpose(list, 'air_judge_b', 'emb');
  assert.equal(mismatchEmb.mismatch?.id, 'emb');
  assert.deepEqual(ids(mismatchEmb.groups.flatMap((g) => g.providers)), [
    'sys1',
    'dgem',
    'relay-dec',
    'chat-dec',
    'chat-only',
    'gem-wrong',
  ]);

  // Empty decision pool (retrieval-only providers) drops empty groups cleanly.
  const noDecision = partitionProvidersForPurpose(
    [makeProvider('emb', 'openai_embeddings'), makeProvider('rr', 'openai_rerank')],
    'air_judge_a',
    'emb',
  );
  assert.deepEqual(noDecision.groups, []);
  assert.equal(noDecision.mismatch?.id, 'emb');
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
  assert.equal(
    formatModelTestBadge(
      makeResult({ mode: 'decision', reply_preview: 'noul=0.92, choice=A', latency_ms: 84.6 }),
    ),
    '✓ noul=0.92, choice=A · 85ms',
  );
  assert.equal(
    formatModelTestBadge(makeResult({ mode: 'decision', latency_ms: 42 })),
    '✓ 42ms',
  );
  const longDecisionPreview = 'noul=0.98, choice=alpha, confidence=0.999, extra=detail';
  const truncatedDecision = formatModelTestBadge(
    makeResult({ mode: 'decision', reply_preview: longDecisionPreview, latency_ms: 50 }),
  );
  assert.ok(truncatedDecision.startsWith('✓ '));
  assert.ok(truncatedDecision.includes('… · 50ms'));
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
