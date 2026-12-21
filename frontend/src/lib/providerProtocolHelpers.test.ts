import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DECISION_CAPABILITY_SCOPE_LABEL,
  DECISION_PROTOCOLS,
  DECISION_PURPOSES,
  GEMINI_DECISION_MODEL_RE,
  PROTOCOL_CATEGORY_GROUPS,
  PROTOCOL_OPTIONS,
  PROVIDER_PROTOCOLS,
  SYSTEMONE_DECISION_MODEL_RE,
  extractModelTestWarning,
  formatModelTestBadge,
  formatModelTestFailureDiagnostic,
  formatProtocolBadge,
  formatRouteTestSuccessBadge,
  getDecisionProtocolEndpointHint,
  getProtocolCapabilities,
  getProviderDecisionModels,
  getPurposeCapability,
  hasAnyDecisionModelSource,
  inferDecisionProtocolForModel,
  isDecisionProtocol,
  isDecisionPurpose,
  isProviderModelCompatibleWithPurpose,
  isProviderProtocol,
  mergeModelIds,
  parseModelIds,
  partitionProvidersForPurpose,
  redactDiagnosticText,
  resolveDecisionReadiness,
  resolveModelCapability,
  resolveSingleOwnerWriteTarget,
} from './providerProtocolHelpers.ts';
import type {
  ModelRoute,
  ModelRouteTestResult,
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

test('getPurposeCapability routes decision_default / air_judge_a / air_judge_b exclusively to decision', () => {
  assert.deepEqual([...DECISION_PURPOSES], ['decision_default', 'air_judge_a', 'air_judge_b']);
  assert.equal(DECISION_CAPABILITY_SCOPE_LABEL, '专职决策模型（读空气 / 质检 / 门控）');
  assert.equal(isDecisionPurpose('decision_default'), true);
  assert.equal(isDecisionPurpose('air_judge_a'), true);
  assert.equal(isDecisionPurpose('air_judge_b'), true);
  assert.equal(isDecisionPurpose('utility_default'), false);
  assert.equal(isDecisionPurpose('persona_judge'), false);
  assert.equal(getPurposeCapability('decision_default'), 'decision');
  assert.equal(getPurposeCapability('air_judge_a'), 'decision');
  assert.equal(getPurposeCapability('air_judge_b'), 'decision');
  assert.equal(getPurposeCapability('embedding'), 'embedding');
  assert.equal(getPurposeCapability('rerank'), 'rerank');
  assert.equal(getPurposeCapability('chat_main'), 'chat');
  assert.equal(getPurposeCapability('utility_default'), 'chat');
  assert.equal(getPurposeCapability('schedule_planner'), 'chat');
  assert.equal(getPurposeCapability('persona_judge'), 'chat');
});

test('decision_default shares full protocol inference, compatibility, and provider partitioning with air_judge_*', () => {
  // Compatibility & inference for decision_default
  assert.equal(isProviderModelCompatibleWithPurpose('decision_gemini', 'custom-dec', 'decision_default'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('decision_systemone', 'custom-jev', 'decision_default'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_responses', 'gemini-decision-2', 'decision_default'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_chat', 'jev-latest', 'decision_default'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('gemini_native', 'gemini-decision-2', 'decision_default'), true);
  assert.equal(isProviderModelCompatibleWithPurpose('gemini_native', 'jev-latest', 'decision_default'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_chat', 'gpt-4o-mini', 'decision_default'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_embeddings', 'gemini-decision-2', 'decision_default'), false);
  assert.equal(isProviderModelCompatibleWithPurpose('openai_rerank', null, 'decision_default'), false);

  const list = [
    makeProvider('chat-only', 'openai_chat', { models: ['gpt-4o-mini'] }),
    makeProvider('emb', 'openai_embeddings', { models: ['bge-m3'] }),
    makeProvider('relay-dec', 'openai_responses', { models: ['gpt-4o', 'gemini-decision-2'] }),
    makeProvider('dgem', 'decision_gemini', { models: ['gemini-decision-2'] }),
    makeProvider('sys1', 'decision_systemone', { models: ['jev-latest'] }),
  ];
  const res = partitionProvidersForPurpose(list, 'decision_default', 'dgem');
  assert.deepEqual(
    res.groups.map((g) => [g.key, g.label, ids(g.providers)]),
    [
      ['dedicated', '专用 · 决策模型', ['dgem', 'sys1']],
      ['compatible', '通用兼容', ['relay-dec', 'chat-only']],
    ],
  );
  assert.equal(res.mismatch, null);
  assert.equal(partitionProvidersForPurpose(list, 'decision_default', 'emb').mismatch?.id, 'emb');
});

test('hasAnyDecisionModelSource detects dedicated providers or saved decision models on general providers', () => {
  assert.equal(hasAnyDecisionModelSource([]), false);
  assert.equal(
    hasAnyDecisionModelSource([
      makeProvider('chat', 'openai_chat', { models: ['gpt-4o', 'claude-3.5-sonnet'] }),
      makeProvider('gem', 'gemini_native', { models: ['gemini-2.5-flash', 'jev-latest'] }),
    ]),
    false,
  );
  assert.equal(
    hasAnyDecisionModelSource([
      makeProvider('chat', 'openai_chat', { models: ['gpt-4o'] }),
      makeProvider('dgem', 'decision_gemini', { models: [] }),
    ]),
    true,
  );
  assert.equal(
    hasAnyDecisionModelSource([
      makeProvider('relay', 'openai_responses', { models: ['gpt-4o', 'gemini-decision-2'] }),
    ]),
    true,
  );
  // Multi-key general provider only counts enabled groups
  assert.equal(
    hasAnyDecisionModelSource([
      makeProvider('mk', 'openai_chat', {
        models: ['gemini-decision-2'],
        key_groups: [makeGroup('g1', ['gemini-decision-2'], false)],
      }),
    ]),
    false,
  );
  assert.equal(
    hasAnyDecisionModelSource([
      makeProvider('mk', 'openai_chat', {
        models: [],
        key_groups: [makeGroup('g1', ['jev-latest'], true)],
      }),
    ]),
    true,
  );
});

test('resolveDecisionReadiness mirrors backend decision_default -> air_judge_a -> air_judge_b precedence', () => {
  const dgem = makeProvider('dgem', 'decision_gemini', { name: 'Gemini Dec', models: ['gemini-decision-2'] });
  const relay = makeProvider('relay', 'openai_responses', { name: 'Relay', models: ['gemini-decision-2', 'gpt-4o'] });
  const disabledProv = makeProvider('off', 'decision_systemone', { name: 'Off', enabled: false });

  const makeRoute = (purpose: ModelRoute['purpose'], provider_id: string | null, model_id: string | null): ModelRoute => ({
    purpose,
    provider_id,
    model_id,
  });

  // 1. No decision routes configured
  assert.deepEqual(resolveDecisionReadiness({}, [dgem, relay]), {
    ready: false,
    sourcePurpose: null,
    providerName: null,
    modelId: null,
    decisionProtocol: null,
    hasDisabledOrInvalidBinding: false,
  });

  // 2. decision_default active takes precedence
  assert.deepEqual(
    resolveDecisionReadiness(
      {
        decision_default: makeRoute('decision_default', 'dgem', 'gemini-decision-2'),
        air_judge_a: makeRoute('air_judge_a', 'relay', 'gemini-decision-2'),
      },
      [dgem, relay],
    ),
    {
      ready: true,
      sourcePurpose: 'decision_default',
      providerName: 'Gemini Dec',
      modelId: 'gemini-decision-2',
      decisionProtocol: 'decision_gemini',
      hasDisabledOrInvalidBinding: false,
    },
  );

  // 3. Legacy air_judge_a fallback when decision_default is empty
  assert.deepEqual(
    resolveDecisionReadiness(
      {
        decision_default: makeRoute('decision_default', null, null),
        air_judge_a: makeRoute('air_judge_a', 'relay', 'gemini-decision-2'),
      },
      [dgem, relay],
    ),
    {
      ready: true,
      sourcePurpose: 'air_judge_a',
      providerName: 'Relay',
      modelId: 'gemini-decision-2',
      decisionProtocol: 'decision_gemini',
      hasDisabledOrInvalidBinding: false,
    },
  );

  // 4. Disabled provider or non-decision model on general provider is NOT ready
  assert.deepEqual(
    resolveDecisionReadiness(
      {
        decision_default: makeRoute('decision_default', 'off', 'jev-latest'),
        air_judge_a: makeRoute('air_judge_a', 'relay', 'gpt-4o'),
      },
      [disabledProv, relay],
    ),
    {
      ready: false,
      sourcePurpose: null,
      providerName: null,
      modelId: null,
      decisionProtocol: null,
      hasDisabledOrInvalidBinding: true,
    },
  );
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

test('formatModelTestFailureDiagnostic preserves full error without 48-char truncation and redacts secrets', () => {
  const longError =
    'Upstream rejected decision payload because model "gemini-decision-2" is not enabled on this project quota (region=us-central1, code=PERMISSION_DENIED)';
  const diag = formatModelTestFailureDiagnostic(
    makeResult({
      ok: false,
      mode: 'decision',
      status_code: 403,
      error: `${longError} Bearer sk-secret-token-123456`,
      endpoint_url: 'https://generativelanguage.googleapis.com/v1beta/decisions?key=AIzaFakeSecret123&alt=json',
    }),
  );
  assert.equal(diag.statusLabel, 'HTTP 403');
  assert.ok(diag.errorText.includes(longError), 'must preserve full untruncated error message');
  assert.ok(!diag.errorText.includes('sk-secret-token-123456'), 'must redact Bearer tokens');
  assert.ok(diag.errorText.includes('Bearer ***'));
  assert.equal(
    diag.endpointUrl,
    'https://generativelanguage.googleapis.com/v1beta/decisions?key=***&alt=json',
  );
  assert.ok(diag.summary.startsWith('HTTP 403 · '));

  // Network/timeout error without status code uses fallback text when error/message empty
  const netDiag = formatModelTestFailureDiagnostic({
    ok: false,
    status_code: null,
    error: null,
    message: null,
    endpoint_url: '  ',
  });
  assert.equal(netDiag.statusLabel, null);
  assert.equal(netDiag.endpointUrl, null);
  assert.match(netDiag.errorText, /连通失败/);
  assert.equal(redactDiagnosticText('plain error without secrets'), 'plain error without secrets');
});

test('extractModelTestWarning surfaces disabled-provider notices from warning, provider_enabled, or unified message', () => {
  // 1. Explicit warning + provider_enabled=false from route-level test_decision
  assert.equal(
    extractModelTestWarning({
      ok: true,
      purpose: 'decision_default',
      provider_enabled: false,
      warning: '该供应商当前已停用，启用后才会参与运行期决策路由',
      message: '已连通 · 85 ms（noul=0.92） · 注意：该供应商当前已停用，启用后才会生效',
    }),
    '该供应商当前已停用，启用后才会参与运行期决策路由',
  );

  // 2. Fallback when only provider_enabled=false is provided
  assert.equal(
    extractModelTestWarning({
      ok: true,
      purpose: 'decision_default',
      provider_enabled: false,
      message: '已连通 · 85 ms',
    }),
    '该供应商当前已停用，启用后才会参与运行期路由',
  );

  // 3. Unified single-model test payload carrying disabled notice in `message`
  assert.equal(
    extractModelTestWarning(
      makeResult({
        ok: true,
        mode: 'decision',
        message: '已连通 · 90 ms（noul=0.95） · 注意：该供应商当前已停用，启用后才会生效',
      }),
    ),
    '该供应商当前已停用，启用后才会生效',
  );

  // 4. Normal enabled provider returns null
  assert.equal(
    extractModelTestWarning(
      makeResult({
        ok: true,
        mode: 'decision',
        message: '已连通 · 90 ms（noul=0.95）',
      }),
    ),
    null,
  );

  // 5. Redacts accidental secrets in warning text
  assert.equal(
    extractModelTestWarning({
      ok: true,
      warning: '该供应商已停用 Bearer sk-topsecret123',
    }),
    '该供应商已停用 Bearer ***',
  );
});

test('formatRouteTestSuccessBadge formats decision_default, embedding, and rerank route tests', () => {
  const decResult: ModelRouteTestResult = {
    ok: true,
    purpose: 'decision_default',
    provider_id: 'p1',
    model_id: 'gemini-decision-2',
    protocol: 'decision_gemini',
    endpoint_url: 'https://example.test/v1beta/decisions',
    reply_preview: 'noul=0.95',
    latency_ms: 142.3,
  };
  assert.equal(formatRouteTestSuccessBadge(decResult), '✓ noul=0.95 · 142ms');

  const embResult: ModelRouteTestResult = {
    ok: true,
    purpose: 'embedding',
    dimensions: 1536,
    latency_ms: 88,
  };
  assert.equal(formatRouteTestSuccessBadge(embResult), '✓ 1536维 · 88ms');

  const rerankResult: ModelRouteTestResult = {
    ok: true,
    purpose: 'rerank',
    top_score: 0.912,
    latency_ms: 63,
  };
  assert.equal(formatRouteTestSuccessBadge(rerankResult), '✓ 首项 0.91 · 63ms');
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
