import assert from 'node:assert/strict';
import test from 'node:test';
import {
  TRACE_PURPOSE_FILTERS,
  buildTraceFilterQuery,
  extractDecisionViewModel,
  formatDecisionDropdownPreview,
  formatTracePurposeLabel,
  isDecisionTrace,
  resolveLlmStatsOverview,
} from './decisionTraceHelpers.ts';
import type { LlmCallTrace, LlmStatsResponse } from './types.ts';

function makeTrace(overrides: Partial<LlmCallTrace> = {}): LlmCallTrace {
  return {
    id: 'tr_test_001',
    purpose: 'decision_default',
    character_id: null,
    provider_id: 'prov_dec',
    model_id: 'gemini-decision-2',
    manifest: {},
    wire_request: {},
    wire_response_meta: {},
    status: 'ok',
    created_at: '2026-04-20T08:00:00Z',
    ...overrides,
  };
}

test('isDecisionTrace detects manifest.mode === decision, answers presence, and decision protocols', () => {
  assert.equal(isDecisionTrace(null), false);
  assert.equal(isDecisionTrace(undefined), false);

  const chatTrace = makeTrace({
    purpose: 'chat_main',
    model_id: 'gpt-4o',
    manifest: { channel: 'in_person', slots: [{ slot_key: 'persona', chars: 120 }] },
    wire_request: { protocol: 'openai_chat', body: { messages: [] } },
    wire_response_meta: { latency_ms: 900 },
  });
  assert.equal(isDecisionTrace(chatTrace), false);

  const modeDecision = makeTrace({
    manifest: { mode: 'decision', task: 'persona_judge' },
    wire_response_meta: {},
  });
  assert.equal(isDecisionTrace(modeDecision), true);

  const answersOnly = makeTrace({
    purpose: 'air_judge_a',
    manifest: {},
    wire_response_meta: {
      answers: {
        should_reply: { type: 'noul', noul: 0.82 },
      },
    },
  });
  assert.equal(isDecisionTrace(answersOnly), true);

  const protocolOnly = makeTrace({
    manifest: {},
    wire_request: { protocol: 'decision_systemone' },
    wire_response_meta: {},
  });
  assert.equal(isDecisionTrace(protocolOnly), true);
});

test('extractDecisionViewModel parses SystemOne trace with state, noul/choice/score, and probabilities', () => {
  const trace = makeTrace({
    id: 'tr_sys1_01',
    purpose: 'air_judge_a',
    model_id: 'jev-latest',
    manifest: {
      mode: 'decision',
      protocol: 'decision_systemone',
      provider_protocol: 'openai_responses',
      task: 'air_round_select',
      trigger_context: 'user_message',
      question_ids: ['should_reply', 'speaker', 'warmth'],
      slots: [
        {
          slot_key: 'air_decision_state',
          chars: 18,
          rendered_text: 'legacy slot backup',
        },
      ],
    },
    wire_request: {
      url: 'https://relay.example.test/v1/systemone',
      method: 'POST',
      protocol: 'decision_systemone',
      body: {
        model: 'jev-latest',
        state: '  房间：客厅\n用户说：今天去海边吗？  ',
        questions: {
          should_reply: {
            type: 'noul',
            instructions: '是否需要有角色立刻回复？',
          },
          speaker: {
            type: 'choice',
            instructions: '选出最适合接话的角色',
            criteria: {
              char_a: '活泼爱出门',
              char_b: '安静看书',
              none: '暂不发言',
            },
          },
          warmth: {
            type: 'score',
            instructions: '对话暖意评分 (0-10)',
          },
        },
      },
    },
    wire_response_meta: {
      protocol: 'decision_systemone',
      status_code: 200,
      latency_ms: 412.6,
      attempt_role: 'primary',
      usage: {
        input_tokens: 320,
        output_tokens: 18,
        cached_tokens: 64,
        total_tokens: 338,
      },
      answers: {
        should_reply: { type: 'noul', noul: 0.8734 },
        speaker: {
          type: 'choice',
          choice: 'char_a',
          confidence: 0.91,
          probabilities: {
            char_b: 0.145,
            none: 0.055,
            char_a: 0.8,
          },
        },
        warmth: { type: 'score', score: 8.5, confidence: 0.76 },
      },
    },
  });

  const vm = extractDecisionViewModel(trace);
  assert.equal(vm.protocol, 'decision_systemone');
  assert.equal(vm.protocolShortLabel, 'SystemOne');
  assert.equal(vm.protocolLabel, '决策 · SystemOne');
  assert.equal(vm.protocolEndpointHint, '/systemone');
  assert.equal(vm.providerProtocol, 'openai_responses');
  assert.equal(vm.task, 'air_round_select');
  assert.equal(vm.triggerContext, 'user_message');
  assert.equal(vm.latencyMs, 412.6);
  assert.equal(vm.statusCode, 200);
  assert.equal(vm.endpointUrl, 'https://relay.example.test/v1/systemone');
  assert.deepEqual(vm.usage, {
    input_tokens: 320,
    output_tokens: 18,
    cached_tokens: 64,
    total_tokens: 338,
    has_usage: true,
  });

  // Verbatim state preserved without trimming
  assert.equal(vm.stateSource, 'state');
  assert.equal(vm.stateText, '  房间：客厅\n用户说：今天去海边吗？  ');
  assert.equal(vm.stateChars, '  房间：客厅\n用户说：今天去海边吗？  '.length);

  // Questions
  assert.equal(vm.questions.length, 3);
  assert.equal(vm.questions[0].qid, 'should_reply');
  assert.equal(vm.questions[0].type, 'noul');
  assert.deepEqual(vm.questions[1].criteria, [
    { key: 'char_a', description: '活泼爱出门' },
    { key: 'char_b', description: '安静看书' },
    { key: 'none', description: '暂不发言' },
  ]);

  // Answers align with questions order; probabilities sorted descending
  assert.equal(vm.answers.length, 3);
  assert.equal(vm.answers[0].qid, 'should_reply');
  assert.equal(vm.answers[0].noul, 0.8734);
  assert.equal(vm.answers[0].noulPercent, 87.3);

  assert.equal(vm.answers[1].qid, 'speaker');
  assert.equal(vm.answers[1].choice, 'char_a');
  assert.equal(vm.answers[1].choiceDescription, '活泼爱出门');
  assert.equal(vm.answers[1].confidencePercent, 91);
  assert.deepEqual(
    vm.answers[1].probabilities.map((p) => [p.label, p.percent, p.isSelected]),
    [
      ['char_a', 80, true],
      ['char_b', 14.5, false],
      ['none', 5.5, false],
    ],
  );

  assert.equal(vm.answers[2].qid, 'warmth');
  assert.equal(vm.answers[2].score, 8.5);
  assert.equal(vm.answers[2].confidencePercent, 76);

  assert.equal(vm.isOk, true);
  assert.equal(vm.isError, false);
  assert.equal(vm.isAborted, false);
});

test('extractDecisionViewModel parses Gemini Decisions trace with input field, no manifest.slots, and list probabilities', () => {
  const trace = makeTrace({
    id: 'tr_gem_01',
    purpose: 'decision_default',
    character_id: 'char_01',
    model_id: 'gemini-decision-2',
    manifest: {
      mode: 'decision',
      protocol: 'decision_gemini',
      task: 'persona_judge',
      question_ids: ['in_character', 'tone_choice'],
      // No slots field at all (new decision trace shape)
    },
    wire_request: {
      url: 'https://generativelanguage.example.test/v1beta/decisions',
      method: 'POST',
      protocol: 'decision_gemini',
      body: {
        model: 'gemini-decision-2',
        input: '角色草稿：晚上好，一起看海吗？',
        questions: {
          in_character: {
            type: 'noul',
            instructions: '草稿是否符合人设？',
          },
          tone_choice: {
            type: 'choice',
            instructions: '选择语气分类',
            criteria: ['warm', 'cold', 'neutral'],
          },
        },
      },
    },
    wire_response_meta: {
      protocol: 'decision_gemini',
      status_code: 200,
      latency_ms: 280,
      usage: {
        promptTokenCount: 150,
        candidatesTokenCount: 0,
        cachedContentTokenCount: 0,
      },
      answers: {
        in_character: { type: 'noul', noul: 0 },
        tone_choice: {
          type: 'choice',
          choice: 'neutral',
          probabilities: [0.1, 0.25, 0.65],
        },
      },
    },
  });

  const vm = extractDecisionViewModel(trace);
  assert.equal(vm.protocol, 'decision_gemini');
  assert.equal(vm.protocolShortLabel, 'Gemini');
  assert.equal(vm.protocolLabel, '决策 · Gemini');
  assert.equal(vm.protocolEndpointHint, '/v1beta/decisions');
  assert.equal(vm.stateSource, 'input');
  assert.equal(vm.stateText, '角色草稿：晚上好，一起看海吗？');
  assert.deepEqual(vm.usage, {
    input_tokens: 150,
    output_tokens: 0,
    cached_tokens: 0,
    total_tokens: 150,
    has_usage: true,
  });

  // Zero noul must not be dropped as falsy
  assert.equal(vm.answers[0].noul, 0);
  assert.equal(vm.answers[0].noulPercent, 0);

  // List criteria + list probabilities mapped by index and sorted descending
  assert.deepEqual(
    vm.answers[1].probabilities.map((p) => [p.label, p.percent, p.isSelected]),
    [
      ['neutral', 65, true],
      ['cold', 25, false],
      ['warm', 10, false],
    ],
  );
  assert.equal(vm.answers[1].choiceDescription, null);
});

test('extractDecisionViewModel handles error, aborted, and fallback states cleanly', () => {
  const errTrace = makeTrace({
    id: 'tr_err_01',
    status: 'error',
    manifest: { mode: 'decision', protocol: 'decision_gemini', task: 'post_turn' },
    wire_request: {
      url: 'https://api.example.test/v1beta/decisions',
      body: { input: 'scene state', questions: { q1: { type: 'noul', instructions: 'check?' } } },
    },
    wire_response_meta: {
      protocol: 'decision_gemini',
      status_code: 503,
      latency_ms: 1420,
      error_code: 'ERR_DECISION_UPSTREAM_HTTP',
      error: '决策模型上游返回 HTTP 503: Service Unavailable',
      fallback_triggered: true,
    },
  });
  const errVm = extractDecisionViewModel(errTrace);
  assert.equal(errVm.isError, true);
  assert.equal(errVm.isAborted, false);
  assert.equal(errVm.isOk, false);
  assert.equal(errVm.errorCode, 'ERR_DECISION_UPSTREAM_HTTP');
  assert.equal(errVm.statusCode, 503);
  assert.equal(errVm.fallbackTriggered, true);
  assert.equal(errVm.fallbackUsed, false);
  assert.equal(errVm.answers.length, 0);
  assert.equal(errVm.questions.length, 1);

  const abortedTrace = makeTrace({
    id: 'tr_abort_01',
    status: 'aborted',
    manifest: { mode: 'decision', protocol: 'decision_systemone', task: 'air_followup' },
    wire_request: {
      url: 'https://api.example.test/systemone',
      body: { state: 'cancelled state' },
    },
    wire_response_meta: {
      protocol: 'decision_systemone',
      latency_ms: 95,
      reason: 'cancelled',
    },
  });
  const abortVm = extractDecisionViewModel(abortedTrace);
  assert.equal(abortVm.isAborted, true);
  assert.equal(abortVm.isError, false);
  assert.equal(abortVm.abortReason, 'cancelled');
  assert.equal(abortVm.latencyMs, 95);

  const fbUsedTrace = makeTrace({
    id: 'tr_fb_01',
    status: 'ok',
    model_id: 'jev-latest',
    manifest: { mode: 'decision', protocol: 'decision_systemone' },
    wire_response_meta: {
      protocol: 'decision_systemone',
      latency_ms: 310,
      attempt_role: 'fallback',
      fallback_used: true,
      fallback_from_trace_id: 'tr_err_01',
      primary_model_id: 'gemini-decision-2',
      primary_error_code: 'ERR_DECISION_UPSTREAM_HTTP',
      answers: { q1: { type: 'noul', noul: 0.5 } },
    },
  });
  const fbVm = extractDecisionViewModel(fbUsedTrace);
  assert.equal(fbVm.fallbackUsed, true);
  assert.equal(fbVm.fallbackTriggered, false);
  assert.equal(fbVm.fallbackFromTraceId, 'tr_err_01');
  assert.equal(fbVm.primaryModelId, 'gemini-decision-2');
  assert.equal(fbVm.primaryErrorCode, 'ERR_DECISION_UPSTREAM_HTTP');
});

test('extractDecisionViewModel falls back to legacy air_decision_state slot when body omits state/input', () => {
  const legacyTrace = makeTrace({
    manifest: {
      mode: 'decision',
      slots: [{ slot_key: 'air_decision_state', rendered_text: 'legacy room text' }],
    },
    wire_request: { url: 'https://api.example.test/systemone', body: {} },
    wire_response_meta: { answers: { q1: { type: 'score', score: 0 } } },
  });
  const vm = extractDecisionViewModel(legacyTrace);
  assert.equal(vm.protocol, 'decision_systemone');
  assert.equal(vm.stateSource, 'manifest_slot');
  assert.equal(vm.stateText, 'legacy room text');
  assert.equal(vm.answers[0].score, 0);
});

test('formatTracePurposeLabel covers all registered purposes and unknown fallback', () => {
  const expected: Record<string, string> = {
    chat_main: '主对话',
    utility_default: '默认小模型',
    decision_default: '默认决策',
    air_judge_a: '读空气 A',
    air_judge_b: '读空气 B',
    schedule_planner: '日程规划',
    schedule_revisor: '日程改写',
    memory_summarizer: '记忆提炼',
    persona_judge: '人设审核',
    backstage: '幕后剧场',
    chat_image_prompt: '生图提示词',
    chat_assist: 'AI 帮写',
    embedding: '向量嵌入',
    rerank: '重排序',
  };
  for (const [purpose, label] of Object.entries(expected)) {
    assert.equal(formatTracePurposeLabel(purpose), label);
  }
  assert.equal(formatTracePurposeLabel('custom_route'), 'custom_route');
  assert.equal(formatTracePurposeLabel(''), '未知用途');
  assert.equal(formatTracePurposeLabel(null), '未知用途');
});

test('formatDecisionDropdownPreview summarizes latency, task, answers, error, and aborted traces', () => {
  const okTrace = makeTrace({
    manifest: { mode: 'decision', protocol: 'decision_gemini', task: 'persona_judge' },
    wire_response_meta: {
      latency_ms: 418.4,
      answers: {
        pass: { type: 'noul', noul: 0.92 },
        style: { type: 'choice', choice: 'warm', probabilities: { warm: 0.88, stiff: 0.12 } },
        extra: { type: 'score', score: 4.5 },
      },
    },
  });
  assert.equal(
    formatDecisionDropdownPreview(okTrace),
    'persona_judge · 418ms · pass=92%, style=warm(88%) +1',
  );

  const errTrace = makeTrace({
    status: 'error',
    manifest: { mode: 'decision', task: 'air_select' },
    wire_response_meta: { latency_ms: 1500, error_code: 'ERR_DECISION_NETWORK' },
  });
  assert.equal(
    formatDecisionDropdownPreview(errTrace),
    'air_select · 1500ms · 失败(ERR_DECISION_NETWORK)',
  );

  const abortedTrace = makeTrace({
    status: 'aborted',
    manifest: { mode: 'decision', task: 'air_followup' },
    wire_response_meta: { latency_ms: 120, reason: 'cancelled' },
  });
  assert.equal(formatDecisionDropdownPreview(abortedTrace), 'air_followup · 120ms · 已取消');
});

test('TRACE_PURPOSE_FILTERS and buildTraceFilterQuery map server-side mode & purpose_group filters', () => {
  const keys = TRACE_PURPOSE_FILTERS.map((f) => f.key);
  assert.ok(keys.includes('all'));
  assert.ok(keys.includes('decision'));
  assert.ok(keys.includes('proactive'));
  assert.ok(keys.includes('chat_main'));
  assert.ok(keys.includes('air_judge'));
  assert.ok(keys.includes('schedule'));
  assert.ok(keys.includes('memory'));

  assert.deepEqual(buildTraceFilterQuery('all'), { limit: 80 });
  assert.deepEqual(buildTraceFilterQuery('decision'), { mode: 'decision', limit: 80 });
  assert.deepEqual(buildTraceFilterQuery('proactive'), { purpose_group: 'proactive', limit: 80 });
  assert.deepEqual(buildTraceFilterQuery('chat_main'), { purpose_group: 'chat_main', limit: 80 });
  assert.deepEqual(buildTraceFilterQuery('air_judge', 120), {
    purpose_group: 'air_judge',
    limit: 120,
  });
});

test('resolveLlmStatsOverview separates chat vs decision stats and excludes aborted-only 0ms distortion', () => {
  const stats: LlmStatsResponse = {
    hours: 24,
    since: '2026-04-19T08:00:00Z',
    total: {
      call_count: 15,
      error_count: 1,
      aborted_count: 2,
      avg_latency_ms: 1200,
      prompt_tokens: 12000,
      completion_tokens: 2000,
      cached_tokens: 7200,
      cache_hit_ratio: 0.72,
    },
    routes: [],
    by_mode: {
      chat: {
        call_count: 6,
        error_count: 0,
        aborted_count: 0,
        avg_latency_ms: 2400,
        prompt_tokens: 10000,
        completion_tokens: 1950,
        cached_tokens: 7200,
        cache_hit_ratio: 0.72,
      },
      decision: {
        call_count: 9,
        error_count: 1,
        aborted_count: 2,
        avg_latency_ms: 480.5,
        prompt_tokens: 2000,
        completion_tokens: 50,
        cached_tokens: 0,
        cache_hit_ratio: 0,
      },
      retrieval: {
        call_count: 2,
        error_count: 0,
        aborted_count: 2,
        avg_latency_ms: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        cached_tokens: 0,
        cache_hit_ratio: 0,
      },
    },
  };

  const overview = resolveLlmStatsOverview(stats);
  assert.equal(overview.hasByMode, true);
  assert.equal(overview.total.abortedCount, 2);
  assert.equal(overview.chat.avgLatencyMs, 2400);
  assert.equal(overview.chat.cacheHitRatio, 0.72);
  assert.equal(overview.decision.callCount, 9);
  assert.equal(overview.decision.errorCount, 1);
  assert.equal(overview.decision.abortedCount, 2);
  assert.equal(overview.decision.avgLatencyMs, 480.5);
  // All retrieval calls aborted & latency 0 -> avgLatencyMs becomes null rather than misleading 0ms
  assert.equal(overview.retrieval.avgLatencyMs, null);
});

test('resolveLlmStatsOverview gracefully aggregates legacy stats without by_mode', () => {
  const legacyStats: LlmStatsResponse = {
    hours: 24,
    since: '2026-04-19T08:00:00Z',
    total: {
      call_count: 5,
      error_count: 0,
      avg_latency_ms: 1000,
      prompt_tokens: 5000,
      completion_tokens: 500,
      cached_tokens: 2500,
      cache_hit_ratio: 0.5,
    },
    routes: [
      {
        route_name: 'chat_main',
        call_count: 3,
        error_count: 0,
        avg_latency_ms: 1500,
        prompt_tokens: 4000,
        completion_tokens: 480,
        cached_tokens: 2500,
        cache_hit_ratio: 0.625,
      },
      {
        route_name: 'decision_default',
        call_count: 2,
        error_count: 0,
        avg_latency_ms: 250,
        prompt_tokens: 1000,
        completion_tokens: 20,
        cached_tokens: 0,
        cache_hit_ratio: 0,
      },
    ],
  };

  const overview = resolveLlmStatsOverview(legacyStats);
  assert.equal(overview.hasByMode, false);
  assert.equal(overview.chat.callCount, 3);
  assert.equal(overview.chat.avgLatencyMs, 1500);
  assert.equal(overview.chat.cacheHitRatio, 0.625);
  assert.equal(overview.decision.callCount, 2);
  assert.equal(overview.decision.avgLatencyMs, 250);
});

test('extractDecisionViewModel handles probability tie-break, bounds, signed scores, and missing body fallback', () => {
  const trace = makeTrace({
    manifest: {
      mode: 'decision',
      question_ids: ['tie_q', 'signed_score', 'clamped_noul'],
    },
    wire_request: {
      url: 'https://api.example.test/v1beta/decisions',
      // body intentionally omitted to test manifest.question_ids fallback
    },
    wire_response_meta: {
      latency_ms: -5,
      answers: {
        tie_q: {
          type: 'choice',
          choice: 'opt_b',
          probabilities: { opt_a: 0.5, opt_b: 0.5 },
        },
        signed_score: {
          type: 'score',
          score: -3.25,
          confidence: 1.5,
        },
        clamped_noul: {
          type: 'noul',
          noul: 1.2,
        },
        extra_qid: {
          noul: -0.1,
        },
      },
    },
  });

  const vm = extractDecisionViewModel(trace);
  assert.equal(vm.protocol, 'decision_gemini');
  assert.equal(vm.latencyMs, null);
  assert.equal(vm.stateText, null);
  assert.equal(vm.stateChars, 0);
  assert.deepEqual(
    vm.questions.map((q) => q.qid),
    ['tie_q', 'signed_score', 'clamped_noul'],
  );
  // Answers align with questions first, then extra_qid
  assert.deepEqual(
    vm.answers.map((a) => a.qid),
    ['tie_q', 'signed_score', 'clamped_noul', 'extra_qid'],
  );
  // Equal probabilities sort selected option first
  assert.deepEqual(
    vm.answers[0].probabilities.map((p) => [p.label, p.isSelected]),
    [
      ['opt_b', true],
      ['opt_a', false],
    ],
  );
  // Signed score preserved, confidence clamped to [0, 1]
  assert.equal(vm.answers[1].score, -3.25);
  assert.equal(vm.answers[1].confidencePercent, 100);
  // Out-of-bounds noul values clamped cleanly
  assert.equal(vm.answers[2].noulPercent, 100);
  assert.equal(vm.answers[3].type, 'noul');
  assert.equal(vm.answers[3].noulPercent, 0);
});

test('formatDecisionDropdownPreview bounds length and formats score/HTTP-only errors cleanly', () => {
  const scoreTrace = makeTrace({
    manifest: { mode: 'decision', task: 'mood_score' },
    wire_response_meta: {
      latency_ms: 90,
      answers: { warmth: { type: 'score', score: 7.256 } },
    },
  });
  assert.equal(formatDecisionDropdownPreview(scoreTrace), 'mood_score · 90ms · warmth=7.26');

  const httpErrTrace = makeTrace({
    status: 'error',
    manifest: { mode: 'decision' },
    wire_response_meta: { status_code: 429, latency_ms: 300 },
  });
  assert.equal(formatDecisionDropdownPreview(httpErrTrace), '300ms · 失败(HTTP 429)');

  const hugeTrace = makeTrace({
    manifest: { mode: 'decision', task: 'very_long_task_name_'.repeat(6) },
    wire_response_meta: {
      latency_ms: 500,
      answers: { long_question_identifier: { type: 'choice', choice: 'long_choice_value' } },
    },
  });
  const preview = formatDecisionDropdownPreview(hugeTrace);
  assert.ok(preview.length <= 88, `expected <= 88 chars, got ${preview.length}`);
  assert.ok(preview.endsWith('…'));
});

test('resolveLlmStatsOverview handles zero-chat / decision-only stats without misleading 0ms or 0% cache', () => {
  const stats: LlmStatsResponse = {
    hours: 24,
    since: '2026-04-19T08:00:00Z',
    total: {
      call_count: 4,
      error_count: 0,
      aborted_count: 1,
      avg_latency_ms: 350,
      prompt_tokens: 800,
      completion_tokens: 40,
      cached_tokens: 0,
      cache_hit_ratio: 0,
    },
    routes: [],
    by_mode: {
      chat: {
        call_count: 0,
        error_count: 0,
        aborted_count: 0,
        avg_latency_ms: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        cached_tokens: 0,
        cache_hit_ratio: 0,
      },
      decision: {
        call_count: 4,
        error_count: 0,
        aborted_count: 1,
        avg_latency_ms: 350,
        prompt_tokens: 800,
        completion_tokens: 40,
        cached_tokens: 0,
        cache_hit_ratio: 0,
      },
    },
  };

  const overview = resolveLlmStatsOverview(stats);
  assert.equal(overview.chat.callCount, 0);
  assert.equal(overview.chat.avgLatencyMs, null);
  assert.equal(overview.chat.cacheHitRatio, null);
  assert.equal(overview.decision.callCount, 4);
  assert.equal(overview.decision.abortedCount, 1);
  assert.equal(overview.decision.avgLatencyMs, 350);
});
