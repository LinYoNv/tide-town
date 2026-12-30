/**
 * Pure, DOM-free helpers for inspecting decision-model traces (`mode === 'decision'`),
 * building server-side trace filter queries, formatting route/purpose labels, and
 * summarizing `by_mode` LLM call statistics for PromptInspectorPage.
 */
import type { LlmCallTrace, LlmStatsBucket, LlmStatsResponse } from './types';

export type TracePurposeFilter =
  | 'all'
  | 'decision'
  | 'chat_main'
  | 'air_judge'
  | 'proactive'
  | 'schedule'
  | 'memory';

export interface TraceFilterOption {
  key: TracePurposeFilter;
  label: string;
}

export const TRACE_PURPOSE_FILTERS: readonly TraceFilterOption[] = [
  { key: 'all', label: '全部' },
  { key: 'decision', label: '全部决策' },
  { key: 'chat_main', label: '主对话 (chat_main)' },
  { key: 'air_judge', label: '读空气 (air_judge)' },
  { key: 'proactive', label: '人设/主动' },
  { key: 'schedule', label: '日程 (schedule)' },
  { key: 'memory', label: '记忆 (memory)' },
];

export interface TraceListQueryParams {
  mode?: string;
  purpose_group?: string;
  limit: number;
}

export type DecisionProtocolKind = 'decision_systemone' | 'decision_gemini' | 'unknown';

export interface DecisionTraceUsage {
  input_tokens: number | null;
  output_tokens: number | null;
  cached_tokens: number | null;
  total_tokens: number | null;
  has_usage: boolean;
}

export interface DecisionQuestionCriterion {
  key: string;
  description: string | null;
}

export interface DecisionQuestionItem {
  qid: string;
  type: 'noul' | 'choice' | 'score' | string;
  instructions: string;
  criteria: DecisionQuestionCriterion[];
}

export interface DecisionAnswerProbabilityItem {
  label: string;
  probability: number;
  percent: number;
  isSelected: boolean;
}

export interface DecisionAnswerItem {
  qid: string;
  type: 'noul' | 'choice' | 'score' | string;
  noul: number | null;
  noulPercent: number | null;
  choice: string | null;
  choiceDescription: string | null;
  probabilities: DecisionAnswerProbabilityItem[];
  score: number | null;
  confidence: number | null;
  confidencePercent: number | null;
}

export interface DecisionTraceViewModel {
  protocol: DecisionProtocolKind;
  rawProtocol: string | null;
  providerProtocol: string | null;
  protocolLabel: string;
  protocolShortLabel: string;
  protocolEndpointHint: string | null;
  task: string | null;
  triggerContext: string | null;
  latencyMs: number | null;
  statusCode: number | null;
  usage: DecisionTraceUsage;
  endpointUrl: string | null;
  httpMethod: string;
  questions: DecisionQuestionItem[];
  answers: DecisionAnswerItem[];
  stateText: string | null;
  stateSource: 'state' | 'input' | 'manifest_slot' | null;
  stateChars: number;
  status: string;
  isOk: boolean;
  isError: boolean;
  isAborted: boolean;
  abortReason: string | null;
  errorCode: string | null;
  errorType: string | null;
  errorMessage: string | null;
  attemptRole: string | null;
  fallbackUsed: boolean;
  fallbackTriggered: boolean;
  fallbackFromTraceId: string | null;
  primaryModelId: string | null;
  primaryErrorCode: string | null;
}

export interface LlmStatsModeSummary {
  callCount: number;
  errorCount: number;
  abortedCount: number;
  effectiveLatencyCalls: number;
  avgLatencyMs: number | null;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
  cacheHitRatio: number | null;
}

export interface LlmStatsOverview {
  hasByMode: boolean;
  total: LlmStatsModeSummary;
  chat: LlmStatsModeSummary;
  decision: LlmStatsModeSummary;
  retrieval: LlmStatsModeSummary;
}

const DECISION_PURPOSE_SET = new Set(['decision_default', 'air_judge_a', 'air_judge_b']);
const RETRIEVAL_PURPOSE_SET = new Set(['embedding', 'rerank']);

function isPlainRecord(val: unknown): val is Record<string, unknown> {
  return Boolean(val) && typeof val === 'object' && !Array.isArray(val);
}

function asTrimmedString(val: unknown): string | null {
  if (typeof val !== 'string') return null;
  const trimmed = val.trim();
  return trimmed ? trimmed : null;
}

function asFiniteNumber(val: unknown): number | null {
  if (typeof val === 'boolean' || val === null || val === undefined) return null;
  if (typeof val === 'number') {
    return Number.isFinite(val) ? val : null;
  }
  if (typeof val === 'string') {
    const trimmed = val.trim();
    if (!trimmed) return null;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function asNonNegativeNumber(val: unknown): number | null {
  const num = asFiniteNumber(val);
  return num !== null && num >= 0 ? num : null;
}

function asNonNegativeInt(val: unknown): number | null {
  const num = asNonNegativeNumber(val);
  return num !== null ? Math.round(num) : null;
}

function clampUnitProbability(val: number): number {
  if (!Number.isFinite(val)) return 0;
  return Math.max(0, Math.min(1, val));
}

function toPercent(prob: number): number {
  return Math.round(clampUnitProbability(prob) * 1000) / 10;
}

function formatCompactScore(val: number): string {
  if (Number.isInteger(val)) return String(val);
  const rounded = Math.round(val * 100) / 100;
  return String(rounded);
}

function truncateEllipsis(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  return `${text.slice(0, Math.max(1, maxLen - 1)).trimEnd()}…`;
}

/**
 * Identify whether an `LlmCallTrace` represents a dedicated decision-model invocation.
 *
 * Matches `manifest.mode === 'decision'` or the presence of structured `wire_response_meta.answers`.
 */
export function isDecisionTrace(trace: LlmCallTrace | null | undefined): boolean {
  if (!trace) return false;
  if (trace.manifest?.mode === 'decision') return true;
  if (isPlainRecord(trace.wire_response_meta?.answers)) return true;
  const proto =
    asTrimmedString(trace.manifest?.protocol) ??
    asTrimmedString(trace.wire_response_meta?.protocol) ??
    asTrimmedString(trace.wire_request?.protocol);
  return proto === 'decision_systemone' || proto === 'decision_gemini';
}

/**
 * Human-readable Chinese label for every route purpose (including `decision_default`,
 * `air_judge_a/b`, `persona_judge`, `embedding`, `rerank`, and utility/chat routes).
 */
export function formatTracePurposeLabel(purpose: string | null | undefined): string {
  const clean = typeof purpose === 'string' ? purpose.trim() : '';
  if (!clean) return '未知用途';
  switch (clean) {
    case 'chat_main':
      return '主对话';
    case 'utility_default':
      return '默认小模型';
    case 'decision_default':
      return '默认决策';
    case 'air_judge_a':
      return '读空气 A';
    case 'air_judge_b':
      return '读空气 B';
    case 'schedule_planner':
      return '日程规划';
    case 'schedule_revisor':
      return '日程改写';
    case 'memory_summarizer':
      return '记忆提炼';
    case 'persona_judge':
      return '人设审核';
    case 'backstage':
      return '幕后剧场';
    case 'chat_image_prompt':
      return '生图提示词';
    case 'chat_assist':
      return 'AI 帮写';
    case 'embedding':
      return '向量嵌入';
    case 'rerank':
      return '重排序';
    default:
      return clean;
  }
}

/**
 * Build server-side query parameters for `GET /api/traces` from a UI filter key.
 */
export function buildTraceFilterQuery(
  filter: TracePurposeFilter,
  limit = 80,
): TraceListQueryParams {
  const safeLimit = Number.isFinite(limit) && limit > 0 ? Math.floor(limit) : 80;
  if (filter === 'all') {
    return { limit: safeLimit };
  }
  if (filter === 'decision') {
    return { mode: 'decision', limit: safeLimit };
  }
  return { purpose_group: filter, limit: safeLimit };
}

function resolveDecisionProtocol(
  rawProtocol: string | null,
  endpointUrl: string | null,
  body: Record<string, unknown> | null,
): {
  protocol: DecisionProtocolKind;
  protocolLabel: string;
  protocolShortLabel: string;
  protocolEndpointHint: string | null;
} {
  let kind: DecisionProtocolKind = 'unknown';
  if (rawProtocol === 'decision_systemone') {
    kind = 'decision_systemone';
  } else if (rawProtocol === 'decision_gemini') {
    kind = 'decision_gemini';
  } else if (endpointUrl) {
    const lowUrl = endpointUrl.toLowerCase();
    if (lowUrl.includes('/systemone')) {
      kind = 'decision_systemone';
    } else if (lowUrl.includes('/decisions')) {
      kind = 'decision_gemini';
    }
  }
  if (kind === 'unknown' && body) {
    if (typeof body.input === 'string' && typeof body.state !== 'string') {
      kind = 'decision_gemini';
    } else if (typeof body.state === 'string') {
      kind = 'decision_systemone';
    }
  }

  if (kind === 'decision_systemone') {
    return {
      protocol: 'decision_systemone',
      protocolLabel: '决策 · SystemOne',
      protocolShortLabel: 'SystemOne',
      protocolEndpointHint: '/systemone',
    };
  }
  if (kind === 'decision_gemini') {
    return {
      protocol: 'decision_gemini',
      protocolLabel: '决策 · Gemini',
      protocolShortLabel: 'Gemini',
      protocolEndpointHint: '/v1beta/decisions',
    };
  }
  return {
    protocol: 'unknown',
    protocolLabel: rawProtocol ? `决策 · ${rawProtocol}` : '决策协议',
    protocolShortLabel: rawProtocol ?? '决策协议',
    protocolEndpointHint: null,
  };
}

function extractDecisionUsage(meta: Record<string, unknown>): DecisionTraceUsage {
  const rawUsage = isPlainRecord(meta.usage) ? meta.usage : null;
  if (!rawUsage) {
    return {
      input_tokens: null,
      output_tokens: null,
      cached_tokens: null,
      total_tokens: null,
      has_usage: false,
    };
  }

  const nestedRaw = isPlainRecord(rawUsage.raw) ? rawUsage.raw : null;
  const promptDetails = isPlainRecord(rawUsage.prompt_tokens_details)
    ? rawUsage.prompt_tokens_details
    : null;
  const inputDetails = isPlainRecord(rawUsage.input_tokens_details)
    ? rawUsage.input_tokens_details
    : null;

  const pickInt = (...candidates: unknown[]): number | null => {
    for (const c of candidates) {
      const n = asNonNegativeInt(c);
      if (n !== null) return n;
    }
    return null;
  };

  const inputTokens = pickInt(
    rawUsage.input_tokens,
    rawUsage.prompt_tokens,
    rawUsage.total_input_tokens,
    rawUsage.totalInputTokens,
    rawUsage.initial_input_tokens,
    rawUsage.initialInputTokens,
    rawUsage.promptTokenCount,
    nestedRaw?.promptTokenCount,
  );
  const outputTokens = pickInt(
    rawUsage.output_tokens,
    rawUsage.completion_tokens,
    rawUsage.total_output_tokens,
    rawUsage.totalOutputTokens,
    rawUsage.outputTokens,
    rawUsage.candidatesTokenCount,
    nestedRaw?.candidatesTokenCount,
  );
  const cachedTokens = pickInt(
    rawUsage.cached_tokens,
    rawUsage.cachedContentTokenCount,
    promptDetails?.cached_tokens,
    inputDetails?.cached_tokens,
    rawUsage.prompt_cache_hit_tokens,
    rawUsage.cache_read_input_tokens,
    nestedRaw?.cachedContentTokenCount,
  );
  const rawTotalTokens = pickInt(
    rawUsage.total_tokens,
    rawUsage.totalTokens,
    rawUsage.totalTokenCount,
    nestedRaw?.totalTokenCount,
  );
  const totalTokens =
    rawTotalTokens !== null
      ? rawTotalTokens
      : inputTokens !== null
        ? inputTokens + (outputTokens ?? 0)
        : null;

  const hasUsage =
    inputTokens !== null ||
    outputTokens !== null ||
    cachedTokens !== null ||
    totalTokens !== null;

  return {
    input_tokens: inputTokens,
    output_tokens: outputTokens,
    cached_tokens: cachedTokens,
    total_tokens: totalTokens,
    has_usage: hasUsage,
  };
}

function normalizeCriteria(rawCriteria: unknown): DecisionQuestionCriterion[] {
  if (isPlainRecord(rawCriteria)) {
    return Object.entries(rawCriteria).map(([key, desc]) => ({
      key,
      description:
        typeof desc === 'string'
          ? desc
          : desc === null || desc === undefined
            ? null
            : String(desc),
    }));
  }
  if (Array.isArray(rawCriteria)) {
    return rawCriteria
      .map((item) => (typeof item === 'string' ? item : String(item ?? '')))
      .filter((s) => s.length > 0)
      .map((key) => ({ key, description: null }));
  }
  return [];
}

function extractQuestions(
  body: Record<string, unknown> | null,
  manifest: Record<string, unknown>,
): DecisionQuestionItem[] {
  const rawQuestions = body && isPlainRecord(body.questions) ? body.questions : null;
  if (rawQuestions) {
    return Object.entries(rawQuestions).map(([qid, rawSpec]) => {
      if (!isPlainRecord(rawSpec)) {
        return {
          qid,
          type: 'unknown',
          instructions: typeof rawSpec === 'string' ? rawSpec : '',
          criteria: [],
        };
      }
      const qType = asTrimmedString(rawSpec.type)?.toLowerCase() ?? 'unknown';
      const instructions =
        typeof rawSpec.instructions === 'string' ? rawSpec.instructions : '';
      return {
        qid,
        type: qType,
        instructions,
        criteria: normalizeCriteria(rawSpec.criteria),
      };
    });
  }

  // Fallback when wire_request.body.questions was absent/truncated
  const rawIds = Array.isArray(manifest.question_ids) ? manifest.question_ids : [];
  return rawIds
    .map((id) => (typeof id === 'string' ? id.trim() : ''))
    .filter((id) => id.length > 0)
    .map((qid) => ({
      qid,
      type: 'unknown',
      instructions: '',
      criteria: [],
    }));
}

function extractAnswerProbabilities(
  rawProbs: unknown,
  choice: string | null,
  question: DecisionQuestionItem | undefined,
): DecisionAnswerProbabilityItem[] {
  const items: Array<DecisionAnswerProbabilityItem & { _origIdx: number }> = [];

  if (isPlainRecord(rawProbs)) {
    Object.entries(rawProbs).forEach(([label, rawVal], idx) => {
      const num = asFiniteNumber(rawVal);
      if (num === null) return;
      const prob = clampUnitProbability(num);
      items.push({
        label,
        probability: prob,
        percent: toPercent(prob),
        isSelected: choice !== null && label === choice,
        _origIdx: idx,
      });
    });
  } else if (Array.isArray(rawProbs)) {
    rawProbs.forEach((rawVal, idx) => {
      const num = asFiniteNumber(rawVal);
      if (num === null) return;
      const prob = clampUnitProbability(num);
      const label = question?.criteria[idx]?.key ?? `#${idx + 1}`;
      items.push({
        label,
        probability: prob,
        percent: toPercent(prob),
        isSelected: choice !== null && label === choice,
        _origIdx: idx,
      });
    });
  }

  items.sort((a, b) => {
    if (b.probability !== a.probability) return b.probability - a.probability;
    if (a.isSelected !== b.isSelected) return a.isSelected ? -1 : 1;
    return a._origIdx - b._origIdx;
  });

  return items.map(({ _origIdx: _ignored, ...rest }) => rest);
}

function extractAnswers(
  meta: Record<string, unknown>,
  questions: DecisionQuestionItem[],
): DecisionAnswerItem[] {
  const rawAnswers = isPlainRecord(meta.answers) ? meta.answers : null;
  if (!rawAnswers) return [];

  const questionMap = new Map(questions.map((q) => [q.qid, q]));
  const orderedQids: string[] = [];
  const seen = new Set<string>();

  for (const q of questions) {
    if (Object.prototype.hasOwnProperty.call(rawAnswers, q.qid)) {
      orderedQids.push(q.qid);
      seen.add(q.qid);
    }
  }
  for (const qid of Object.keys(rawAnswers)) {
    if (!seen.has(qid)) {
      orderedQids.push(qid);
      seen.add(qid);
    }
  }

  return orderedQids.map((qid) => {
    const rawAns = rawAnswers[qid];
    const question = questionMap.get(qid);
    if (!isPlainRecord(rawAns)) {
      return {
        qid,
        type: question?.type ?? 'unknown',
        noul: null,
        noulPercent: null,
        choice: null,
        choiceDescription: null,
        probabilities: [],
        score: null,
        confidence: null,
        confidencePercent: null,
      };
    }

    const rawNoul = asFiniteNumber(rawAns.noul);
    const noul = rawNoul !== null ? clampUnitProbability(rawNoul) : null;
    const noulPercent = noul !== null ? toPercent(noul) : null;

    const choice =
      rawAns.choice !== undefined &&
      rawAns.choice !== null &&
      typeof rawAns.choice !== 'object' &&
      typeof rawAns.choice !== 'boolean'
        ? asTrimmedString(String(rawAns.choice))
        : null;

    const score = asFiniteNumber(rawAns.score);
    const rawConfidence = asFiniteNumber(rawAns.confidence);
    const confidence = rawConfidence !== null ? clampUnitProbability(rawConfidence) : null;
    const confidencePercent = confidence !== null ? toPercent(confidence) : null;

    const explicitType = asTrimmedString(rawAns.type)?.toLowerCase();
    let inferredType = explicitType ?? (question && question.type !== 'unknown' ? question.type : null);
    if (!inferredType) {
      if (noul !== null) inferredType = 'noul';
      else if (choice !== null) inferredType = 'choice';
      else if (score !== null) inferredType = 'score';
      else inferredType = 'unknown';
    }

    const matchedCriterion =
      choice !== null ? question?.criteria.find((c) => c.key === choice) : undefined;
    const choiceDescription = matchedCriterion?.description ?? null;
    const probabilities = extractAnswerProbabilities(rawAns.probabilities, choice, question);

    return {
      qid,
      type: inferredType,
      noul,
      noulPercent,
      choice,
      choiceDescription,
      probabilities,
      score,
      confidence,
      confidencePercent,
    };
  });
}

function extractStateText(
  body: Record<string, unknown> | null,
  trace: LlmCallTrace,
): { text: string | null; source: 'state' | 'input' | 'manifest_slot' | null } {
  // Preserve verbatim text (never .trim()). Prefer wire_request.body.state ?? wire_request.body.input.
  if (body && typeof body.state === 'string') {
    return { text: body.state, source: 'state' };
  }
  if (body && typeof body.input === 'string') {
    return { text: body.input, source: 'input' };
  }
  const legacySlot = trace.manifest?.slots?.find(
    (s) => s.slot_key === 'air_decision_state' && typeof s.rendered_text === 'string',
  );
  if (legacySlot && typeof legacySlot.rendered_text === 'string') {
    return { text: legacySlot.rendered_text, source: 'manifest_slot' };
  }
  return { text: null, source: null };
}

/**
 * Extract a strongly-typed, UI-ready view model from a decision-model `LlmCallTrace`.
 *
 * Compatible with both `decision_systemone` (`body.state`) and `decision_gemini` (`body.input`),
 * as well as traces with or without legacy `manifest.slots`, plus `error` / `aborted` / fallback states.
 */
export function extractDecisionViewModel(trace: LlmCallTrace): DecisionTraceViewModel {
  const manifest = isPlainRecord(trace.manifest) ? trace.manifest : {};
  const wireReq = isPlainRecord(trace.wire_request) ? trace.wire_request : {};
  const body = isPlainRecord(wireReq.body) ? wireReq.body : null;
  const meta = isPlainRecord(trace.wire_response_meta) ? trace.wire_response_meta : {};

  const endpointUrl = asTrimmedString(wireReq.url);
  const httpMethod = (asTrimmedString(wireReq.method) ?? 'POST').toUpperCase();

  const rawProtocol =
    asTrimmedString(manifest.protocol) ??
    asTrimmedString(meta.protocol) ??
    asTrimmedString(wireReq.protocol);
  const providerProtocol = asTrimmedString(manifest.provider_protocol);
  const protocolInfo = resolveDecisionProtocol(rawProtocol, endpointUrl, body);

  const task = asTrimmedString(manifest.task);
  const triggerContext = asTrimmedString(manifest.trigger_context);
  const latencyMs = asNonNegativeNumber(meta.latency_ms);
  const statusCode = asNonNegativeInt(meta.status_code);
  const usage = extractDecisionUsage(meta);

  const questions = extractQuestions(body, manifest);
  const answers = extractAnswers(meta, questions);
  const { text: stateText, source: stateSource } = extractStateText(body, trace);

  const status = asTrimmedString(trace.status) ?? 'ok';
  const abortReason = asTrimmedString(meta.reason);
  const isAborted = status === 'aborted' || abortReason === 'cancelled';
  const isError = !isAborted && status === 'error';
  const isOk = !isAborted && !isError && status === 'ok';

  const errorCode = asTrimmedString(meta.error_code);
  const errorType = asTrimmedString(meta.error_type);
  const errorMessage = asTrimmedString(meta.error);

  const attemptRole = asTrimmedString(meta.attempt_role);
  const fallbackUsed = meta.fallback_used === true;
  const fallbackTriggered = !fallbackUsed && meta.fallback_triggered === true;
  const fallbackFromTraceId = asTrimmedString(meta.fallback_from_trace_id);
  const primaryModelId =
    asTrimmedString(meta.primary_model_id) ?? asTrimmedString(meta.fallback_from_model);
  const primaryErrorCode = asTrimmedString(meta.primary_error_code);

  return {
    ...protocolInfo,
    rawProtocol,
    providerProtocol:
      providerProtocol && providerProtocol !== protocolInfo.protocol ? providerProtocol : null,
    task,
    triggerContext,
    latencyMs,
    statusCode,
    usage,
    endpointUrl,
    httpMethod,
    questions,
    answers,
    stateText,
    stateSource,
    stateChars: stateText !== null ? stateText.length : 0,
    status,
    isOk,
    isError,
    isAborted,
    abortReason,
    errorCode,
    errorType,
    errorMessage,
    attemptRole,
    fallbackUsed,
    fallbackTriggered,
    fallbackFromTraceId,
    primaryModelId,
    primaryErrorCode,
  };
}

function formatSingleAnswerCompact(ans: DecisionAnswerItem): string | null {
  if (ans.type === 'noul' && ans.noulPercent !== null) {
    return `${ans.qid}=${Math.round(ans.noulPercent)}%`;
  }
  if (ans.type === 'choice' && ans.choice !== null) {
    const selectedProb = ans.probabilities.find((p) => p.isSelected);
    if (selectedProb) {
      return `${ans.qid}=${ans.choice}(${Math.round(selectedProb.percent)}%)`;
    }
    return `${ans.qid}=${ans.choice}`;
  }
  if (ans.type === 'score' && ans.score !== null) {
    return `${ans.qid}=${formatCompactScore(ans.score)}`;
  }
  if (ans.noulPercent !== null) return `${ans.qid}=${Math.round(ans.noulPercent)}%`;
  if (ans.choice !== null) return `${ans.qid}=${ans.choice}`;
  if (ans.score !== null) return `${ans.qid}=${formatCompactScore(ans.score)}`;
  return null;
}

/**
 * Produce a concise, human-scannable summary for the trace history dropdown
 * (including task, latency, and core decision outcome).
 */
export function formatDecisionDropdownPreview(trace: LlmCallTrace): string {
  const vm = extractDecisionViewModel(trace);
  const parts: string[] = [];

  if (vm.task) {
    parts.push(vm.task);
  }
  if (vm.latencyMs !== null) {
    parts.push(`${Math.round(vm.latencyMs)}ms`);
  }

  if (vm.isAborted) {
    parts.push(vm.abortReason && vm.abortReason !== 'cancelled' ? `已取消(${vm.abortReason})` : '已取消');
  } else if (vm.isError) {
    if (vm.errorCode) {
      parts.push(`失败(${vm.errorCode})`);
    } else if (vm.statusCode !== null && vm.statusCode >= 400) {
      parts.push(`失败(HTTP ${vm.statusCode})`);
    } else if (vm.errorMessage) {
      parts.push(`失败: ${truncateEllipsis(vm.errorMessage, 28)}`);
    } else {
      parts.push('失败');
    }
  } else if (vm.answers.length > 0) {
    const compactItems = vm.answers
      .map(formatSingleAnswerCompact)
      .filter((x): x is string => x !== null);
    if (compactItems.length > 0) {
      const shown = compactItems.slice(0, 2).join(', ');
      const extra = compactItems.length > 2 ? ` +${compactItems.length - 2}` : '';
      parts.push(`${shown}${extra}`);
    } else {
      parts.push(`${vm.answers.length}题`);
    }
  } else {
    parts.push(vm.protocolShortLabel);
  }

  return truncateEllipsis(parts.join(' · '), 88);
}

function emptyStatsBucket(): LlmStatsBucket {
  return {
    call_count: 0,
    error_count: 0,
    aborted_count: 0,
    avg_latency_ms: 0,
    prompt_tokens: 0,
    completion_tokens: 0,
    cached_tokens: 0,
    cache_hit_ratio: 0,
  };
}

function summarizeBucket(bucket: LlmStatsBucket | undefined): LlmStatsModeSummary {
  const safe = bucket ?? emptyStatsBucket();
  const callCount = asNonNegativeInt(safe.call_count) ?? 0;
  const errorCount = asNonNegativeInt(safe.error_count) ?? 0;
  const abortedCount = asNonNegativeInt(safe.aborted_count) ?? 0;
  const effectiveLatencyCalls = Math.max(0, callCount - abortedCount);
  const rawAvgLatency = asNonNegativeNumber(safe.avg_latency_ms);
  const avgLatencyMs =
    callCount === 0 || (effectiveLatencyCalls === 0 && (rawAvgLatency ?? 0) <= 0)
      ? null
      : (rawAvgLatency ?? 0);

  const promptTokens = asNonNegativeInt(safe.prompt_tokens) ?? 0;
  const completionTokens = asNonNegativeInt(safe.completion_tokens) ?? 0;
  const cachedTokens = asNonNegativeInt(safe.cached_tokens) ?? 0;
  const rawRatio = asNonNegativeNumber(safe.cache_hit_ratio);
  const cacheHitRatio =
    promptTokens > 0
      ? clampUnitProbability(rawRatio !== null ? rawRatio : cachedTokens / promptTokens)
      : null;

  return {
    callCount,
    errorCount,
    abortedCount,
    effectiveLatencyCalls,
    avgLatencyMs,
    promptTokens,
    completionTokens,
    cachedTokens,
    cacheHitRatio,
  };
}

function aggregateRoutesIntoBucket(
  routes: LlmStatsResponse['routes'],
  predicate: (routeName: string) => boolean,
): LlmStatsBucket {
  const agg = emptyStatsBucket();
  let weightedLatencySum = 0;
  let latencyWeight = 0;

  for (const r of routes) {
    if (!predicate(r.route_name)) continue;
    const calls = asNonNegativeInt(r.call_count) ?? 0;
    const aborted = asNonNegativeInt(r.aborted_count) ?? 0;
    const weight = Math.max(0, calls - aborted);
    const avgLat = asNonNegativeNumber(r.avg_latency_ms) ?? 0;
    agg.call_count += calls;
    agg.error_count += asNonNegativeInt(r.error_count) ?? 0;
    agg.aborted_count = (agg.aborted_count ?? 0) + aborted;
    agg.prompt_tokens += asNonNegativeInt(r.prompt_tokens) ?? 0;
    agg.completion_tokens += asNonNegativeInt(r.completion_tokens) ?? 0;
    agg.cached_tokens += asNonNegativeInt(r.cached_tokens) ?? 0;
    if (weight > 0) {
      weightedLatencySum += avgLat * weight;
      latencyWeight += weight;
    }
  }

  agg.avg_latency_ms = latencyWeight > 0 ? Math.round((weightedLatencySum / latencyWeight) * 10) / 10 : 0;
  agg.cache_hit_ratio =
    agg.prompt_tokens > 0 ? Math.min(1, agg.cached_tokens / agg.prompt_tokens) : 0;
  return agg;
}

/**
 * Resolve mode-separated (`chat` / `decision` / `retrieval`) LLM statistics from `LlmStatsResponse`.
 *
 * Uses `stats.by_mode` directly when provided by the backend, and gracefully falls back to
 * route-level partitioning if an older payload omits `by_mode`.
 */
export function resolveLlmStatsOverview(stats: LlmStatsResponse): LlmStatsOverview {
  const byMode = stats.by_mode;
  const hasByMode = Boolean(byMode && (byMode.chat || byMode.decision || byMode.retrieval));

  if (hasByMode) {
    return {
      hasByMode: true,
      total: summarizeBucket(stats.total),
      chat: summarizeBucket(byMode?.chat),
      decision: summarizeBucket(byMode?.decision),
      retrieval: summarizeBucket(byMode?.retrieval),
    };
  }

  const routes = Array.isArray(stats.routes) ? stats.routes : [];
  const decisionBucket = aggregateRoutesIntoBucket(routes, (name) =>
    DECISION_PURPOSE_SET.has(name),
  );
  const retrievalBucket = aggregateRoutesIntoBucket(routes, (name) =>
    RETRIEVAL_PURPOSE_SET.has(name),
  );
  const chatBucket =
    routes.length > 0
      ? aggregateRoutesIntoBucket(
          routes,
          (name) => !DECISION_PURPOSE_SET.has(name) && !RETRIEVAL_PURPOSE_SET.has(name),
        )
      : stats.total;

  return {
    hasByMode: false,
    total: summarizeBucket(stats.total),
    chat: summarizeBucket(chatBucket),
    decision: summarizeBucket(decisionBucket),
    retrieval: summarizeBucket(retrievalBucket),
  };
}
