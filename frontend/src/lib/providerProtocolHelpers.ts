/**
 * Pure helpers for provider protocols, model capabilities and model-list ownership.
 *
 * Strictly DOM-free so `node --test` can exercise them directly. The capability
 * matrix and decision model inference rules mirror the backend contract
 * (`backend/app/api/providers.py` & `backend/app/llm/decision_client.py`).
 */
import type {
  ModelPurpose,
  ModelRoute,
  ModelRouteTestResult,
  Provider,
  ProviderKeyGroup,
  ProviderModelTestResult,
  ProviderProtocol,
} from './types';

export type ModelCapability = 'chat' | 'embedding' | 'rerank' | 'decision';

export type ProtocolCategory = 'chat' | 'retrieval' | 'decision';

export const PROVIDER_PROTOCOLS: readonly ProviderProtocol[] = [
  'openai_chat',
  'openai_responses',
  'gemini_native',
  'openai_embeddings',
  'openai_rerank',
  'decision_systemone',
  'decision_gemini',
];

export type DecisionProtocol = 'decision_systemone' | 'decision_gemini';

export const DECISION_PROTOCOLS: ReadonlySet<ProviderProtocol> = new Set<ProviderProtocol>([
  'decision_systemone',
  'decision_gemini',
]);

/** All model route purposes served exclusively by decision-capable models. */
export const DECISION_PURPOSES: ReadonlySet<ModelPurpose> = new Set<ModelPurpose>([
  'decision_default',
  'air_judge_a',
  'air_judge_b',
]);

export const DECISION_CAPABILITY_SCOPE_LABEL = '专职决策模型（读空气 / 质检 / 门控）';

export function isDecisionPurpose(purpose: ModelPurpose): boolean {
  return DECISION_PURPOSES.has(purpose);
}

/**
 * Matches Gemini Decisions model IDs (e.g. `gemini-decision-2`, `gemini-decision-1`,
 * `models/gemini-decision-2`, `google/gemini-decision-2`), excluding chat models like
 * `gemini-4-neon` or `gemini-2.5-flash`. Mirrors backend `GEMINI_DECISION_MODEL_RE`.
 */
export const GEMINI_DECISION_MODEL_RE =
  /(?:^|[/:\s_-])gemini[-_\s]?decision(?:$|[-_\s.:/\d])/i;

/**
 * Matches SystemOne / Jev / Decider decision model IDs (e.g. `jev-latest`, `jev-1.14.0`,
 * `jev-preview`, `Decider-Flash -v1.3`, `decider-flash-v1.3`), excluding general chat models.
 * Mirrors backend `SYSTEMONE_DECISION_MODEL_RE`.
 */
export const SYSTEMONE_DECISION_MODEL_RE =
  /(?:^|[/:\s])(?:jev(?:$|[-_\s.:/\d])|decider(?:$|[-_\s.:/\d]))/i;

const PROVIDER_PROTOCOL_SET: ReadonlySet<string> = new Set(PROVIDER_PROTOCOLS);

export function isProviderProtocol(value: unknown): value is ProviderProtocol {
  return typeof value === 'string' && PROVIDER_PROTOCOL_SET.has(value);
}

export function isDecisionProtocol(value: unknown): value is DecisionProtocol {
  return typeof value === 'string' && DECISION_PROTOCOLS.has(value as ProviderProtocol);
}

/**
 * Infers the effective decision wire protocol for a `(protocol, modelId)` pair.
 * Mirrors backend `infer_decision_protocol_for_model`:
 * - Dedicated decision protocols return themselves (any custom model ID allowed).
 * - `gemini_native` only recognises `GEMINI_DECISION_MODEL_RE` -> `'decision_gemini'`.
 * - `openai_chat` / `openai_responses` recognise both Gemini Decisions and SystemOne/Jev/Decider.
 * - Retrieval-only protocols (`openai_embeddings`, `openai_rerank`) always return `null`.
 */
export function inferDecisionProtocolForModel(
  protocol: ProviderProtocol,
  modelId: string | null | undefined,
): DecisionProtocol | null {
  if (protocol === 'decision_systemone' || protocol === 'decision_gemini') {
    return protocol;
  }
  const cleaned = typeof modelId === 'string' ? modelId.trim() : '';
  if (!cleaned) return null;
  if (protocol === 'gemini_native') {
    return GEMINI_DECISION_MODEL_RE.test(cleaned) ? 'decision_gemini' : null;
  }
  if (protocol === 'openai_chat' || protocol === 'openai_responses') {
    if (GEMINI_DECISION_MODEL_RE.test(cleaned)) return 'decision_gemini';
    if (SYSTEMONE_DECISION_MODEL_RE.test(cleaned)) return 'decision_systemone';
    return null;
  }
  return null;
}

export function getDecisionProtocolEndpointHint(decisionProtocol: DecisionProtocol): string {
  return decisionProtocol === 'decision_gemini' ? '/v1beta/decisions' : '/systemone';
}

export interface ProtocolOption {
  value: ProviderProtocol;
  category: ProtocolCategory;
  label: string;
  /** Short endpoint hint rendered next to the label. */
  hint: string;
  /** Detailed subtitle explaining endpoint auto-append and supported models. */
  subtitle: string;
  /** Suggested Base URL placeholder when creating/editing a provider. */
  baseUrlPlaceholder: string;
  /** Endpoint auto-append guidance shown below the Base URL field. */
  baseUrlHelp: string;
  /** Placeholder for manual model-id inputs under this protocol. */
  modelPlaceholder: string;
}

export const PROTOCOL_OPTIONS: readonly ProtocolOption[] = [
  {
    value: 'openai_chat',
    category: 'chat',
    label: 'OpenAI Chat Completions',
    hint: '/chat/completions',
    subtitle: '自动拼接 /chat/completions（主流 OpenAI 兼容对话接口与中转）',
    baseUrlPlaceholder: 'https://api.example.com/v1',
    baseUrlHelp: '填到 /v1 即可，后端会自动拼接 /chat/completions',
    modelPlaceholder: '例如 gemini-2.5-pro, gpt-4o-mini',
  },
  {
    value: 'openai_responses',
    category: 'chat',
    label: 'OpenAI Responses API',
    hint: '/responses',
    subtitle: '自动拼接 /responses（OpenAI 新版 Responses 对话协议）',
    baseUrlPlaceholder: 'https://api.example.com/v1',
    baseUrlHelp: '填到 /v1 即可，后端会自动拼接 /responses',
    modelPlaceholder: '例如 gpt-4.1, o4-mini',
  },
  {
    value: 'gemini_native',
    category: 'chat',
    label: 'Gemini Native',
    hint: 'v1beta generateContent',
    subtitle: '自动补齐 /v1beta（Google 原生 generateContent）',
    baseUrlPlaceholder: 'https://generativelanguage.googleapis.com/v1beta',
    baseUrlHelp: '可填根地址或带 /v1beta，后端会自动补齐 /v1beta',
    modelPlaceholder: '例如 gemini-2.5-pro, gemini-2.5-flash',
  },
  {
    value: 'openai_embeddings',
    category: 'retrieval',
    label: '向量嵌入 · OpenAI Embeddings',
    hint: '/embeddings',
    subtitle: '自动拼接 /embeddings（记忆语义向量化专用）',
    baseUrlPlaceholder: 'https://api.example.com/v1',
    baseUrlHelp: '填到 /v1 即可，后端会自动拼接 /embeddings',
    modelPlaceholder: '例如 BAAI/bge-m3, text-embedding-3-small',
  },
  {
    value: 'openai_rerank',
    category: 'retrieval',
    label: '召回重排 · Rerank',
    hint: '/rerank',
    subtitle: '自动拼接 /rerank（混合召回结果精排专用）',
    baseUrlPlaceholder: 'https://api.example.com/v1',
    baseUrlHelp: '填到 /v1 即可，后端会自动拼接 /rerank',
    modelPlaceholder: '例如 BAAI/bge-reranker-v2-m3, jina-reranker-v2',
  },
  {
    value: 'decision_systemone',
    category: 'decision',
    label: '决策 · SystemOne / Jev',
    hint: '/systemone',
    subtitle: '自动拼接 /systemone（专职决策模型：读空气 / 质检 / 门控，支持 Jev / Decider Flash 等）',
    baseUrlPlaceholder: 'https://api.example.com/v1',
    baseUrlHelp: '填到根地址或 /v1 即可，后端会自动拼接 /systemone（不会重复拼接）',
    modelPlaceholder: '例如 jev-latest, jev-1.14.0, Decider-Flash-v1.3',
  },
  {
    value: 'decision_gemini',
    category: 'decision',
    label: '决策 · Gemini Decisions',
    hint: '/v1beta/decisions',
    subtitle: '自动拼接 /v1beta/decisions（专职决策模型：读空气 / 质检 / 门控，支持 Gemini Decision 2 / 1）',
    baseUrlPlaceholder: 'https://generativelanguage.googleapis.com/v1beta',
    baseUrlHelp: '可填根地址或带 /v1beta，后端会自动拼接 /v1beta/decisions（不会重复拼接）',
    modelPlaceholder: '例如 gemini-decision-2, gemini-decision-1',
  },
];

export interface ProtocolCategoryGroup {
  category: ProtocolCategory;
  label: string;
  options: readonly ProtocolOption[];
}

export const PROTOCOL_CATEGORY_GROUPS: readonly ProtocolCategoryGroup[] = [
  {
    category: 'chat',
    label: '对话',
    options: PROTOCOL_OPTIONS.filter((opt) => opt.category === 'chat'),
  },
  {
    category: 'retrieval',
    label: '向量 / 重排',
    options: PROTOCOL_OPTIONS.filter((opt) => opt.category === 'retrieval'),
  },
  {
    category: 'decision',
    label: '决策',
    options: PROTOCOL_OPTIONS.filter((opt) => opt.category === 'decision'),
  },
];

export function getProtocolOption(protocol: ProviderProtocol): ProtocolOption {
  return PROTOCOL_OPTIONS.find((opt) => opt.value === protocol) ?? PROTOCOL_OPTIONS[0];
}

const PROTOCOL_BADGES: Record<ProviderProtocol, string> = {
  openai_chat: 'OpenAI Chat',
  openai_responses: 'OpenAI Responses',
  gemini_native: 'Gemini Native',
  openai_embeddings: '向量嵌入',
  openai_rerank: '召回重排',
  decision_systemone: '决策 · SystemOne',
  decision_gemini: '决策 · Gemini',
};

export function formatProtocolBadge(protocol: ProviderProtocol): string {
  return PROTOCOL_BADGES[protocol] ?? protocol;
}

export const CAPABILITY_LABELS: Record<ModelCapability, string> = {
  chat: '对话',
  embedding: '向量',
  rerank: '重排',
  decision: '决策',
};

export interface ProtocolCapabilities {
  chat: boolean;
  embedding: boolean;
  rerank: boolean;
  decision: boolean;
  /** The protocol's primary capability (what a model row defaults to). */
  primary: ModelCapability;
  /** Human labels of every supported capability, primary first. */
  labels: string[];
}

const CAPABILITY_MATRIX: Record<ProviderProtocol, Record<ModelCapability, boolean>> = {
  openai_chat: { chat: true, embedding: true, rerank: true, decision: true },
  openai_responses: { chat: true, embedding: true, rerank: true, decision: true },
  gemini_native: { chat: true, embedding: true, rerank: false, decision: true },
  openai_embeddings: { chat: false, embedding: true, rerank: false, decision: false },
  openai_rerank: { chat: false, embedding: false, rerank: true, decision: false },
  decision_systemone: { chat: false, embedding: false, rerank: false, decision: true },
  decision_gemini: { chat: false, embedding: false, rerank: false, decision: true },
};

const DEDICATED_RETRIEVAL_PROTOCOL: Record<'embedding' | 'rerank', ProviderProtocol> = {
  embedding: 'openai_embeddings',
  rerank: 'openai_rerank',
};

export function getProtocolCapabilities(protocol: ProviderProtocol): ProtocolCapabilities {
  const caps = CAPABILITY_MATRIX[protocol] ?? CAPABILITY_MATRIX.openai_chat;
  const primary: ModelCapability = caps.chat
    ? 'chat'
    : caps.embedding
      ? 'embedding'
      : caps.rerank
        ? 'rerank'
        : 'decision';
  const ordered: ModelCapability[] = [
    primary,
    ...(['chat', 'embedding', 'rerank', 'decision'] as const).filter((c) => c !== primary),
  ];
  return {
    ...caps,
    primary,
    labels: ordered.filter((c) => caps[c]).map((c) => CAPABILITY_LABELS[c]),
  };
}

const RERANK_MODEL_RE = /rerank/i;
const EMBEDDING_MODEL_RE = /embed|bge-m3|\bbge-(?:large|base|small)\b|\be5-|\bgte-/i;

/**
 * Which capability a single model row represents (drives its tag and test mode).
 * Dedicated protocols are authoritative; general protocols check decision models
 * first, then rerank / embedding patterns, and fall back to chat.
 */
export function resolveModelCapability(
  protocol: ProviderProtocol,
  modelId: string,
): ModelCapability {
  const caps = getProtocolCapabilities(protocol);
  if (!caps.chat) return caps.primary;
  if (caps.decision && inferDecisionProtocolForModel(protocol, modelId) !== null) {
    return 'decision';
  }
  if (caps.rerank && RERANK_MODEL_RE.test(modelId)) return 'rerank';
  if (caps.embedding && EMBEDDING_MODEL_RE.test(modelId)) return 'embedding';
  return 'chat';
}

export function getPurposeCapability(purpose: ModelPurpose): ModelCapability {
  if (purpose === 'embedding') return 'embedding';
  if (purpose === 'rerank') return 'rerank';
  if (DECISION_PURPOSES.has(purpose)) return 'decision';
  return 'chat';
}

/**
 * Joint `(protocol, modelId)` compatibility check for a model route purpose.
 * For `decision_default / air_judge_a / air_judge_b`:
 * - When `modelId` is non-empty, requires `inferDecisionProtocolForModel(protocol, modelId) !== null`.
 * - When `modelId` is not chosen yet, accepts any protocol with `decision` capability.
 * For all other purposes, delegates to `getProtocolCapabilities(protocol)[capability]`.
 */
export function isProviderModelCompatibleWithPurpose(
  protocol: ProviderProtocol,
  modelId: string | null | undefined,
  purpose: ModelPurpose,
): boolean {
  const capability = getPurposeCapability(purpose);
  if (capability === 'decision') {
    const cleaned = typeof modelId === 'string' ? modelId.trim() : '';
    if (cleaned) {
      return inferDecisionProtocolForModel(protocol, cleaned) !== null;
    }
    return getProtocolCapabilities(protocol).decision;
  }
  return getProtocolCapabilities(protocol)[capability];
}

/**
 * Collects deduplicated decision-compatible model IDs configured on a provider
 * (from enabled key groups when present, otherwise from `provider.models`).
 */
export function getProviderDecisionModels(provider: Provider): string[] {
  const groups = provider.key_groups ?? [];
  const source =
    groups.length > 0
      ? groups.filter((g) => g.enabled).flatMap((g) => g.models ?? [])
      : (provider.models ?? []);
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of source) {
    const id = typeof raw === 'string' ? raw.trim() : '';
    if (!id || seen.has(id)) continue;
    if (inferDecisionProtocolForModel(provider.protocol, id) !== null) {
      seen.add(id);
      out.push(id);
    }
  }
  return out;
}

/**
 * Returns `true` when at least one provider uses a dedicated decision protocol
 * OR any general-protocol provider already has at least one saved decision model.
 * Used to decide whether to show the decision-provider onboarding guidance card.
 */
export function hasAnyDecisionModelSource(providers: readonly Provider[]): boolean {
  return providers.some(
    (p) => isDecisionProtocol(p.protocol) || getProviderDecisionModels(p).length > 0,
  );
}

export type DecisionRoutePurpose = 'decision_default' | 'air_judge_a' | 'air_judge_b';

export interface DecisionRouteReadiness {
  ready: boolean;
  sourcePurpose: DecisionRoutePurpose | null;
  providerName: string | null;
  modelId: string | null;
  decisionProtocol: DecisionProtocol | null;
  hasDisabledOrInvalidBinding: boolean;
}

const DECISION_READINESS_ORDER: readonly DecisionRoutePurpose[] = [
  'decision_default',
  'air_judge_a',
  'air_judge_b',
];

/**
 * Evaluates whether any active decision route is ready for runtime dispatch,
 * mirroring backend `resolve_decision_route` precedence:
 * `decision_default` -> `air_judge_a` -> `air_judge_b`, requiring an enabled
 * provider and a valid decision protocol for the bound model ID.
 */
export function resolveDecisionReadiness(
  routesMap: Partial<Record<ModelPurpose, ModelRoute>>,
  providers: readonly Provider[],
): DecisionRouteReadiness {
  const providerById = new Map(providers.map((p) => [p.id, p]));
  let hasDisabledOrInvalidBinding = false;

  for (const purpose of DECISION_READINESS_ORDER) {
    const route = routesMap[purpose];
    const pid = route?.provider_id?.trim() || '';
    const mid = route?.model_id?.trim() || '';
    if (!pid && !mid) continue;
    const provider = pid ? providerById.get(pid) : undefined;
    if (!provider || !provider.enabled || !mid) {
      hasDisabledOrInvalidBinding = true;
      continue;
    }
    const decisionProtocol = inferDecisionProtocolForModel(provider.protocol, mid);
    if (!decisionProtocol) {
      hasDisabledOrInvalidBinding = true;
      continue;
    }
    return {
      ready: true,
      sourcePurpose: purpose,
      providerName: provider.name,
      modelId: mid,
      decisionProtocol,
      hasDisabledOrInvalidBinding: false,
    };
  }

  return {
    ready: false,
    sourcePurpose: null,
    providerName: null,
    modelId: null,
    decisionProtocol: null,
    hasDisabledOrInvalidBinding,
  };
}

export interface ProviderOptionGroup {
  key: 'dedicated' | 'compatible' | 'all';
  /** `null` means render the options flat (no `<optgroup>`). */
  label: string | null;
  providers: Provider[];
}

export interface PartitionedProviders {
  groups: ProviderOptionGroup[];
  /** Currently selected provider whose protocol cannot serve this purpose (kept, never dropped). */
  mismatch: Provider | null;
}

/**
 * Filters & groups providers for a route `<select>`:
 * - text purposes (and their fallbacks): chat-capable protocols only, flat.
 * - decision_default / air_judge_a / air_judge_b: dedicated decision protocols first (`专用 · 决策模型`),
 *   then general compatible protocols (`通用兼容`), prioritising general providers
 *   that already have at least one recognisable decision model configured.
 * - embedding / rerank: dedicated protocol first, general compatible protocols after.
 * A saved selection with an incompatible protocol is surfaced as `mismatch`
 * so the UI can keep and flag it instead of silently clearing the route.
 */
export function partitionProvidersForPurpose(
  providers: readonly Provider[],
  purpose: ModelPurpose,
  selectedProviderId: string | null | undefined,
): PartitionedProviders {
  const capability = getPurposeCapability(purpose);
  const supports = (p: Provider) => getProtocolCapabilities(p.protocol)[capability];
  const allowed = providers.filter(supports);
  const selected = selectedProviderId
    ? providers.find((p) => p.id === selectedProviderId)
    : undefined;
  const mismatch = selected && !supports(selected) ? selected : null;

  let groups: ProviderOptionGroup[];
  if (capability === 'chat') {
    groups = [{ key: 'all', label: null, providers: allowed }];
  } else if (capability === 'decision') {
    const dedicated = allowed.filter((p) => isDecisionProtocol(p.protocol));
    const general = allowed.filter((p) => !isDecisionProtocol(p.protocol));
    const withDecisionModels: Provider[] = [];
    const withoutDecisionModels: Provider[] = [];
    for (const p of general) {
      if (getProviderDecisionModels(p).length > 0) {
        withDecisionModels.push(p);
      } else {
        withoutDecisionModels.push(p);
      }
    }
    groups = [
      {
        key: 'dedicated',
        label: '专用 · 决策模型',
        providers: dedicated,
      },
      {
        key: 'compatible',
        label: '通用兼容',
        providers: [...withDecisionModels, ...withoutDecisionModels],
      },
    ];
  } else {
    const dedicatedProtocol = DEDICATED_RETRIEVAL_PROTOCOL[capability];
    groups = [
      {
        key: 'dedicated',
        label: capability === 'embedding' ? '专用 · 向量嵌入' : '专用 · 召回重排',
        providers: allowed.filter((p) => p.protocol === dedicatedProtocol),
      },
      {
        key: 'compatible',
        label: '通用兼容',
        providers: allowed.filter((p) => p.protocol !== dedicatedProtocol),
      },
    ];
  }
  return { groups: groups.filter((g) => g.providers.length > 0), mismatch };
}

function formatScore(score: number): string {
  const abs = Math.abs(score);
  return abs > 0 && abs < 0.01 ? score.toFixed(4) : score.toFixed(2);
}

const DECISION_PREVIEW_MAX_CHARS = 36;
const FAILURE_SUMMARY_MAX_CHARS = 48;

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export interface ModelConnectivityTestLike {
  ok: boolean;
  mode?: 'chat' | 'embedding' | 'rerank' | 'decision';
  purpose?: ModelRouteTestResult['purpose'];
  protocol?: ProviderProtocol | string | null;
  endpoint_url?: string | null;
  latency_ms?: number | null;
  status_code?: number | null;
  dimensions?: number | null;
  top_score?: number | null;
  scored_count?: number | null;
  reply_preview?: string | null;
  message?: string | null;
  error?: string | null;
  provider_enabled?: boolean | null;
  warning?: string | null;
}

export interface ModelTestFailureDiagnostic {
  /** e.g. `HTTP 401`, or `null` when no HTTP status code is available. */
  statusLabel: string | null;
  /** Full (untruncated) sanitized error message suitable for wrapping inline display. */
  errorText: string;
  /** Sanitized endpoint URL probed by the backend, if available. */
  endpointUrl: string | null;
  /** Combined single-string summary for aria-label / screen readers. */
  summary: string;
}

const QUERY_SECRET_RE = /([?&](?:key|api_key|apikey|token|access_token)=)([^&\s]+)/gi;
const BEARER_SECRET_RE = /(\bBearer\s+)([^\s,;'"`]+)/gi;
const DISABLED_PROVIDER_MESSAGE_RE =
  /(?:注意[：:]\s*)?(该供应商当前已停用[^。\n]*|供应商[^。\n]*已停用[^。\n]*)/;

/** Conservatively redacts secret query params and Bearer tokens in diagnostic text. */
export function redactDiagnosticText(raw: string): string {
  return raw
    .replace(QUERY_SECRET_RE, '$1***')
    .replace(BEARER_SECRET_RE, '$1***');
}

/**
 * Extracts a non-fatal warning from a connectivity test result (e.g. a probe succeeded
 * against a disabled provider that will not participate in runtime routing until enabled).
 * Handles both route-level payloads (`warning` / `provider_enabled === false`) and
 * unified single-model payloads carrying the disabled-provider notice in `message`.
 */
export function extractModelTestWarning(
  result: ModelConnectivityTestLike,
): string | null {
  const explicitWarning =
    typeof result.warning === 'string' ? result.warning.trim() : '';
  if (explicitWarning) {
    return redactDiagnosticText(explicitWarning);
  }
  const msg = typeof result.message === 'string' ? result.message.trim() : '';
  if (msg) {
    const match = msg.match(DISABLED_PROVIDER_MESSAGE_RE);
    if (match?.[1]) {
      return redactDiagnosticText(match[1].trim());
    }
  }
  if (result.provider_enabled === false) {
    return '该供应商当前已停用，启用后才会参与运行期路由';
  }
  return null;
}

/**
 * Structured, non-truncating failure diagnostic for both single-model and
 * route-level connectivity tests (readable on mobile and desktop alike).
 */
export function formatModelTestFailureDiagnostic(
  result: ModelConnectivityTestLike,
): ModelTestFailureDiagnostic {
  const statusLabel =
    typeof result.status_code === 'number' &&
    Number.isFinite(result.status_code) &&
    result.status_code > 0
      ? `HTTP ${Math.round(result.status_code)}`
      : null;
  const rawError = (result.error || result.message || '').trim();
  const errorText = rawError
    ? redactDiagnosticText(rawError)
    : '连通失败，请检查 Base URL、密钥与模型 ID';
  const rawEndpoint = typeof result.endpoint_url === 'string' ? result.endpoint_url.trim() : '';
  const endpointUrl = rawEndpoint ? redactDiagnosticText(rawEndpoint) : null;
  const summary = [statusLabel, errorText].filter(Boolean).join(' · ');
  return {
    statusLabel,
    errorText,
    endpointUrl,
    summary,
  };
}

/**
 * Concise success badge for route-level connectivity tests (`api.testModelRoute`).
 */
export function formatRouteTestSuccessBadge(result: ModelRouteTestResult): string {
  const mode: ProviderModelTestResult['mode'] =
    result.purpose === 'embedding'
      ? 'embedding'
      : result.purpose === 'rerank'
        ? 'rerank'
        : 'decision';
  return formatModelTestBadge({
    ok: result.ok,
    mode,
    provider_id: result.provider_id ?? null,
    key_id: null,
    model_id: result.model_id ?? null,
    protocol: result.protocol ?? null,
    endpoint_url: result.endpoint_url ?? null,
    latency_ms: result.latency_ms ?? null,
    status_code: result.status_code ?? null,
    dimensions: result.dimensions ?? null,
    top_score: result.top_score ?? null,
    scored_count: result.scored_count ?? null,
    reply_preview: result.reply_preview ?? null,
    message: result.message ?? null,
    error: result.error ?? null,
  });
}

/**
 * Compact inline badge text, e.g. `✓ 180ms`, `✓ 1024维 · 120ms`,
 * `✓ noul=0.92, choice=A · 85ms`, `✗ HTTP 401 · Unauthorized`.
 */
export function formatModelTestBadge(result: ProviderModelTestResult): string {
  const latency =
    typeof result.latency_ms === 'number' && Number.isFinite(result.latency_ms)
      ? `${Math.round(result.latency_ms)}ms`
      : null;
  if (result.ok) {
    const parts: string[] = [];
    if (result.mode === 'embedding' && typeof result.dimensions === 'number' && result.dimensions > 0) {
      parts.push(`${result.dimensions}维`);
    } else if (
      result.mode === 'rerank' &&
      typeof result.top_score === 'number' &&
      Number.isFinite(result.top_score)
    ) {
      parts.push(`首项 ${formatScore(result.top_score)}`);
    } else if (result.mode === 'decision') {
      const preview = (result.reply_preview || '').trim().split(/\r?\n/)[0]?.trim();
      if (preview) {
        parts.push(truncate(preview, DECISION_PREVIEW_MAX_CHARS));
      }
    }
    if (latency) parts.push(latency);
    return parts.length > 0 ? `✓ ${parts.join(' · ')}` : '✓ 已连通';
  }
  const parts: string[] = [];
  if (typeof result.status_code === 'number' && result.status_code > 0) {
    parts.push(`HTTP ${result.status_code}`);
  }
  const reason = (result.error || result.message || '').trim().split(/\r?\n/)[0];
  parts.push(reason ? truncate(reason, FAILURE_SUMMARY_MAX_CHARS) : '连通失败');
  return `✗ ${parts.join(' · ')}`;
}

export type ModelOwnerTarget =
  | { kind: 'provider'; models: string[] }
  | { kind: 'key_group'; keyId: string; group: ProviderKeyGroup; models: string[] }
  | { kind: 'multi'; groups: ProviderKeyGroup[] };

/**
 * Single source of truth for where a provider's model list is written:
 * - 0 key groups → provider-level (`updateProvider`).
 * - exactly 1 key group → that group (`updateProviderKey`), never the
 *   "first enabled group" heuristic, so a disabled sole group is still exact.
 * - ≥2 key groups → `multi`: every group owns its own list; no provider-level writes.
 */
export function resolveSingleOwnerWriteTarget(provider: Provider): ModelOwnerTarget {
  const groups = provider.key_groups ?? [];
  if (groups.length === 0) return { kind: 'provider', models: provider.models };
  if (groups.length === 1) {
    const group = groups[0];
    return { kind: 'key_group', keyId: group.id, group, models: group.models };
  }
  return { kind: 'multi', groups };
}

/** Splits comma / newline separated model ids, trimming and de-duplicating in order. */
export function parseModelIds(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(/[\r\n,，]+/)) {
    const id = part.trim();
    if (id && !seen.has(id)) {
      seen.add(id);
      out.push(id);
    }
  }
  return out;
}

/** Appends ids not already present; returns the merged list and the newly added ids. */
export function mergeModelIds(
  existing: readonly string[],
  incoming: readonly string[],
): { models: string[]; added: string[] } {
  const present = new Set(existing);
  const added = incoming.filter((id) => {
    if (present.has(id)) return false;
    present.add(id);
    return true;
  });
  return { models: [...existing, ...added], added };
}
