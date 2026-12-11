/**
 * Pure helpers for provider protocols, model capabilities and model-list ownership.
 *
 * Strictly DOM-free so `node --test` can exercise them directly. The capability
 * matrix mirrors the backend contract (`backend/app/api/providers.py`
 * CHAT_PROTOCOLS / EMBEDDING_PROTOCOLS / RERANK_PROTOCOLS).
 */
import type {
  ModelPurpose,
  Provider,
  ProviderKeyGroup,
  ProviderModelTestResult,
  ProviderProtocol,
} from './types';

export type ModelCapability = 'chat' | 'embedding' | 'rerank';

export const PROVIDER_PROTOCOLS: readonly ProviderProtocol[] = [
  'openai_chat',
  'openai_responses',
  'gemini_native',
  'openai_embeddings',
  'openai_rerank',
];

const PROVIDER_PROTOCOL_SET: ReadonlySet<string> = new Set(PROVIDER_PROTOCOLS);

export function isProviderProtocol(value: unknown): value is ProviderProtocol {
  return typeof value === 'string' && PROVIDER_PROTOCOL_SET.has(value);
}

export interface ProtocolOption {
  value: ProviderProtocol;
  label: string;
  /** Short endpoint hint rendered next to the label. */
  hint: string;
  /** Placeholder for manual model-id inputs under this protocol. */
  modelPlaceholder: string;
}

export const PROTOCOL_OPTIONS: readonly ProtocolOption[] = [
  {
    value: 'openai_chat',
    label: 'OpenAI Chat Completions',
    hint: '/chat/completions',
    modelPlaceholder: '例如 gemini-2.5-pro, gpt-4o-mini',
  },
  {
    value: 'openai_responses',
    label: 'OpenAI Responses API',
    hint: '/responses',
    modelPlaceholder: '例如 gpt-4.1, o4-mini',
  },
  {
    value: 'gemini_native',
    label: 'Gemini Native',
    hint: 'v1beta generateContent',
    modelPlaceholder: '例如 gemini-2.5-pro, gemini-2.5-flash',
  },
  {
    value: 'openai_embeddings',
    label: '向量嵌入 · OpenAI Embeddings',
    hint: '/embeddings',
    modelPlaceholder: '例如 BAAI/bge-m3, text-embedding-3-small',
  },
  {
    value: 'openai_rerank',
    label: '召回重排 · Rerank',
    hint: '/rerank',
    modelPlaceholder: '例如 BAAI/bge-reranker-v2-m3, jina-reranker-v2',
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
};

export function formatProtocolBadge(protocol: ProviderProtocol): string {
  return PROTOCOL_BADGES[protocol] ?? protocol;
}

export const CAPABILITY_LABELS: Record<ModelCapability, string> = {
  chat: '对话',
  embedding: '向量',
  rerank: '重排',
};

export interface ProtocolCapabilities {
  chat: boolean;
  embedding: boolean;
  rerank: boolean;
  /** The protocol's primary capability (what a model row defaults to). */
  primary: ModelCapability;
  /** Human labels of every supported capability, primary first. */
  labels: string[];
}

const CAPABILITY_MATRIX: Record<ProviderProtocol, Record<ModelCapability, boolean>> = {
  openai_chat: { chat: true, embedding: true, rerank: true },
  openai_responses: { chat: true, embedding: true, rerank: true },
  gemini_native: { chat: true, embedding: true, rerank: false },
  openai_embeddings: { chat: false, embedding: true, rerank: false },
  openai_rerank: { chat: false, embedding: false, rerank: true },
};

const DEDICATED_PROTOCOL: Record<Exclude<ModelCapability, 'chat'>, ProviderProtocol> = {
  embedding: 'openai_embeddings',
  rerank: 'openai_rerank',
};

export function getProtocolCapabilities(protocol: ProviderProtocol): ProtocolCapabilities {
  const caps = CAPABILITY_MATRIX[protocol] ?? CAPABILITY_MATRIX.openai_chat;
  const primary: ModelCapability = caps.chat ? 'chat' : caps.embedding ? 'embedding' : 'rerank';
  const ordered: ModelCapability[] = [
    primary,
    ...(['chat', 'embedding', 'rerank'] as const).filter((c) => c !== primary),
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
 * Dedicated protocols are authoritative; general protocols infer from well-known
 * model-id patterns and fall back to chat.
 */
export function resolveModelCapability(
  protocol: ProviderProtocol,
  modelId: string,
): ModelCapability {
  const caps = getProtocolCapabilities(protocol);
  if (!caps.chat) return caps.primary;
  if (caps.rerank && RERANK_MODEL_RE.test(modelId)) return 'rerank';
  if (caps.embedding && EMBEDDING_MODEL_RE.test(modelId)) return 'embedding';
  return 'chat';
}

export function getPurposeCapability(purpose: ModelPurpose): ModelCapability {
  if (purpose === 'embedding') return 'embedding';
  if (purpose === 'rerank') return 'rerank';
  return 'chat';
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
 * - text purposes (and all fallbacks): chat-capable protocols only, flat.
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
  } else {
    const dedicatedProtocol = DEDICATED_PROTOCOL[capability];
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

const FAILURE_SUMMARY_MAX_CHARS = 48;

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

/** Compact inline badge text, e.g. `✓ 180ms`, `✓ 1024维 · 120ms`, `✗ HTTP 401 · Unauthorized`. */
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
