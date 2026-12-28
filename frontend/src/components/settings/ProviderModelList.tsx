import { useId, useMemo, useRef, useState, type ClipboardEvent, type FormEvent } from 'react';
import { AlertCircle, Check, Loader2, PlugZap, Plus, Radar, Search, Trash2, X } from 'lucide-react';
import {
  CAPABILITY_LABELS,
  DECISION_CAPABILITY_SCOPE_LABEL,
  extractModelTestWarning,
  formatModelTestBadge,
  formatModelTestFailureDiagnostic,
  getDecisionProtocolEndpointHint,
  getProtocolCapabilities,
  getProtocolOption,
  inferDecisionProtocolForModel,
  mergeModelIds,
  parseModelIds,
  redactDiagnosticText,
  resolveModelCapability,
  type ModelCapability,
} from '../../lib/providerProtocolHelpers';
import type {
  ProviderModelTestResult,
  ProviderProbeResponse,
  ProviderProtocol,
} from '../../lib/types';

export interface ProviderModelListTestIds {
  /** "获取模型列表" button. */
  probe: string;
  /** Probe candidate panel container. */
  probePanel: string;
  /** Save-selected-candidates button inside the probe panel. */
  saveProbed: string;
}

export interface ProviderModelListProps {
  providerId: string;
  protocol: ProviderProtocol;
  /** Models currently owned by this list (provider-level or one key group). */
  models: string[];
  /**
   * Persists the full next list for this owner. Resolves `true` on success;
   * the owner is responsible for surfacing errors (toast) and resolving `false`.
   */
  onSaveModels: (models: string[], summary: string) => Promise<boolean>;
  /** Lists upstream models (`/models`). Never writes anything. */
  onProbe: () => Promise<ProviderProbeResponse>;
  /** Live connectivity test for one model. Never writes anything. */
  onTestModel: (modelId: string, mode: ModelCapability) => Promise<ProviderModelTestResult>;
  testIds: ProviderModelListTestIds;
  /**
   * Set only for one group of a multi-key provider: scopes per-row test ids so groups
   * sharing a model id stay unique. Single-owner lists keep the provider-scoped ids.
   */
  keyId?: string;
  /**
   * Optional quick-bind callback for `capability === 'decision'` rows to populate the
   * `decision_default` route draft without manually re-selecting provider and model.
   */
  onSetAsDefaultDecision?: (modelId: string) => void;
  /**
   * Currently bound `decision_default` model ID on this owner (provider + keyId),
   * rendered as an active indicator instead of a redundant quick-bind button.
   */
  activeDefaultDecisionModelId?: string | null;
}

type SavingAction = { kind: 'add' } | { kind: 'probe' } | { kind: 'remove'; modelId: string };

interface ProbePanelState {
  candidates: string[];
  selected: Set<string>;
  search: string;
  error: string | null;
  note: string | null;
}

type ModelTestState = { status: 'testing' } | { status: 'done'; result: ProviderModelTestResult };

const SEARCH_THRESHOLD = 4;

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const ICON_BUTTON = `inline-flex items-center justify-center shrink-0 min-h-[36px] min-w-[36px] pointer-coarse:min-h-11 pointer-coarse:min-w-11 rounded-lg border border-transparent disabled:opacity-50 disabled:cursor-not-allowed motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`;
const TOOLBAR_BUTTON = `inline-flex items-center justify-center gap-1 min-h-[34px] sm:min-h-[32px] pointer-coarse:min-h-11 px-2.5 rounded-lg border text-[11px] font-medium whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`;

const CAPABILITY_TAG_CLASS: Record<ModelCapability, string> = {
  chat: 'bg-[#F2ECE3] text-[#5C5048]',
  embedding: 'bg-[#EEF1F5] text-[#3F566E]',
  rerank: 'bg-[#F3EEF7] text-[#5B4570]',
  decision: 'bg-[#E7F4F1] text-[#1E5A50]',
};

function describeError(err: unknown, fallback: string): string {
  return err instanceof Error && err.message ? err.message : fallback;
}

function describeProbeError(error: ProviderProbeResponse['error']): string {
  if (typeof error === 'string' && error.trim()) return error.trim();
  if (error && typeof error === 'object') {
    const code = error.code?.trim();
    const message = error.message?.trim() || '获取模型列表失败';
    return code ? `[${code}] ${message}` : message;
  }
  return '获取模型列表失败';
}

function buildTestTitle(result: ProviderModelTestResult): string {
  const previewLabel = result.mode === 'decision' ? '决策摘要' : '回复';
  const warningText = result.ok ? extractModelTestWarning(result) : null;
  return [
    result.ok ? result.reply_preview && `${previewLabel}：${result.reply_preview}` : result.error || result.message,
    warningText && `注意：${warningText}`,
    result.endpoint_url && redactDiagnosticText(result.endpoint_url),
    '点击重新测试',
  ]
    .filter(Boolean)
    .join('\n');
}

function toFailureResult(
  err: unknown,
  providerId: string,
  modelId: string,
  mode: ModelCapability,
): ProviderModelTestResult {
  const status = (err as { status?: unknown } | null)?.status;
  return {
    ok: false,
    mode,
    provider_id: providerId,
    key_id: null,
    model_id: modelId,
    endpoint_url: null,
    latency_ms: null,
    status_code: typeof status === 'number' && status > 0 ? status : null,
    dimensions: null,
    top_score: null,
    scored_count: null,
    reply_preview: null,
    message: null,
    error: describeError(err, '测试请求失败，请检查网络或服务端状态'),
  };
}

/**
 * Row-per-model list with inline connectivity test (🔌) and removal (🗑️),
 * a compact toolbar (search / probe / custom add) and a probe candidate panel
 * that never persists until the user explicitly saves.
 */
export function ProviderModelList({
  providerId,
  protocol,
  models,
  onSaveModels,
  onProbe,
  onTestModel,
  testIds,
  keyId,
  onSetAsDefaultDecision,
  activeDefaultDecisionModelId,
}: ProviderModelListProps) {
  const uid = useId();
  const headingId = `${uid}-heading`;
  const addFormId = `${uid}-add`;
  const addInputId = `${uid}-add-input`;

  const [search, setSearch] = useState('');
  const [addOpen, setAddOpen] = useState(false);
  const [addText, setAddText] = useState('');
  const [addNote, setAddNote] = useState<string | null>(null);
  const [saving, setSaving] = useState<SavingAction | null>(null);
  const [probing, setProbing] = useState(false);
  const [probe, setProbe] = useState<ProbePanelState | null>(null);
  const [tests, setTests] = useState<Record<string, ModelTestState>>({});
  const testSeqRef = useRef<Record<string, number>>({});

  const capabilities = getProtocolCapabilities(protocol);
  const isDedicated = !capabilities.chat;
  const placeholder = getProtocolOption(protocol).modelPlaceholder;
  const rowTestIdScope = keyId ? `${providerId}-${keyId}` : providerId;

  // The search box is only rendered above the threshold; below it a stale query must not filter.
  const query = models.length >= SEARCH_THRESHOLD ? search.trim().toLowerCase() : '';
  const visibleModels = useMemo(
    () => (query ? models.filter((m) => m.toLowerCase().includes(query)) : models),
    [models, query],
  );
  const probeQuery = probe?.search.trim().toLowerCase() ?? '';
  const visibleCandidates = useMemo(
    () =>
      probe
        ? probeQuery
          ? probe.candidates.filter((m) => m.toLowerCase().includes(probeQuery))
          : probe.candidates
        : [],
    [probe, probeQuery],
  );

  const persist = async (next: string[], summary: string, action: SavingAction) => {
    if (saving) return false;
    setSaving(action);
    try {
      return await onSaveModels(next, summary);
    } finally {
      setSaving(null);
    }
  };

  /** Keeps an open probe panel's checkboxes in step with rows added / removed outside it. */
  const syncProbeSelection = (modelIds: string[], checked: boolean) => {
    setProbe((prev) => {
      if (!prev) return prev;
      const candidateSet = new Set(prev.candidates);
      let changed = false;
      const selected = new Set(prev.selected);
      for (const m of modelIds) {
        if (!candidateSet.has(m)) continue;
        if (checked && !selected.has(m)) {
          selected.add(m);
          changed = true;
        } else if (!checked && selected.has(m)) {
          selected.delete(m);
          changed = true;
        }
      }
      return changed ? { ...prev, selected } : prev;
    });
  };

  const handleAdd = async (e: FormEvent) => {
    e.preventDefault();
    const rawCount = addText.split(/[\r\n,，]+/).filter((s) => s.trim()).length;
    const incoming = parseModelIds(addText);
    if (incoming.length === 0) return;
    const { models: next, added } = mergeModelIds(models, incoming);
    if (added.length === 0) {
      setAddNote('这些模型已在列表中');
      return;
    }
    const skipped = rawCount - added.length;
    const summary =
      skipped > 0
        ? `已添加 ${added.length} 个模型，跳过 ${skipped} 个重复`
        : `已添加 ${added.length} 个模型`;
    const ok = await persist(next, summary, { kind: 'add' });
    if (ok) {
      syncProbeSelection(added, true);
      setAddText('');
      setAddNote(skipped > 0 ? summary : null);
    }
  };

  const handleAddPaste = (e: ClipboardEvent<HTMLInputElement>) => {
    const text = e.clipboardData.getData('text');
    if (!/[\r\n]/.test(text)) return;
    // Single-line inputs drop newlines on paste; preserve tokens as comma-separated so submit reports skipped duplicates.
    e.preventDefault();
    const pasted = text
      .split(/[\r\n,，]+/)
      .map((s) => s.trim())
      .filter(Boolean)
      .join(', ');
    if (!pasted) return;
    setAddText((prev) => (prev.trim() ? `${prev.replace(/[,，\s]+$/, '')}, ${pasted}` : pasted));
    setAddNote(null);
  };

  const handleRemove = async (modelId: string) => {
    const ok = await persist(
      models.filter((m) => m !== modelId),
      `已移除模型 ${modelId}`,
      { kind: 'remove', modelId },
    );
    if (ok) {
      syncProbeSelection([modelId], false);
      testSeqRef.current[modelId] = (testSeqRef.current[modelId] ?? 0) + 1;
      setTests((prev) => {
        if (!(modelId in prev)) return prev;
        const next = { ...prev };
        delete next[modelId];
        return next;
      });
    }
  };

  const handleProbe = async () => {
    setProbing(true);
    try {
      const res = await onProbe();
      if (!res.ok) {
        setProbe({
          candidates: [],
          selected: new Set(models),
          search: '',
          error: describeProbeError(res.error),
          note: null,
        });
        return;
      }
      const discovered = Array.isArray(res.models) ? res.models : [];
      setProbe({
        candidates: Array.from(new Set([...models, ...discovered])),
        // Pre-check only saved models so adding is always an explicit choice.
        selected: new Set(models),
        search: '',
        error: null,
        note: `发现 ${discovered.length} 个上游模型`,
      });
    } catch (err) {
      setProbe({
        candidates: [],
        selected: new Set(models),
        search: '',
        error: describeError(err, '获取模型列表失败'),
        note: null,
      });
    } finally {
      setProbing(false);
    }
  };

  const toggleCandidate = (modelId: string) => {
    setProbe((prev) => {
      if (!prev) return prev;
      const selected = new Set(prev.selected);
      if (selected.has(modelId)) selected.delete(modelId);
      else selected.add(modelId);
      return { ...prev, selected };
    });
  };

  const setCandidateSelection = (modelIds: string[], merge: boolean) => {
    setProbe((prev) =>
      prev
        ? { ...prev, selected: merge ? new Set([...prev.selected, ...modelIds]) : new Set(modelIds) }
        : prev,
    );
  };

  const handleSaveProbed = async () => {
    if (!probe) return;
    // Merge into the live list: the panel only decides its own candidates, so rows added or
    // removed while it was open are kept as-is instead of being reverted to the probe snapshot.
    const candidateSet = new Set(probe.candidates);
    const next = models.filter((m) => !candidateSet.has(m) || probe.selected.has(m));
    for (const m of probe.candidates) {
      if (probe.selected.has(m) && !next.includes(m)) next.push(m);
    }
    const ok = await persist(next, `已保存 ${next.length} 个模型`, { kind: 'probe' });
    if (ok) setProbe(null);
  };

  const handleTest = async (modelId: string) => {
    const mode = resolveModelCapability(protocol, modelId);
    const seq = (testSeqRef.current[modelId] ?? 0) + 1;
    testSeqRef.current[modelId] = seq;
    setTests((prev) => ({ ...prev, [modelId]: { status: 'testing' } }));
    let result: ProviderModelTestResult;
    try {
      result = await onTestModel(modelId, mode);
    } catch (err) {
      result = toFailureResult(err, providerId, modelId, mode);
    }
    if (testSeqRef.current[modelId] !== seq) return;
    setTests((prev) => ({ ...prev, [modelId]: { status: 'done', result } }));
  };

  const openAddForm = () => {
    setAddOpen(true);
    setAddNote(null);
  };

  return (
    <div className="space-y-2 min-w-0">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        <p id={headingId} className="flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
          <span>已配置的模型</span>
          <span className="min-w-[20px] px-1.5 py-0.5 rounded-full bg-[#F2ECE3] text-[#5C5048] text-[10px] font-semibold text-center tabular-nums">
            {models.length}
          </span>
        </p>

        {models.length >= SEARCH_THRESHOLD && (
          <div className="relative flex-1 min-w-[140px] sm:max-w-[220px]">
            <Search
              className="w-3.5 h-3.5 text-[#6E6259] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="搜索模型或 ID"
              aria-label="搜索已配置的模型"
              className={`w-full min-h-[32px] pl-8 pr-2.5 rounded-lg bg-white border border-[#E8E0D5] text-xs text-[#2C2520] placeholder:text-[#8A7D72] focus:border-[#C86D4E] ${FOCUS_RING}`}
            />
          </div>
        )}

        <div className="w-full sm:w-auto sm:ml-auto flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid={testIds.probe}
            disabled={probing}
            aria-busy={probing || undefined}
            onClick={() => void handleProbe()}
            className={`${TOOLBAR_BUTTON} flex-1 sm:flex-none bg-[#ECF4EE] hover:bg-[#DFEDE3] border-[#C9E0CF] text-[#2F543E]`}
          >
            {probing ? (
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <Radar className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>获取模型列表</span>
          </button>
          <button
            type="button"
            aria-expanded={addOpen}
            aria-controls={addFormId}
            onClick={() => (addOpen ? setAddOpen(false) : openAddForm())}
            className={`${TOOLBAR_BUTTON} flex-1 sm:flex-none bg-white hover:bg-[#FCEEE8] border-[#E5DBC9] text-[#9C4A2F]`}
          >
            <Plus className="w-3.5 h-3.5" aria-hidden="true" />
            <span>自定义模型</span>
          </button>
        </div>
      </div>

      {/* Custom model add row */}
      {addOpen && (
        <form id={addFormId} onSubmit={(e) => void handleAdd(e)} className="space-y-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <label htmlFor={addInputId} className="sr-only">
              自定义模型 ID（逗号或换行可批量添加）
            </label>
            <input
              id={addInputId}
              type="text"
              autoFocus
              autoComplete="off"
              spellCheck={false}
              value={addText}
              onChange={(e) => {
                setAddText(e.target.value);
                setAddNote(null);
              }}
              onPaste={handleAddPaste}
              placeholder={`${placeholder}（回车添加，可批量粘贴）`}
              className={`flex-1 min-w-0 min-h-[36px] pointer-coarse:min-h-11 px-2.5 rounded-lg bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] placeholder:text-[#8A7D72] placeholder:font-sans focus:border-[#C86D4E] ${FOCUS_RING}`}
            />
            <button
              type="submit"
              disabled={!addText.trim() || saving !== null}
              className={`${TOOLBAR_BUTTON} min-h-[36px] bg-[#C86D4E] hover:bg-[#B35B3D] border-[#C86D4E] text-white`}
            >
              {saving?.kind === 'add' ? (
                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
              ) : (
                <Check className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>添加</span>
            </button>
            <button
              type="button"
              aria-label="收起自定义模型输入"
              onClick={() => setAddOpen(false)}
              className={`${ICON_BUTTON} text-[#6E6259] hover:bg-[#EFE9DF]`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
          <p role="status" aria-live="polite" className="text-[11px] text-[#8A4B12] empty:sr-only">
            {addNote}
          </p>
        </form>
      )}

      {/* Probe candidates (never persists until saved) */}
      {probe && (
        <div
          data-testid={testIds.probePanel}
          className="rounded-xl bg-[#FAF7F2] border border-[#DFD4C4] p-3 space-y-2.5"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="space-y-1 min-w-0">
              <p className="flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
                <Radar className="w-3.5 h-3.5 text-[#456B54] shrink-0" aria-hidden="true" />
                <span>{probe.note ?? '获取模型列表'}</span>
              </p>
              {!probe.error && (
                <p className="text-[11px] text-[#6E6259]">
                  勾选后点击「保存模型列表」才会写入；不保存刷新页面不会改动配置。
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={() => setProbe(null)}
              aria-label="关闭模型候选面板"
              className={`${ICON_BUTTON} text-[#6E6259] hover:bg-[#EFE9DF]`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          {probe.error ? (
            <div
              role="alert"
              className="flex items-start gap-2 p-2.5 rounded-lg bg-[#FDF0EF] border border-[#F3C4C1] text-xs text-[#9E2F2A]"
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <div className="min-w-0 space-y-1">
                <p className="break-words">{probe.error}</p>
                <p className="text-[#7A3B1C]">
                  部分专用向量 / 重排 / 决策接口不提供 /models：可直接{' '}
                  <button
                    type="button"
                    onClick={openAddForm}
                    className={`font-semibold underline underline-offset-2 rounded cursor-pointer ${FOCUS_RING}`}
                  >
                    手动添加模型
                  </button>
                  ，再用 🔌 实测连通。
                </p>
              </div>
            </div>
          ) : probe.candidates.length === 0 ? (
            <p className="text-xs text-[#6E6259]">上游未返回可用模型 ID，可改用「自定义模型」手动添加。</p>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="relative flex-1 min-w-[160px]">
                  <Search
                    className="w-3.5 h-3.5 text-[#6E6259] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                    aria-hidden="true"
                  />
                  <input
                    type="search"
                    value={probe.search}
                    onChange={(e) =>
                      setProbe((prev) => (prev ? { ...prev, search: e.target.value } : prev))
                    }
                    placeholder="筛选候选模型…"
                    aria-label="筛选候选模型"
                    className={`w-full min-h-[32px] pl-8 pr-2.5 rounded-lg bg-white border border-[#E8E0D5] text-xs text-[#2C2520] placeholder:text-[#8A7D72] focus:border-[#C86D4E] ${FOCUS_RING}`}
                  />
                </div>
                <div className="flex items-center gap-1 text-xs">
                  <button
                    type="button"
                    onClick={() => setCandidateSelection(visibleCandidates, Boolean(probeQuery))}
                    className={`px-1.5 py-1 rounded text-[#2F543E] hover:underline cursor-pointer ${FOCUS_RING}`}
                  >
                    全选当前 ({visibleCandidates.length})
                  </button>
                  <span className="text-[#B5A99C]" aria-hidden="true">
                    |
                  </span>
                  <button
                    type="button"
                    onClick={() => setCandidateSelection([], false)}
                    className={`px-1.5 py-1 rounded text-[#5C5048] hover:underline cursor-pointer ${FOCUS_RING}`}
                  >
                    清空
                  </button>
                </div>
              </div>

              <div className="max-h-52 overflow-y-auto grid grid-cols-1 sm:grid-cols-2 gap-1.5 pr-1">
                {visibleCandidates.map((modelId) => {
                  const checked = probe.selected.has(modelId);
                  return (
                    <label
                      key={modelId}
                      className={`flex items-center gap-2 min-h-[32px] px-2.5 py-1.5 rounded-lg border text-xs font-mono cursor-pointer motion-safe:transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-1 has-[:focus-visible]:outline-[#B35B3D] ${
                        checked
                          ? 'bg-[#FCEEE8] border-[#E8BFA9] text-[#2C2520]'
                          : 'bg-white border-[#EAE2D7] text-[#5C5048] hover:bg-[#FAF7F2]'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleCandidate(modelId)}
                        className="accent-[#C86D4E] shrink-0"
                      />
                      <span className="break-all">{modelId}</span>
                    </label>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#EAE2D7]">
                <span className="text-xs text-[#6E6259]">
                  已勾选 <strong className="text-[#2C2520]">{probe.selected.size}</strong> 个模型
                </span>
                <button
                  type="button"
                  data-testid={testIds.saveProbed}
                  disabled={saving !== null}
                  onClick={() => void handleSaveProbed()}
                  className={`inline-flex items-center gap-1.5 min-h-[36px] px-3.5 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                >
                  {saving?.kind === 'probe' ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <Check className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>保存模型列表</span>
                </button>
              </div>
            </>
          )}
        </div>
      )}

      {/* Model rows */}
      {models.length === 0 ? (
        <div className="rounded-xl border border-dashed border-[#DFD5C7] bg-[#FDFBF7] px-3 py-3 text-[11px] leading-relaxed text-[#6E6259] space-y-1">
          <p>暂无已配置模型，可点「获取模型列表」自动拉取或「+ 自定义模型」手动添加。</p>
          {isDedicated && (
            <p>部分专用向量 / 重排 / 决策接口不提供 /models，可直接手动添加并用 🔌 实测。</p>
          )}
        </div>
      ) : visibleModels.length === 0 ? (
        <p className="px-1 py-2 text-[11px] text-[#6E6259]">没有匹配「{search.trim()}」的模型。</p>
      ) : (
        <ul
          aria-labelledby={headingId}
          className="rounded-xl border border-[#EFE8DC] bg-white divide-y divide-[#EFE8DC]"
        >
          {visibleModels.map((modelId) => {
            const capability = resolveModelCapability(protocol, modelId);
            const decisionProtocol =
              capability === 'decision' ? inferDecisionProtocolForModel(protocol, modelId) : null;
            const decisionEndpointHint = decisionProtocol
              ? getDecisionProtocolEndpointHint(decisionProtocol)
              : null;
            const isCrossProtocolDecision = !isDedicated && decisionEndpointHint !== null;
            const testState = tests[modelId];
            const isTesting = testState?.status === 'testing';
            const result = testState?.status === 'done' ? testState.result : null;
            const isRemoving = saving?.kind === 'remove' && saving.modelId === modelId;
            const isActiveDefaultDecision =
              capability === 'decision' &&
              Boolean(activeDefaultDecisionModelId) &&
              activeDefaultDecisionModelId === modelId;
            const successWarning =
              result && result.ok ? extractModelTestWarning(result) : null;
            const failureDiag =
              result && !result.ok ? formatModelTestFailureDiagnostic(result) : null;
            return (
              <li key={modelId} className="flex items-start gap-2 px-3 py-2 min-w-0">
                <div className="flex-1 min-w-0 space-y-1.5 pt-1.5">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    <span className="font-mono text-xs sm:text-sm font-medium text-[#2C2520] break-all">
                      {modelId}
                    </span>
                    <span
                      title={
                        decisionEndpointHint
                          ? `${DECISION_CAPABILITY_SCOPE_LABEL} · 将自动走 ${decisionEndpointHint}`
                          : capability === 'decision'
                            ? DECISION_CAPABILITY_SCOPE_LABEL
                            : undefined
                      }
                      className={`px-1.5 py-0.5 rounded text-[10px] font-medium shrink-0 ${CAPABILITY_TAG_CLASS[capability]}`}
                    >
                      {CAPABILITY_LABELS[capability]}
                    </span>
                    {isCrossProtocolDecision && (
                      <span
                        title={`通用协议下自动识别为${DECISION_CAPABILITY_SCOPE_LABEL}，将自动走 ${decisionEndpointHint}`}
                        className="px-1.5 py-0.5 rounded bg-[#F5F9F8] border border-[#CBE5DE] text-[#1E5A50] text-[10px] font-mono shrink-0"
                      >
                        将自动走 {decisionEndpointHint}
                      </span>
                    )}
                    {capability === 'decision' &&
                      onSetAsDefaultDecision &&
                      (isActiveDefaultDecision ? (
                        <span
                          data-testid={`model-default-decision-active-${rowTestIdScope}-${modelId}`}
                          className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#E7F4F1] border border-[#B7DDD3] text-[#1E5A50] text-[10px] font-semibold shrink-0"
                        >
                          <Check className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                          <span>当前默认决策</span>
                        </span>
                      ) : (
                        <button
                          type="button"
                          data-testid={`model-set-default-decision-${rowTestIdScope}-${modelId}`}
                          onClick={() => onSetAsDefaultDecision(modelId)}
                          className={`inline-flex items-center gap-1 min-h-[26px] pointer-coarse:min-h-11 px-2 py-0.5 rounded-md bg-[#F5F9F8] hover:bg-[#E7F4F1] border border-[#CBE5DE] text-[#1E5A50] text-[10px] font-medium shrink-0 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                        >
                          <span>设为默认决策</span>
                        </button>
                      ))}
                  </div>
                  <div role="status" aria-live="polite" className="empty:sr-only">
                    {isTesting ? (
                      <span className="inline-flex items-center gap-1 text-[11px] text-[#6E6259]">
                        <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                        测试中…
                      </span>
                    ) : result && result.ok ? (
                      <div className="space-y-1 min-w-0">
                        <button
                          type="button"
                          onClick={() => void handleTest(modelId)}
                          title={buildTestTitle(result)}
                          aria-label={`${formatModelTestBadge(result)}${successWarning ? `，${successWarning}` : ''}，点击重新测试`}
                          className={`max-w-full px-1.5 py-0.5 rounded-md border text-[11px] font-medium tabular-nums text-left break-words cursor-pointer bg-[#ECF4EE] border-[#C9E0CF] text-[#2F543E] ${FOCUS_RING}`}
                        >
                          {formatModelTestBadge(result)}
                        </button>
                        {successWarning && (
                          <p
                            data-testid={`model-test-warning-${rowTestIdScope}-${modelId}`}
                            className="flex items-start gap-1.5 rounded-lg bg-[#FEF6E7] border border-[#ECC88B] px-2 py-1 text-[11px] leading-snug text-[#7C4612] break-words"
                          >
                            <AlertCircle
                              className="w-3.5 h-3.5 text-[#B86A14] shrink-0 mt-0.5"
                              aria-hidden="true"
                            />
                            <span>{successWarning}</span>
                          </p>
                        )}
                      </div>
                    ) : failureDiag ? (
                      <div
                        data-testid={`model-test-error-${rowTestIdScope}-${modelId}`}
                        className="rounded-lg bg-[#FDF0EF] border border-[#F3C4C1] px-2.5 py-2 text-[11px] text-[#9E2F2A] space-y-1 min-w-0"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                            <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span className="font-semibold">测试失败</span>
                            {failureDiag.statusLabel && (
                              <span className="px-1.5 py-px rounded bg-white/80 border border-[#F3C4C1] font-mono text-[10px] font-semibold tabular-nums">
                                {failureDiag.statusLabel}
                              </span>
                            )}
                          </div>
                          <button
                            type="button"
                            onClick={() => void handleTest(modelId)}
                            className={`px-1.5 py-0.5 rounded bg-white/80 hover:bg-white border border-[#EAB7B3] text-[10px] font-medium text-[#9E2F2A] shrink-0 cursor-pointer ${FOCUS_RING}`}
                          >
                            重试
                          </button>
                        </div>
                        <p className="leading-relaxed break-words whitespace-pre-wrap text-[#7E231F]">
                          {failureDiag.errorText}
                        </p>
                        {failureDiag.endpointUrl && (
                          <p className="font-mono text-[10px] leading-snug text-[#8C4A46] break-all">
                            端点：{failureDiag.endpointUrl}
                          </p>
                        )}
                      </div>
                    ) : null}
                  </div>
                </div>

                <div className="flex items-center gap-0.5 shrink-0">
                  <button
                    type="button"
                    data-testid={`model-test-${rowTestIdScope}-${modelId}`}
                    disabled={isTesting}
                    aria-busy={isTesting || undefined}
                    aria-label={
                      capability === 'decision'
                        ? `测试决策模型连通性：${modelId}`
                        : `测试模型连通性：${modelId}`
                    }
                    title={
                      capability === 'decision'
                        ? decisionEndpointHint
                          ? `测试决策模型连通性（将自动走 ${decisionEndpointHint}）`
                          : '测试决策模型连通性（决策探针）'
                        : '测试模型连通性'
                    }
                    onClick={() => void handleTest(modelId)}
                    className={`${ICON_BUTTON} text-[#2F543E] hover:bg-[#ECF4EE] hover:border-[#C9E0CF]`}
                  >
                    {isTesting ? (
                      <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <PlugZap className="w-4 h-4" aria-hidden="true" />
                    )}
                  </button>
                  <button
                    type="button"
                    data-testid={`model-remove-${rowTestIdScope}-${modelId}`}
                    disabled={saving !== null}
                    aria-busy={isRemoving || undefined}
                    aria-label={`删除模型：${modelId}`}
                    title="删除模型"
                    onClick={() => void handleRemove(modelId)}
                    className={`${ICON_BUTTON} text-[#A63530] hover:bg-[#FDF0EF] hover:border-[#F3C4C1]`}
                  >
                    {isRemoving ? (
                      <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <Trash2 className="w-4 h-4" aria-hidden="true" />
                    )}
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
