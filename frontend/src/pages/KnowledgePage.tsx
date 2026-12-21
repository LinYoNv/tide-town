import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import {
  AlertTriangle,
  BookMarked,
  BookOpen,
  Brain,
  Check,
  ChevronDown,
  ChevronUp,
  Download,
  Edit3,
  Heart,
  Layers,
  Loader2,
  Pin,
  PinOff,
  Play,
  Plus,
  RefreshCw,
  Search,
  Shield,
  ShieldAlert,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { StorybookAvatar } from '../components/TownMapSvg';
import { api } from '../lib/api';
import {
  INVALID_EVENT_TIME_ERROR,
  normalizeEventTimeForInput,
  resolveMemoryDateBadge,
  validateEventTimeInput,
} from '../lib/memoryDateHelpers';
import type {
  Character,
  CharacterCoreCard,
  CoreCardKind,
  CoreCardUpsertPayload,
  MemoryAtomType,
  MemoryDurability,
  MemoryImprintLevel,
  MemoryItem,
  MemoryMentionPolicy,
  MemoryPolarity,
  MemoryRecallTestResult,
  MemoryTier,
  MemoryUpsertPayload,
  TownPlace,
  WorldbookEntry,
  WorldbookEntryUpsertPayload,
  WorldbookImportResult,
  WorldbookInsertionSlot,
  WorldbookSecondaryLogic,
  WorldbookTestResult,
  WorldbookTriggerMode,
} from '../lib/types';
import { useAppStore } from '../stores/appStore';

const HAS_NATIVE_FOCUSGROUP =
  typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'focusGroup');

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const TAB_FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';
const INPUT_FOCUS_WARM =
  'focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';
const INPUT_FOCUS_SAGE =
  'focus:border-[#5E836D] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#456B54]';

function scrollTabIntoView(el: HTMLElement | null) {
  el?.scrollIntoView({
    block: 'nearest',
    inline: 'nearest',
    container: 'nearest',
  } as ScrollIntoViewOptions);
}

function handleTabListKeyDown(e: KeyboardEvent<HTMLDivElement>) {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const isArrow = e.key === 'ArrowLeft' || e.key === 'ArrowRight';
  const isEdge = e.key === 'Home' || e.key === 'End';
  if (!isArrow && !isEdge) return;
  // Let native focusgroup handle ArrowLeft/ArrowRight where supported;
  // always handle Home/End explicitly so both native and fallback paths work identically.
  if (HAS_NATIVE_FOCUSGROUP && isArrow) return;

  const tabs = Array.from(
    e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'),
  );
  if (tabs.length <= 1) return;
  const currentIndex = tabs.indexOf(document.activeElement as HTMLButtonElement);
  if (currentIndex === -1) return;

  e.preventDefault();
  let nextIndex = currentIndex;
  if (e.key === 'ArrowRight') nextIndex = (currentIndex + 1) % tabs.length;
  else if (e.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
  else if (e.key === 'Home') nextIndex = 0;
  else if (e.key === 'End') nextIndex = tabs.length - 1;

  const nextTab = tabs[nextIndex];
  nextTab?.focus();
  scrollTabIntoView(nextTab ?? null);
}

function truncateExcerpt(text: string, maxLen = 64): string {
  const singleLine = text.replace(/\s+/g, ' ').trim();
  if (singleLine.length <= maxLen) return singleLine;
  return `${singleLine.slice(0, maxLen)}…`;
}

type MainTab = 'memory' | 'worldbook';
type MemoryFilter =
  | 'all'
  | 'imprint'
  | 'pinned'
  | 'atom'
  | 'episodic'
  | 'self_experience'
  | 'diary'
  | 'superseded';

const CORE_CARD_KINDS: Array<{ value: CoreCardKind; label: string; badgeCls: string }> = [
  { value: 'address', label: '专属称呼', badgeCls: 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D5C8]' },
  { value: 'profile', label: '画像偏好', badgeCls: 'bg-[#EEF4F0] text-[#3F6B51] border-[#CFE3D6]' },
  { value: 'boundary', label: '忌口禁忌', badgeCls: 'bg-[#FDF0EF] text-[#9E2F2A] border-[#F3C4C1]' },
  { value: 'relationship', label: '关系定位', badgeCls: 'bg-[#F5EEF8] text-[#7A4C8F] border-[#E4D4EC]' },
  { value: 'promise', label: '未竟承诺', badgeCls: 'bg-[#FDF4E2] text-[#9A6520] border-[#EFE0B9]' },
  { value: 'rule', label: '相处约定', badgeCls: 'bg-[#EEF2F7] text-[#455F7A] border-[#D3DFEC]' },
];

const MEMORY_FILTERS: Array<{ key: MemoryFilter; label: string }> = [
  { key: 'all', label: '全部' },
  { key: 'imprint', label: '刻骨原话' },
  { key: 'pinned', label: '置顶' },
  { key: 'atom', label: '原子事实' },
  { key: 'episodic', label: '情景' },
  { key: 'self_experience', label: '自我小经历' },
  { key: 'diary', label: '日记' },
  { key: 'superseded', label: '已替代历史' },
];

const TIER_LABELS: Record<string, { label: string; cls: string }> = {
  pinned: { label: '置顶记忆', cls: 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D5C8]' },
  atom: { label: '原子事实', cls: 'bg-[#EEF4F0] text-[#3F6B51] border-[#CFE3D6]' },
  episodic: { label: '情景记忆', cls: 'bg-[#EEF2F7] text-[#455F7A] border-[#D3DFEC]' },
  self_experience: { label: '自我小经历', cls: 'bg-[#F5EEF8] text-[#7A4C8F] border-[#E4D4EC]' },
  diary: { label: '角色日记', cls: 'bg-[#FDF4E2] text-[#9A6520] border-[#EFE0B9]' },
};

const MENTION_POLICY_LABELS: Record<string, { label: string; cls: string }> = {
  direct: { label: '直接提及', cls: 'bg-[#F4EFE6] text-[#5C5047]' },
  soft_echo: { label: '轻声呼应', cls: 'bg-[#EEF4F0] text-[#3F6B51]' },
  tone_only: { label: '仅定基调', cls: 'bg-[#F5EEF8] text-[#7A4C8F]' },
  avoid_unless_asked: { label: '避谈除非主动问', cls: 'bg-[#FDF0EF] text-[#9E2F2A]' },
};

const ROUTE_LAYER_LABELS: Record<string, string> = {
  skip_low_info: '跳过翻旧账（低信息寒暄）',
  live_state_only: '聚焦当下状态（拦截旧流水账）',
  time_window: '时间窗口切片召回',
  standard_recall: '标准多路混合召回',
};

const UPDATED_BY_LABELS: Record<string, string> = {
  user: '手动维护',
  auto_accepted: '自动接纳',
  curator: '一句话纠偏',
};

const TRIGGER_MODE_LABELS: Record<WorldbookTriggerMode, string> = {
  constant: '常驻生效',
  keyword: '关键词触发',
  regex: '正则触发',
};

const SECONDARY_LOGIC_LABELS: Record<WorldbookSecondaryLogic, string> = {
  and_any: 'AND ANY（含任一次关键词）',
  and_all: 'AND ALL（含全部次关键词）',
  not_any: 'NOT ANY（排除：含任一则不触发）',
};

function parseListInput(raw: string): string[] {
  return raw
    .split(/[\n,，]+/)
    .map((item) => item.trim())
    .filter((item) => item.length > 0);
}

function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function formatScore(val: number | undefined): string {
  if (val === undefined || !Number.isFinite(val)) return '-';
  return val.toFixed(3);
}

function kindMeta(kind: string): { label: string; badgeCls: string } {
  return (
    CORE_CARD_KINDS.find((k) => k.value === kind) ?? {
      label: kind || '资料',
      badgeCls: 'bg-[#F4EFE6] text-[#6E6259] border-[#E8E0D5]',
    }
  );
}

// ============================================================================
// Subcomponent 1: Character-Isolated Core Cards ("她眼中的你 · 专属核心人物卡")
// ============================================================================

interface CoreCardFormState {
  label: string;
  kind: CoreCardKind;
  content: string;
  priority: number;
  enabled: boolean;
}

const DEFAULT_CORE_CARD_FORM: CoreCardFormState = {
  label: '',
  kind: 'profile',
  content: '',
  priority: 60,
  enabled: true,
};

function CoreCardsPanel({
  character,
  cards,
  loading,
  onReload,
}: {
  character: Character;
  cards: CharacterCoreCard[];
  loading: boolean;
  onReload: () => Promise<void>;
}) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const [editorOpen, setEditorOpen] = useState(false);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [form, setForm] = useState<CoreCardFormState>(DEFAULT_CORE_CARD_FORM);
  const [saving, setSaving] = useState(false);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [pendingDeleteCard, setPendingDeleteCard] = useState<CharacterCoreCard | null>(null);

  useEffect(() => {
    setEditorOpen(false);
    setEditingId(null);
    setForm(DEFAULT_CORE_CARD_FORM);
    setPendingDeleteCard(null);
  }, [character.id]);

  const openCreate = () => {
    setEditingId(null);
    setForm(DEFAULT_CORE_CARD_FORM);
    setEditorOpen(true);
  };

  const openEdit = (card: CharacterCoreCard) => {
    const validKind = CORE_CARD_KINDS.some((k) => k.value === card.kind)
      ? (card.kind as CoreCardKind)
      : 'profile';
    setEditingId(card.id);
    setForm({
      label: card.label,
      kind: validKind,
      content: card.content,
      priority: card.priority,
      enabled: card.enabled,
    });
    setEditorOpen(true);
  };

  const handleSave = async () => {
    const labelTrimmed = form.label.trim();
    if (!labelTrimmed) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '请填写核心卡标题（label）' });
      return;
    }
    if (!form.content.trim()) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '请填写核心卡内容' });
      return;
    }
    const clampedPriority = Math.max(0, Math.min(100, Math.round(Number(form.priority) || 0)));
    setSaving(true);
    try {
      const payload: CoreCardUpsertPayload = {
        character_id: character.id,
        label: labelTrimmed,
        kind: form.kind,
        content: form.content,
        priority: clampedPriority,
        enabled: form.enabled,
      };
      if (editingId !== null) {
        await api.updateCoreCard(editingId, payload);
        pushToast({ type: 'success', message: `已更新「${character.name}」的核心人物卡` });
      } else {
        await api.createCoreCard(payload);
        pushToast({ type: 'success', message: `已为「${character.name}」新增核心人物卡` });
      }
      setEditorOpen(false);
      setEditingId(null);
      setForm(DEFAULT_CORE_CARD_FORM);
      await onReload();
    } catch (err) {
      pushApiError(err, '保存核心人物卡失败');
    } finally {
      setSaving(false);
    }
  };

  const handleToggle = async (card: CharacterCoreCard) => {
    setBusyId(card.id);
    try {
      await api.updateCoreCard(card.id, {
        character_id: character.id,
        enabled: !card.enabled,
      });
      pushToast({
        type: 'success',
        message: !card.enabled ? `已启用「${card.label}」` : `已停用「${card.label}」`,
      });
      await onReload();
    } catch (err) {
      pushApiError(err, '切换核心卡状态失败');
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (card: CharacterCoreCard) => {
    setBusyId(card.id);
    try {
      await api.deleteCoreCard(card.id, character.id);
      if (editingId === card.id) {
        setEditorOpen(false);
        setEditingId(null);
      }
      pushToast({ type: 'success', message: `已删除核心卡「${card.label}」` });
      await onReload();
    } catch (err) {
      pushApiError(err, '删除核心人物卡失败');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section
      data-testid="core-cards-section"
      className="bg-white rounded-2xl border border-[#E8E0D5] p-4 sm:p-5 shadow-[0_2px_12px_rgba(44,37,32,0.03)] space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <Heart className="w-4 h-4 text-[#C86D4E] shrink-0" />
            <h2 className="text-[15px] font-semibold text-[#2C2520]">
              她眼中的你 · 专属核心人物卡
            </h2>
            <span className="text-[11px] px-2 py-0.5 rounded-full bg-[#FCEEE8] text-[#B35B3D] font-medium">
              {cards.filter((c) => c.enabled).length} / {cards.length} 启用
            </span>
          </div>
          <p className="text-xs text-[#8C7F74] mt-1 leading-relaxed">
            仅常驻注入「{character.name}」的静态前缀（<code className="font-mono">char_core_card</code>），称呼、忌口、关系定位与重要承诺零漏召回。
          </p>
        </div>
        <button
          type="button"
          data-testid="core-card-add-btn"
          onClick={openCreate}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B55E41] transition-colors cursor-pointer shrink-0"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>新增核心卡</span>
        </button>
      </div>

      {editorOpen && (
        <div className="rounded-xl border border-[#E6D6C7] bg-[#FAF7F2] p-3.5 sm:p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-[#2C2520]">
              {editingId !== null ? `编辑核心卡 #${editingId}` : `为「${character.name}」新增核心人物卡`}
            </span>
            <button
              type="button"
              onClick={() => setEditorOpen(false)}
              className="p-1 text-[#8C7F74] hover:text-[#2C2520] cursor-pointer"
              aria-label="关闭表单"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">标签名称（唯一）</span>
              <input
                type="text"
                data-testid="core-card-label-input"
                value={form.label}
                onChange={(e) => setForm((prev) => ({ ...prev, label: e.target.value }))}
                placeholder="例如：芒果过敏 / 专属称呼"
                className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_WARM}`}
              />
            </label>
            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">分类（kind）</span>
              <select
                data-testid="core-card-kind-select"
                value={form.kind}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, kind: e.target.value as CoreCardKind }))
                }
                className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_WARM}`}
              >
                {CORE_CARD_KINDS.map((k) => (
                  <option key={k.value} value={k.value}>
                    {k.label} ({k.value})
                  </option>
                ))}
              </select>
            </label>
            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">优先级（0–100，越大越靠前）</span>
              <input
                type="number"
                min={0}
                max={100}
                data-testid="core-card-priority-input"
                value={form.priority}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, priority: Number(e.target.value) }))
                }
                className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_WARM}`}
              />
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-[11px] font-medium text-[#6E6259]">内容</span>
            <textarea
              rows={2}
              data-testid="core-card-content-input"
              value={form.content}
              onChange={(e) => setForm((prev) => ({ ...prev, content: e.target.value }))}
              placeholder="写下她需要永远牢记的称呼、忌口、关系或未竟承诺…"
              className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] leading-relaxed ${INPUT_FOCUS_WARM}`}
            />
          </label>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <label className="inline-flex items-center gap-2 text-xs text-[#6E6259] cursor-pointer">
              <input
                type="checkbox"
                data-testid="core-card-enabled-checkbox"
                checked={form.enabled}
                onChange={(e) => setForm((prev) => ({ ...prev, enabled: e.target.checked }))}
                className="accent-[#C86D4E] rounded"
              />
              <span>启用并常驻静态前缀</span>
            </label>
            <div className="flex items-center gap-2">
              <button
                type="button"
                data-testid="core-card-cancel-btn"
                onClick={() => setEditorOpen(false)}
                className="px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-white text-xs text-[#6E6259] hover:bg-[#F5EFE6] cursor-pointer"
              >
                取消
              </button>
              <button
                type="button"
                data-testid="core-card-save-btn"
                disabled={saving}
                onClick={() => void handleSave()}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B55E41] disabled:opacity-60 cursor-pointer"
              >
                {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
                <span>保存核心卡</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center py-6 text-xs text-[#8C7F74] gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C86D4E]" />
          <span>正在加载核心人物卡…</span>
        </div>
      ) : cards.length === 0 ? (
        <div className="rounded-xl border border-dashed border-[#E8E0D5] bg-[#FAF7F2]/70 py-6 px-4 text-center text-xs text-[#8C7F74]">
          「{character.name}」还没有专属核心人物卡，点击右上角「新增核心卡」即可记录专属称呼、忌口或约定。
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {cards.map((card) => {
            const km = kindMeta(card.kind);
            const busy = busyId === card.id;
            return (
              <div
                key={card.id}
                data-testid={`core-card-item-${card.id}`}
                className={`rounded-xl border p-3.5 transition-colors min-w-0 ${
                  card.enabled
                    ? 'bg-[#FFFDFA] border-[#E8E0D5]'
                    : 'bg-[#F7F4EF] border-[#EAE3D8] opacity-70'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    <span className="text-xs font-semibold text-[#2C2520] break-words">
                      {card.label}
                    </span>
                    <span className={`text-[10px] px-1.5 py-0.5 rounded-md border ${km.badgeCls}`}>
                      {km.label}
                    </span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded-md bg-[#F4EFE6] text-[#6E6259] font-mono">
                      P{card.priority}
                    </span>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      data-testid={`core-card-toggle-${card.id}`}
                      disabled={busy}
                      onClick={() => void handleToggle(card)}
                      className={`px-2 py-0.5 rounded-lg text-[10px] font-medium border cursor-pointer transition-colors ${
                        card.enabled
                          ? 'bg-[#ECF4EE] text-[#3F6B51] border-[#C9E0CF]'
                          : 'bg-white text-[#8C7F74] border-[#E8E0D5]'
                      }`}
                    >
                      {card.enabled ? '已启用' : '已停用'}
                    </button>
                    <button
                      type="button"
                      data-testid={`core-card-edit-${card.id}`}
                      disabled={busy}
                      onClick={() => openEdit(card)}
                      aria-label={`编辑核心卡「${card.label}」`}
                      className={`p-1.5 rounded-lg text-[#6E6259] hover:bg-[#F4EFE6] hover:text-[#2C2520] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      <Edit3 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      data-testid={`core-card-delete-${card.id}`}
                      disabled={busy}
                      onClick={() => setPendingDeleteCard(card)}
                      aria-label={`删除核心卡「${card.label}」`}
                      className={`p-1.5 rounded-lg text-[#9E2F2A] hover:bg-[#FDF0EF] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      {busy ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                      ) : (
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>
                <p className="mt-2 text-xs text-[#3C332C] leading-relaxed whitespace-pre-wrap break-words">
                  {card.content}
                </p>
                <div className="mt-2 flex items-center justify-between text-[10px] text-[#9C8F84]">
                  <span>来源：{UPDATED_BY_LABELS[card.updated_by] ?? card.updated_by}</span>
                  <span>{formatDateTime(card.updated_at)}</span>
                </div>
              </div>
            );
          })}
        </div>
      )}

      <ConfirmDialog
        open={Boolean(pendingDeleteCard)}
        title={pendingDeleteCard ? `删除核心人物卡「${pendingDeleteCard.label}」？` : '删除核心人物卡'}
        description={
          pendingDeleteCard
            ? `确定删除「${character.name}」的核心人物卡「${pendingDeleteCard.label}」吗？删除后将不再常驻注入静态前缀，此操作不可撤销。`
            : ''
        }
        confirmLabel="确认删除"
        cancelLabel="取消"
        danger
        testId="core-card-delete-dialog"
        cancelTestId="core-card-delete-cancel-btn"
        confirmTestId="core-card-delete-confirm-btn"
        onConfirm={() => {
          const target = pendingDeleteCard;
          setPendingDeleteCard(null);
          if (target) void handleDelete(target);
        }}
        onCancel={() => setPendingDeleteCard(null)}
      />
    </section>
  );
}

// ============================================================================
// Subcomponent 2: Single-Character Memory Recall Tester (Read-only)
// ============================================================================

function RecallTesterPanel({ character }: { character: Character }) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const [query, setQuery] = useState('');
  const [maxChars, setMaxChars] = useState('');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<MemoryRecallTestResult | null>(null);
  const reqSeqRef = useRef(0);

  useEffect(() => {
    reqSeqRef.current += 1;
    setResult(null);
    setRunning(false);
  }, [character.id]);

  const handleRunTest = async () => {
    const q = query.trim();
    if (!q) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '请输入召回测试语句' });
      return;
    }
    const seq = ++reqSeqRef.current;
    setRunning(true);
    try {
      const parsedMax = maxChars.trim() ? Number.parseInt(maxChars.trim(), 10) : undefined;
      const res = await api.recallTestMemory({
        character_id: character.id,
        query: q,
        max_chars: parsedMax && Number.isFinite(parsedMax) && parsedMax > 0 ? parsedMax : undefined,
      });
      if (seq !== reqSeqRef.current) return;
      setResult(res);
    } catch (err) {
      if (seq !== reqSeqRef.current) return;
      pushApiError(err, '召回测试失败');
    } finally {
      if (seq === reqSeqRef.current) {
        setRunning(false);
      }
    }
  };

  return (
    <section
      data-testid="memory-recall-tester"
      className="bg-white rounded-2xl border border-[#E8E0D5] p-4 sm:p-5 shadow-[0_2px_12px_rgba(44,37,32,0.03)] space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <Search className="w-4 h-4 text-[#5E836D] shrink-0" />
            <h2 className="text-[15px] font-semibold text-[#2C2520]">
              单角色召回调试器（仅检索「{character.name}」）
            </h2>
          </div>
          <p className="text-xs text-[#8C7F74] mt-1 leading-relaxed">
            只读演练 0ms 回合路由、FTS5 / 向量 / 图谱混合召回与表达分寸过滤，绝不递增 <code className="font-mono">reinforcement_count</code>。
          </p>
        </div>
      </div>

      <div className="flex flex-col sm:flex-row gap-2.5">
        <input
          type="text"
          data-testid="recall-query-input"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !(e.nativeEvent.isComposing || e.keyCode === 229)) {
              e.preventDefault();
              void handleRunTest();
            }
          }}
          placeholder="输入测试消息，如：摸摸头 / 昨天聊了啥 / 帮我点杯水果茶 / 秘境星辰钥匙…"
          className={`flex-1 min-w-0 px-3.5 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] focus:bg-white ${INPUT_FOCUS_SAGE}`}
        />
        <input
          type="number"
          min={100}
          max={20000}
          value={maxChars}
          onChange={(e) => setMaxChars(e.target.value)}
          placeholder="预算字符（可选）"
          aria-label="最大字符预算"
          className={`w-full sm:w-36 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] focus:bg-white ${INPUT_FOCUS_SAGE}`}
        />
        <button
          type="button"
          data-testid="recall-test-btn"
          disabled={running}
          onClick={() => void handleRunTest()}
          className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-[#5E836D] text-white text-xs font-medium hover:bg-[#4F715D] disabled:opacity-60 transition-colors cursor-pointer shrink-0"
        >
          {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
          <span>运行召回测试</span>
        </button>
      </div>

      {result && (
        <div className="space-y-4 pt-1">
          {/* Route Layer & Degraded Badges */}
          <div className="flex flex-wrap items-center gap-2">
            <span
              data-testid="recall-route-layer"
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#EEF4F0] border border-[#CFE3D6] text-[#355A44] text-xs font-medium"
            >
              <Layers className="w-3.5 h-3.5 shrink-0" />
              <span className="font-mono">{result.route_layer}</span>
              {ROUTE_LAYER_LABELS[result.route_layer] && (
                <span className="text-[11px] opacity-85">
                  · {ROUTE_LAYER_LABELS[result.route_layer]}
                </span>
              )}
            </span>

            {result.window_label && (
              <span className="px-2 py-1 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] text-[#6E6259]">
                时间窗：{result.window_label}
              </span>
            )}

            {result.degraded_to_fts && (
              <span
                data-testid="recall-degraded-badge"
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#FDF4E2] border border-[#ECD39E] text-[#9A6520] text-xs font-medium"
              >
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>已降级纯 FTS5（Embedding 不可用）</span>
              </span>
            )}

            {result.route_reason && (
              <span className="text-[11px] text-[#8C7F74] break-words">
                理由：{result.route_reason}
              </span>
            )}
          </div>

          {/* Recalled Hits */}
          <div data-testid="recall-hits-list" className="space-y-2">
            <div className="text-xs font-semibold text-[#2C2520]">
              命中记忆（{result.recalled.length} 条）
            </div>
            {result.recalled.length === 0 ? (
              <div className="rounded-xl border border-dashed border-[#E8E0D5] bg-[#FAF7F2]/60 px-3.5 py-3 text-xs text-[#8C7F74]">
                本轮未召回任何长期记忆（可能已被回合路由跳过或当前角色记忆桶无匹配项）。
              </div>
            ) : (
              <div className="space-y-2">
                {result.recalled.map((hit, idx) => {
                  const tm = hit.tier ? TIER_LABELS[hit.tier] : undefined;
                  const mp = hit.mention_policy ? MENTION_POLICY_LABELS[hit.mention_policy] : undefined;
                  return (
                    <div
                      key={`${hit.id}-${idx}`}
                      className="rounded-xl border border-[#E8E0D5] bg-[#FFFDFA] p-3 space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                        <span className="font-mono font-semibold text-[#6E6259]">#{hit.id}</span>
                        {tm && (
                          <span className={`px-1.5 py-0.5 rounded-md border text-[10px] ${tm.cls}`}>
                            {tm.label}
                          </span>
                        )}
                        {hit.imprint_level === 'imprint' && (
                          <span className="px-1.5 py-0.5 rounded-md bg-[#FCEEE8] text-[#B35B3D] border border-[#F3D5C8] text-[10px] font-medium">
                            刻骨原话
                          </span>
                        )}
                        {mp && (
                          <span className={`px-1.5 py-0.5 rounded-md text-[10px] ${mp.cls}`}>
                            {mp.label}
                          </span>
                        )}
                        {hit.score !== undefined && (
                          <span className="ml-auto font-mono text-[10px] px-1.5 py-0.5 rounded bg-[#EEF4F0] text-[#355A44]">
                            总分 {formatScore(hit.score)}
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">
                        {hit.content}
                      </p>
                      {hit.evidence_excerpt && (
                        <div className="text-[11px] text-[#7D5842] bg-[#FAF3EB] border-l-2 border-[#C86D4E] px-2.5 py-1.5 rounded-r-lg break-words">
                          原话摘录：{hit.evidence_excerpt}
                        </div>
                      )}
                      <div className="flex flex-wrap gap-2 text-[10px] text-[#8C7F74] font-mono pt-0.5">
                        {hit.fts_score !== undefined && <span>FTS:{formatScore(hit.fts_score)}</span>}
                        {hit.vector_score !== undefined && <span>Vec:{formatScore(hit.vector_score)}</span>}
                        {hit.graph_score !== undefined && <span>Graph:{formatScore(hit.graph_score)}</span>}
                        {hit.rerank_score !== undefined && <span>Rerank:{formatScore(hit.rerank_score)}</span>}
                        {hit.freshness !== undefined && <span>Fresh:{formatScore(hit.freshness)}</span>}
                        {hit.channels && hit.channels.length > 0 && (
                          <span>通道:[{hit.channels.join(',')}]</span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Prompt Block Previews */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <div
              data-testid="recall-briefing-preview"
              className="rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] p-3 space-y-1.5 min-w-0"
            >
              <div className="text-[11px] font-semibold text-[#6E6259] font-mono">
                &lt;memory_briefing&gt; 预览
              </div>
              <pre className="text-[11px] text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words font-mono max-h-48 overflow-y-auto">
                {result.memory_briefing_text || '（本轮无 briefing 注入）'}
              </pre>
            </div>
            <div
              data-testid="recall-relevant-preview"
              className="rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] p-3 space-y-1.5 min-w-0"
            >
              <div className="text-[11px] font-semibold text-[#6E6259] font-mono">
                &lt;relevant_memories&gt; 预览
              </div>
              <pre className="text-[11px] text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words font-mono max-h-48 overflow-y-auto">
                {result.relevant_memories_text || '（本轮无 relevant_memories 注入）'}
              </pre>
            </div>
          </div>

          {/* Blocked Candidates */}
          <div
            data-testid="recall-blocked-list"
            className="rounded-xl border border-[#EFE0D4] bg-[#FFFBF7] p-3.5 space-y-2"
          >
            <div className="flex items-center gap-1.5 text-xs font-semibold text-[#7D5842]">
              <ShieldAlert className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" />
              <span>被过滤 / 拦截候选明细（{result.blocked_candidates.length} 条）</span>
            </div>
            {result.blocked_candidates.length === 0 ? (
              <div className="text-[11px] text-[#8C7F74]">本轮无被拦截或裁剪的候选记忆。</div>
            ) : (
              <div className="space-y-1.5">
                {result.blocked_candidates.map((blk, idx) => (
                  <div
                    key={`${blk.id}-${blk.reason}-${idx}`}
                    className="flex flex-wrap items-start gap-2 rounded-lg bg-white border border-[#EFE5DB] px-2.5 py-2 text-xs"
                  >
                    <span className="font-mono text-[11px] text-[#8C7F74] shrink-0">#{blk.id}</span>
                    <span className="px-1.5 py-0.5 rounded bg-[#FDF0EF] border border-[#F3C4C1] text-[#9E2F2A] text-[10px] font-mono shrink-0">
                      {blk.reason}
                    </span>
                    {blk.status && (
                      <span className="px-1.5 py-0.5 rounded bg-[#F4EFE6] text-[#6E6259] text-[10px] font-mono shrink-0">
                        status:{blk.status}
                      </span>
                    )}
                    {blk.mention_policy && (
                      <span className="px-1.5 py-0.5 rounded bg-[#F5EEF8] text-[#7A4C8F] text-[10px] font-mono shrink-0">
                        {blk.mention_policy}
                      </span>
                    )}
                    {blk.content && (
                      <span className="text-[#4A3F38] break-words min-w-0 flex-1">
                        {blk.content}
                      </span>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

// ============================================================================
// Subcomponent 3: Character-Isolated Memory Library List & Editor
// ============================================================================

interface MemoryFormState {
  tier: MemoryTier;
  atom_type: MemoryAtomType;
  durability: MemoryDurability;
  imprint_level: MemoryImprintLevel;
  diary_date: string;
  event_time: string;
  subject: string;
  polarity: MemoryPolarity;
  content: string;
  evidence_excerpt: string;
  topics_text: string;
  importance: number;
  mention_policy: MemoryMentionPolicy;
}

const DEFAULT_MEMORY_FORM: MemoryFormState = {
  tier: 'atom',
  atom_type: 'factual',
  durability: 'normal',
  imprint_level: 'normal',
  diary_date: '',
  event_time: '',
  subject: '',
  polarity: 'affirm',
  content: '',
  evidence_excerpt: '',
  topics_text: '',
  importance: 0.6,
  mention_policy: 'direct',
};

function MemoryLibraryPanel({
  character,
  filter,
  onFilterChange,
  memories,
  loading,
  onReload,
}: {
  character: Character;
  filter: MemoryFilter;
  onFilterChange: (next: MemoryFilter) => void;
  memories: MemoryItem[];
  loading: boolean;
  onReload: () => Promise<void>;
}) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const eventTimeInputId = useId();
  const eventTimeInputRef = useRef<HTMLInputElement | null>(null);

  const [searchText, setSearchText] = useState('');
  const [expandedIds, setExpandedIds] = useState<Record<number, boolean>>({});
  const [editorOpen, setEditorOpen] = useState(false);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [form, setForm] = useState<MemoryFormState>(DEFAULT_MEMORY_FORM);
  const [saving, setSaving] = useState(false);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [pendingDeleteMemory, setPendingDeleteMemory] = useState<MemoryItem | null>(null);

  useEffect(() => {
    setEditorOpen(false);
    setEditingId(null);
    setForm(DEFAULT_MEMORY_FORM);
    setExpandedIds({});
    setPendingDeleteMemory(null);
  }, [character.id]);

  const filteredMemories = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return memories.filter((m) => {
      if (filter === 'imprint' && m.imprint_level !== 'imprint') return false;
      if (filter === 'superseded' && m.status !== 'superseded') return false;
      if (
        filter !== 'all' &&
        filter !== 'imprint' &&
        filter !== 'superseded' &&
        m.tier !== filter
      ) {
        return false;
      }
      if (!q) return true;
      return (
        m.content.toLowerCase().includes(q) ||
        (m.evidence_excerpt ?? '').toLowerCase().includes(q) ||
        m.subject.toLowerCase().includes(q) ||
        m.topics.some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [memories, filter, searchText]);

  const openCreate = () => {
    setEditingId(null);
    setForm(DEFAULT_MEMORY_FORM);
    setEditorOpen(true);
  };

  const openEdit = (m: MemoryItem) => {
    setEditingId(m.id);
    setForm({
      tier: (['pinned', 'atom', 'episodic', 'self_experience', 'diary'].includes(m.tier)
        ? m.tier
        : 'atom') as MemoryTier,
      atom_type: ([
        'planned',
        'episodic',
        'preference',
        'relational',
        'factual',
        'unknown',
      ].includes(m.atom_type)
        ? m.atom_type
        : 'unknown') as MemoryAtomType,
      durability: (['ephemeral', 'short', 'normal', 'durable', 'pinned'].includes(m.durability)
        ? m.durability
        : 'normal') as MemoryDurability,
      imprint_level: (['normal', 'important', 'imprint'].includes(m.imprint_level)
        ? m.imprint_level
        : 'normal') as MemoryImprintLevel,
      diary_date: m.diary_date ?? '',
      event_time: normalizeEventTimeForInput(m.event_time),
      subject: m.subject,
      polarity: m.polarity === 'negate' ? 'negate' : 'affirm',
      content: m.content,
      evidence_excerpt: m.evidence_excerpt ?? '',
      topics_text: m.topics.join(', '),
      importance: m.importance,
      mention_policy: (['direct', 'soft_echo', 'tone_only', 'avoid_unless_asked'].includes(
        m.mention_policy,
      )
        ? m.mention_policy
        : 'direct') as MemoryMentionPolicy,
    });
    setEditorOpen(true);
  };

  const handleSave = async () => {
    if (!form.content.trim()) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '记忆内容不能为空' });
      return;
    }
    if (eventTimeInputRef.current?.validity.badInput) {
      pushToast({
        type: 'error',
        code: 'VALIDATION',
        message: INVALID_EVENT_TIME_ERROR,
      });
      eventTimeInputRef.current.focus();
      return;
    }
    const eventTimeCheck = validateEventTimeInput(form.event_time);
    if (!eventTimeCheck.ok) {
      pushToast({ type: 'error', code: 'VALIDATION', message: eventTimeCheck.error });
      eventTimeInputRef.current?.focus();
      return;
    }
    const importanceClamped = Math.max(0, Math.min(1, Number(form.importance) || 0.5));
    const payload: MemoryUpsertPayload = {
      character_id: character.id,
      tier: form.tier,
      atom_type: form.atom_type,
      durability: form.tier === 'pinned' || form.imprint_level === 'imprint' ? 'pinned' : form.durability,
      imprint_level: form.imprint_level,
      diary_date: form.tier === 'diary' && form.diary_date.trim() ? form.diary_date.trim() : null,
      event_time: eventTimeCheck.value,
      subject: form.subject.trim(),
      polarity: form.polarity,
      content: form.content,
      evidence_excerpt: form.evidence_excerpt.length > 0 ? form.evidence_excerpt : null,
      topics: parseListInput(form.topics_text),
      importance: importanceClamped,
      mention_policy: form.mention_policy,
    };

    setSaving(true);
    try {
      if (editingId !== null) {
        await api.updateMemory(editingId, payload);
        pushToast({ type: 'success', message: `已更新记忆 #${editingId}` });
      } else {
        await api.createMemory(payload);
        pushToast({ type: 'success', message: `已新增记忆至「${character.name}」独立库` });
      }
      setEditorOpen(false);
      setEditingId(null);
      setForm(DEFAULT_MEMORY_FORM);
      await onReload();
    } catch (err) {
      pushApiError(err, '保存记忆失败');
    } finally {
      setSaving(false);
    }
  };

  const handleTogglePin = async (m: MemoryItem) => {
    const nextPinned = m.tier !== 'pinned';
    setBusyId(m.id);
    try {
      await api.updateMemory(m.id, {
        character_id: character.id,
        tier: nextPinned ? 'pinned' : 'atom',
        durability: nextPinned ? 'pinned' : 'normal',
      });
      pushToast({
        type: 'success',
        message: nextPinned ? `已置顶记忆 #${m.id}` : `已取消置顶 #${m.id}`,
      });
      await onReload();
    } catch (err) {
      pushApiError(err, '切换置顶状态失败');
    } finally {
      setBusyId(null);
    }
  };

  const handleHardDelete = async (m: MemoryItem) => {
    setBusyId(m.id);
    try {
      await api.deleteMemory(m.id, character.id);
      if (editingId === m.id) {
        setEditorOpen(false);
        setEditingId(null);
      }
      pushToast({ type: 'success', message: `已彻底物理删除记忆 #${m.id}（含索引与图谱）` });
      await onReload();
    } catch (err) {
      pushApiError(err, '物理删除记忆失败');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section
      data-testid="memory-list-section"
      className="bg-white rounded-2xl border border-[#E8E0D5] p-4 sm:p-5 shadow-[0_2px_12px_rgba(44,37,32,0.03)] space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <Brain className="w-4 h-4 text-[#C86D4E] shrink-0" />
          <h2 className="text-[15px] font-semibold text-[#2C2520]">
            「{character.name}」长期记忆库
          </h2>
          <span className="text-[11px] px-2 py-0.5 rounded-full bg-[#F4EFE6] text-[#6E6259]">
            {filteredMemories.length} 条
          </span>
        </div>
        <button
          type="button"
          data-testid="memory-add-btn"
          onClick={openCreate}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B55E41] transition-colors cursor-pointer shrink-0"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>新增记忆</span>
        </button>
      </div>

      {/* Filter Pills + Local Search */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          {MEMORY_FILTERS.map((f) => {
            const active = filter === f.key;
            return (
              <button
                key={f.key}
                type="button"
                data-testid={`memory-filter-${f.key}`}
                onClick={() => onFilterChange(f.key)}
                className={`px-2.5 py-1 rounded-xl text-xs font-medium border transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#C86D4E] text-white border-[#C86D4E]'
                    : 'bg-[#FAF7F2] text-[#6E6259] border-[#E8E0D5] hover:bg-[#F3ECE2]'
                }`}
              >
                {f.label}
              </button>
            );
          })}
        </div>

        <div className="relative w-full sm:w-56 shrink-0">
          <Search className="w-3.5 h-3.5 text-[#9C8F84] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            placeholder="筛关键词 / 主题…"
            aria-label="筛选长期记忆关键词或主题"
            className={`w-full min-w-0 pl-8 pr-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] focus:bg-white ${INPUT_FOCUS_WARM}`}
          />
        </div>
      </div>

      {/* Create / Edit Memory Form */}
      {editorOpen && (
        <div className="rounded-xl border border-[#E6D6C7] bg-[#FAF7F2] p-3.5 sm:p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-[#2C2520]">
              {editingId !== null ? `编辑记忆 #${editingId}` : `手动写入「${character.name}」的长期记忆`}
            </span>
            <button
              type="button"
              onClick={() => setEditorOpen(false)}
              className="p-1 text-[#8C7F74] hover:text-[#2C2520] cursor-pointer"
              aria-label="关闭表单"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">层级（tier）</span>
              <select
                data-testid="memory-tier-select"
                value={form.tier}
                onChange={(e) => setForm((p) => ({ ...p, tier: e.target.value as MemoryTier }))}
                className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
              >
                <option value="pinned">置顶（pinned）</option>
                <option value="atom">原子事实（atom）</option>
                <option value="episodic">情景（episodic）</option>
                <option value="self_experience">自我小经历（self_experience）</option>
                <option value="diary">角色日记（diary）</option>
              </select>
            </label>

            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">刻骨分级（imprint）</span>
              <select
                data-testid="memory-imprint-select"
                value={form.imprint_level}
                onChange={(e) =>
                  setForm((p) => ({ ...p, imprint_level: e.target.value as MemoryImprintLevel }))
                }
                className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
              >
                <option value="normal">普通（normal）</option>
                <option value="important">重要（important）</option>
                <option value="imprint">刻骨原话（imprint）</option>
              </select>
            </label>

            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">表达分寸（mention_policy）</span>
              <select
                data-testid="memory-policy-select"
                value={form.mention_policy}
                onChange={(e) =>
                  setForm((p) => ({
                    ...p,
                    mention_policy: e.target.value as MemoryMentionPolicy,
                  }))
                }
                className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
              >
                <option value="direct">直接提及（direct）</option>
                <option value="soft_echo">轻声呼应（soft_echo）</option>
                <option value="tone_only">仅定基调（tone_only）</option>
                <option value="avoid_unless_asked">避谈除非主动问（avoid_unless_asked）</option>
              </select>
            </label>

            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">极性（polarity）</span>
              <select
                data-testid="memory-polarity-select"
                value={form.polarity}
                onChange={(e) =>
                  setForm((p) => ({ ...p, polarity: e.target.value as MemoryPolarity }))
                }
                className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
              >
                <option value="affirm">肯定（affirm）</option>
                <option value="negate">否定偏好（negate）</option>
              </select>
            </label>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">原子分类</span>
              <select
                data-testid="memory-atom-type-select"
                value={form.atom_type}
                onChange={(e) =>
                  setForm((p) => ({ ...p, atom_type: e.target.value as MemoryAtomType }))
                }
                className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
              >
                <option value="factual">事实（factual）</option>
                <option value="preference">偏好（preference）</option>
                <option value="relational">关系（relational）</option>
                <option value="episodic">事件（episodic）</option>
                <option value="planned">计划（planned）</option>
                <option value="unknown">其他（unknown）</option>
              </select>
            </label>

            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">持久度</span>
              <select
                data-testid="memory-durability-select"
                value={form.durability}
                onChange={(e) =>
                  setForm((p) => ({ ...p, durability: e.target.value as MemoryDurability }))
                }
                className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
              >
                <option value="normal">普通（normal）</option>
                <option value="durable">持久（durable）</option>
                <option value="pinned">永不归档（pinned）</option>
                <option value="short">短期（short）</option>
                <option value="ephemeral">瞬时（ephemeral）</option>
              </select>
            </label>

            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">重要度（0.0–1.0）</span>
              <input
                type="number"
                step={0.05}
                min={0}
                max={1}
                data-testid="memory-importance-input"
                value={form.importance}
                onChange={(e) =>
                  setForm((p) => ({ ...p, importance: Number(e.target.value) }))
                }
                className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
              />
            </label>

            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">
                {form.tier === 'diary' ? '日记日期（YYYY-MM-DD）' : '主体（subject）'}
              </span>
              {form.tier === 'diary' ? (
                <input
                  type="text"
                  data-testid="memory-diary-date-input"
                  value={form.diary_date}
                  onChange={(e) => setForm((p) => ({ ...p, diary_date: e.target.value }))}
                  placeholder="2026-12-01"
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                />
              ) : (
                <input
                  type="text"
                  data-testid="memory-subject-input"
                  value={form.subject}
                  onChange={(e) => setForm((p) => ({ ...p, subject: e.target.value }))}
                  placeholder="例如：user / 共同约定"
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                />
              )}
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-[11px] font-medium text-[#6E6259]">记忆正文</span>
            <textarea
              rows={3}
              data-testid="memory-content-input"
              value={form.content}
              onChange={(e) => setForm((p) => ({ ...p, content: e.target.value }))}
              placeholder="以角色第一人称写下这条记忆…"
              className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs leading-relaxed ${INPUT_FOCUS_WARM}`}
            />
          </label>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">
                刻骨原话摘录（evidence_excerpt，可选）
              </span>
              <input
                type="text"
                data-testid="memory-excerpt-input"
                value={form.evidence_excerpt}
                onChange={(e) => setForm((p) => ({ ...p, evidence_excerpt: e.target.value }))}
                placeholder="保留打动人心的原始对话句子…"
                className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs ${INPUT_FOCUS_WARM}`}
              />
            </label>

            <label className="block space-y-1 min-w-0">
              <span className="text-[11px] font-medium text-[#6E6259]">主题标签（逗号分隔）</span>
              <input
                type="text"
                data-testid="memory-topics-input"
                value={form.topics_text}
                onChange={(e) => setForm((p) => ({ ...p, topics_text: e.target.value }))}
                placeholder="例如：饮食偏好, 天台约定"
                className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs ${INPUT_FOCUS_WARM}`}
              />
            </label>

            <div className="space-y-1 min-w-0">
              <label
                htmlFor={eventTimeInputId}
                className="block text-[11px] font-medium text-[#6E6259]"
              >
                日期标签（可选，用于标注发生或约定日期）
              </label>
              <div className="flex items-center gap-1.5 min-w-0">
                <input
                  ref={eventTimeInputRef}
                  id={eventTimeInputId}
                  type="date"
                  data-testid="memory-event-time-input"
                  value={form.event_time}
                  onChange={(e) => setForm((p) => ({ ...p, event_time: e.target.value }))}
                  className={`flex-1 min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] font-mono ${INPUT_FOCUS_WARM}`}
                />
                {form.event_time && (
                  <button
                    type="button"
                    data-testid="memory-event-time-clear-btn"
                    onClick={() => {
                      setForm((p) => ({ ...p, event_time: '' }));
                      if (eventTimeInputRef.current) {
                        eventTimeInputRef.current.value = '';
                        eventTimeInputRef.current.focus();
                      }
                    }}
                    aria-label="清空日期标签"
                    title="清空日期标签"
                    className={`shrink-0 px-2.5 py-2 rounded-xl border border-[#E8E0D5] bg-white text-xs text-[#6E6259] hover:bg-[#F5EFE6] hover:text-[#2C2520] transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    清空
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center justify-end gap-2 pt-1">
            <button
              type="button"
              data-testid="memory-cancel-btn"
              onClick={() => setEditorOpen(false)}
              className="px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-white text-xs text-[#6E6259] hover:bg-[#F5EFE6] cursor-pointer"
            >
              取消
            </button>
            <button
              type="button"
              data-testid="memory-save-btn"
              disabled={saving}
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B55E41] disabled:opacity-60 cursor-pointer"
            >
              {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
              <span>保存记忆</span>
            </button>
          </div>
        </div>
      )}

      {/* Memory Cards List */}
      {loading ? (
        <div className="flex items-center justify-center py-8 text-xs text-[#8C7F74] gap-2">
          <Loader2 className="w-4 h-4 animate-spin text-[#C86D4E]" />
          <span>正在加载「{character.name}」的长期记忆…</span>
        </div>
      ) : filteredMemories.length === 0 ? (
        <div className="rounded-xl border border-dashed border-[#E8E0D5] bg-[#FAF7F2]/70 py-8 px-4 text-center text-xs text-[#8C7F74]">
          当前筛选条件下暂无记忆条目。
        </div>
      ) : (
        <div className="space-y-2.5">
          {filteredMemories.map((m) => {
            const tm = TIER_LABELS[m.tier] ?? {
              label: m.tier,
              cls: 'bg-[#F4EFE6] text-[#6E6259] border-[#E8E0D5]',
            };
            const mp = MENTION_POLICY_LABELS[m.mention_policy];
            const isExpanded = Boolean(expandedIds[m.id]);
            const isBusy = busyId === m.id;
            const isPinned = m.tier === 'pinned';
            const isSuperseded = m.status === 'superseded';
            const dateBadge = resolveMemoryDateBadge(m);

            return (
              <article
                key={m.id}
                data-testid={`memory-item-${m.id}`}
                className={`tide-cv-item rounded-xl border p-3.5 transition-colors ${
                  isSuperseded
                    ? 'bg-[#F7F4EF] border-[#E6DFD5] opacity-80'
                    : m.imprint_level === 'imprint'
                      ? 'bg-[#FFFBF7] border-[#EBCBB8]'
                      : 'bg-[#FFFDFA] border-[#E8E0D5]'
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    <span className="font-mono text-[11px] font-semibold text-[#8C7F74]">#{m.id}</span>
                    <span className={`text-[10px] px-1.5 py-0.5 rounded-md border ${tm.cls}`}>
                      {tm.label}
                    </span>
                    {m.imprint_level === 'imprint' && (
                      <span className="inline-flex items-center gap-0.5 text-[10px] px-1.5 py-0.5 rounded-md bg-[#FCEEE8] text-[#B35B3D] border border-[#F3D5C8] font-medium">
                        <Sparkles className="w-2.5 h-2.5" />
                        刻骨原话
                      </span>
                    )}
                    {m.polarity === 'negate' && (
                      <span className="text-[10px] px-1.5 py-0.5 rounded-md bg-[#FDF0EF] text-[#9E2F2A] border border-[#F3C4C1]">
                        否定偏好
                      </span>
                    )}
                    {mp && (
                      <span className={`text-[10px] px-1.5 py-0.5 rounded-md ${mp.cls}`}>
                        {mp.label}
                      </span>
                    )}
                    {isSuperseded && (
                      <span className="text-[10px] px-1.5 py-0.5 rounded-md bg-[#EAE4DC] text-[#6E6259] font-mono">
                        已替代{m.superseded_by ? ` → #${m.superseded_by}` : ''}
                      </span>
                    )}
                    {dateBadge && (
                      <span
                        data-testid={`memory-date-badge-${m.id}`}
                        title={dateBadge.title}
                        className={
                          dateBadge.kind === 'diary'
                            ? 'text-[10px] px-1.5 py-0.5 rounded-md bg-[#FDF4E2] text-[#9A6520] font-mono'
                            : 'text-[10px] px-1.5 py-0.5 rounded-md bg-[#F4EFE6] text-[#6E6259] border border-[#E8E0D5] font-mono'
                        }
                      >
                        {dateBadge.text}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      data-testid={`memory-pin-${m.id}`}
                      disabled={isBusy}
                      onClick={() => void handleTogglePin(m)}
                      aria-label={isPinned ? `取消置顶记忆 #${m.id}` : `置顶记忆 #${m.id}`}
                      title={isPinned ? '取消置顶' : '置顶'}
                      className={`p-1.5 rounded-lg cursor-pointer transition-colors ${FOCUS_RING_CLS} ${
                        isPinned
                          ? 'text-[#C86D4E] bg-[#FCEEE8]'
                          : 'text-[#8C7F74] hover:bg-[#F4EFE6] hover:text-[#2C2520]'
                      }`}
                    >
                      {isPinned ? (
                        <PinOff className="w-3.5 h-3.5" aria-hidden="true" />
                      ) : (
                        <Pin className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                    </button>
                    <button
                      type="button"
                      data-testid={`memory-edit-${m.id}`}
                      disabled={isBusy}
                      onClick={() => openEdit(m)}
                      aria-label={`编辑记忆 #${m.id}`}
                      title="编辑记忆"
                      className={`p-1.5 rounded-lg text-[#6E6259] hover:bg-[#F4EFE6] hover:text-[#2C2520] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      <Edit3 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      data-testid={`memory-delete-${m.id}`}
                      disabled={isBusy}
                      onClick={() => setPendingDeleteMemory(m)}
                      aria-label={`彻底物理删除记忆 #${m.id}`}
                      title="彻底物理删除"
                      className={`p-1.5 rounded-lg text-[#9E2F2A] hover:bg-[#FDF0EF] cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      {isBusy ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                      ) : (
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>

                <p className="mt-2 text-xs text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">
                  {m.content}
                </p>

                <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#8C7F74]">
                  <div className="flex flex-wrap items-center gap-2">
                    <span>重要度 {m.importance.toFixed(2)}</span>
                    <span>强化 ×{m.reinforcement_count}</span>
                    {m.topics.length > 0 && (
                      <span className="flex flex-wrap gap-1">
                        {m.topics.map((t) => (
                          <span
                            key={t}
                            className="px-1.5 py-0.5 rounded bg-[#F4EFE6] text-[#6E6259] text-[10px]"
                          >
                            #{t}
                          </span>
                        ))}
                      </span>
                    )}
                  </div>

                  <button
                    type="button"
                    data-testid={`memory-expand-${m.id}`}
                    onClick={() =>
                      setExpandedIds((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                    }
                    className="inline-flex items-center gap-1 text-[11px] text-[#C86D4E] hover:underline cursor-pointer"
                  >
                    <span>{isExpanded ? '收起原话与溯源' : '展开原话与溯源'}</span>
                    {isExpanded ? (
                      <ChevronUp className="w-3.5 h-3.5" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5" />
                    )}
                  </button>
                </div>

                {isExpanded && (
                  <div className="mt-3 pt-3 border-t border-[#EFE8DE] space-y-2 text-xs">
                    {m.evidence_excerpt ? (
                      <div className="rounded-xl bg-[#FAF3EB] border-l-[3px] border-[#C86D4E] px-3 py-2 text-[#5D3F2E] break-words">
                        <div className="text-[10px] font-semibold text-[#B35B3D] mb-0.5">
                          刻骨原话摘录（evidence_excerpt）
                        </div>
                        <p className="whitespace-pre-wrap leading-relaxed">{m.evidence_excerpt}</p>
                      </div>
                    ) : (
                      <div className="text-[11px] text-[#9C8F84]">无原话摘录（evidence_excerpt）</div>
                    )}

                    <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-[#6E6259] font-mono">
                      <span>
                        source_msg_ids:{' '}
                        {m.source_msg_ids.length > 0 ? `[${m.source_msg_ids.join(', ')}]` : '[]'}
                      </span>
                      <span>durability: {m.durability}</span>
                      <span>atom_type: {m.atom_type}</span>
                      <span>status: {m.status}</span>
                      {m.subject && <span>subject: {m.subject}</span>}
                      {m.event_time && <span>event_time: {m.event_time}</span>}
                      <span>created: {formatDateTime(m.created_at)}</span>
                    </div>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}

      <ConfirmDialog
        open={Boolean(pendingDeleteMemory)}
        title={pendingDeleteMemory ? `彻底物理删除记忆 #${pendingDeleteMemory.id}？` : '彻底物理删除记忆'}
        description={
          pendingDeleteMemory
            ? `确定彻底物理删除「${character.name}」的长期记忆 #${pendingDeleteMemory.id} 吗？该操作将同步清除全文索引、向量与知识图谱关联且无法恢复。内容摘要：${truncateExcerpt(pendingDeleteMemory.content)}`
            : ''
        }
        confirmLabel="彻底删除"
        cancelLabel="取消"
        danger
        testId="memory-delete-dialog"
        cancelTestId="memory-delete-cancel-btn"
        confirmTestId="memory-delete-confirm-btn"
        onConfirm={() => {
          const target = pendingDeleteMemory;
          setPendingDeleteMemory(null);
          if (target) void handleHardDelete(target);
        }}
        onCancel={() => setPendingDeleteMemory(null)}
      />
    </section>
  );
}

// ============================================================================
// Subcomponent 4: Worldbook (Lorebook) Management, Import/Export & Hit Tester
// ============================================================================

interface WorldbookFormState {
  name: string;
  content: string;
  enabled: boolean;
  trigger_mode: WorldbookTriggerMode;
  keywords_text: string;
  secondary_keys_text: string;
  secondary_logic: WorldbookSecondaryLogic;
  scan_depth: number;
  insertion_slot: WorldbookInsertionSlot;
  priority: number;
  scope_character_id: string;
  scope_place_id: string;
  scope_room_id: string;
}

const DEFAULT_WB_FORM: WorldbookFormState = {
  name: '',
  content: '',
  enabled: true,
  trigger_mode: 'keyword',
  keywords_text: '',
  secondary_keys_text: '',
  secondary_logic: 'and_any',
  scan_depth: 6,
  insertion_slot: 'dynamic_tail',
  priority: 100,
  scope_character_id: '',
  scope_place_id: '',
  scope_room_id: '',
};

function WorldbookPanel({
  characters,
  places,
}: {
  characters: Character[];
  places: TownPlace[];
}) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const [entries, setEntries] = useState<WorldbookEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchText, setSearchText] = useState('');
  const [scopeFilter, setScopeFilter] = useState<'all' | 'global' | 'scoped'>('all');

  // Entry editor state
  const [editorOpen, setEditorOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [form, setForm] = useState<WorldbookFormState>(DEFAULT_WB_FORM);
  const [saving, setSaving] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [pendingDeleteEntry, setPendingDeleteEntry] = useState<WorldbookEntry | null>(null);

  // Import / Export state
  const [exporting, setExporting] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const [importText, setImportText] = useState('');
  const [importReplace, setImportReplace] = useState(false);
  const [importing, setImporting] = useState(false);
  const [lastImportResult, setLastImportResult] = useState<WorldbookImportResult | null>(null);

  // Hit Tester state
  const [testMessages, setTestMessages] = useState('');
  const [testCharId, setTestCharId] = useState('');
  const [testPlaceId, setTestPlaceId] = useState('');
  const [testRoomId, setTestRoomId] = useState('');
  const [testMaxChars, setTestMaxChars] = useState('2500');
  const [testRecursionEnabled, setTestRecursionEnabled] = useState(true);
  const [testRecursionDepth, setTestRecursionDepth] = useState(2);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<WorldbookTestResult | null>(null);

  const allRooms = useMemo(
    () =>
      places.flatMap((p) =>
        p.rooms.map((r) => ({
          id: r.id,
          name: r.name,
          placeId: p.id,
          placeName: p.name,
        })),
      ),
    [places],
  );

  const charNameMap = useMemo(
    () => new Map(characters.map((c) => [c.id, c.name])),
    [characters],
  );
  const placeNameMap = useMemo(
    () => new Map(places.map((p) => [p.id, p.name])),
    [places],
  );
  const roomNameMap = useMemo(
    () => new Map(allRooms.map((r) => [r.id, `${r.placeName} · ${r.name}`])),
    [allRooms],
  );

  const loadEntries = useCallback(async () => {
    setLoading(true);
    try {
      const list = await api.getWorldbookEntries();
      setEntries(list);
    } catch (err) {
      pushApiError(err, '加载世界书词条失败');
    } finally {
      setLoading(false);
    }
  }, [pushApiError]);

  useEffect(() => {
    void loadEntries();
  }, [loadEntries]);

  const filteredEntries = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return entries.filter((e) => {
      const isScoped = Boolean(e.scope_character_id || e.scope_place_id || e.scope_room_id);
      if (scopeFilter === 'global' && isScoped) return false;
      if (scopeFilter === 'scoped' && !isScoped) return false;
      if (!q) return true;
      return (
        e.name.toLowerCase().includes(q) ||
        e.content.toLowerCase().includes(q) ||
        e.keywords.some((k) => k.toLowerCase().includes(q)) ||
        e.secondary_keys.some((k) => k.toLowerCase().includes(q))
      );
    });
  }, [entries, scopeFilter, searchText]);

  const editorRoomOptions = useMemo(() => {
    if (!form.scope_place_id) return allRooms;
    return allRooms.filter((r) => r.placeId === form.scope_place_id);
  }, [allRooms, form.scope_place_id]);

  const testRoomOptions = useMemo(() => {
    if (!testPlaceId) return allRooms;
    return allRooms.filter((r) => r.placeId === testPlaceId);
  }, [allRooms, testPlaceId]);

  const openCreate = () => {
    setEditingId(null);
    setForm(DEFAULT_WB_FORM);
    setEditorOpen(true);
  };

  const openEdit = (entry: WorldbookEntry) => {
    setEditingId(entry.id);
    setForm({
      name: entry.name,
      // NEVER .trim() worldbook content! Preserve exact whitespace/newlines.
      content: entry.content,
      enabled: entry.enabled,
      trigger_mode: entry.trigger_mode,
      keywords_text: entry.keywords.join(', '),
      secondary_keys_text: entry.secondary_keys.join(', '),
      secondary_logic: entry.secondary_logic,
      scan_depth: entry.scan_depth,
      insertion_slot: entry.insertion_slot,
      priority: entry.priority,
      scope_character_id: entry.scope_character_id ?? '',
      scope_place_id: entry.scope_place_id ?? '',
      scope_room_id: entry.scope_room_id ?? '',
    });
    setEditorOpen(true);
  };

  const handleSaveEntry = async () => {
    const trimmedName = form.name.trim();
    if (!trimmedName) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '请填写词条名称' });
      return;
    }
    if (form.content.length === 0) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '词条内容不能为空' });
      return;
    }

    const keywords = parseListInput(form.keywords_text);
    const secondaryKeys = parseListInput(form.secondary_keys_text);
    if (form.trigger_mode !== 'constant' && keywords.length === 0) {
      pushToast({
        type: 'error',
        code: 'VALIDATION',
        message: '关键词或正则模式下请至少填写 1 个主关键词 / 表达式',
      });
      return;
    }

    const payload: WorldbookEntryUpsertPayload = {
      name: trimmedName,
      // NEVER .trim() content! Preserve every character verbatim.
      content: form.content,
      enabled: form.enabled,
      trigger_mode: form.trigger_mode,
      keywords,
      secondary_keys: secondaryKeys,
      secondary_logic: form.secondary_logic,
      scan_depth: Math.max(1, Math.round(Number(form.scan_depth) || 6)),
      insertion_slot: form.insertion_slot,
      priority: Math.round(Number(form.priority) || 0),
      scope_character_id: form.scope_character_id || null,
      scope_place_id: form.scope_place_id || null,
      scope_room_id: form.scope_room_id || null,
    };

    setSaving(true);
    try {
      if (editingId) {
        await api.updateWorldbookEntry(editingId, payload);
        pushToast({ type: 'success', message: `已更新世界书词条「${trimmedName}」` });
      } else {
        await api.createWorldbookEntry(payload);
        pushToast({ type: 'success', message: `已创建世界书词条「${trimmedName}」` });
      }
      setEditorOpen(false);
      setEditingId(null);
      setForm(DEFAULT_WB_FORM);
      await loadEntries();
    } catch (err) {
      pushApiError(err, '保存世界书词条失败');
    } finally {
      setSaving(false);
    }
  };

  const handleToggleEntry = async (entry: WorldbookEntry) => {
    setBusyId(entry.id);
    try {
      await api.updateWorldbookEntry(entry.id, { enabled: !entry.enabled });
      pushToast({
        type: 'success',
        message: !entry.enabled ? `已启用词条「${entry.name}」` : `已停用词条「${entry.name}」`,
      });
      await loadEntries();
    } catch (err) {
      pushApiError(err, '切换词条状态失败');
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteEntry = async (entry: WorldbookEntry) => {
    setBusyId(entry.id);
    try {
      await api.deleteWorldbookEntry(entry.id);
      if (editingId === entry.id) {
        setEditorOpen(false);
        setEditingId(null);
      }
      pushToast({ type: 'success', message: `已删除词条「${entry.name}」` });
      await loadEntries();
    } catch (err) {
      pushApiError(err, '删除词条失败');
    } finally {
      setBusyId(null);
    }
  };

  const handleExport = async () => {
    setExporting(true);
    try {
      const exported = await api.exportWorldbook();
      const jsonStr = JSON.stringify(exported, null, 2);
      const blob = new Blob([jsonStr], { type: 'application/json;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `worldbook-export-${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      pushToast({
        type: 'success',
        message: `已导出 ${exported.entries.length} 条世界书词条（JSON）`,
      });
    } catch (err) {
      pushApiError(err, '导出世界书失败');
    } finally {
      setExporting(false);
    }
  };

  const handleImportFileChange = (file: File | null) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setImportText(reader.result);
      }
    };
    reader.onerror = () => {
      pushToast({ type: 'error', code: 'FILE_READ_ERROR', message: '读取 JSON 文件失败' });
    };
    reader.readAsText(file, 'utf-8');
  };

  const handleImportSubmit = async () => {
    const rawText = importText.trim();
    if (!rawText) {
      pushToast({ type: 'error', code: 'VALIDATION', message: '请先选择 JSON 文件或粘贴 JSON 内容' });
      return;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawText);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'JSON 语法无效';
      pushToast({ type: 'error', code: 'INVALID_JSON', message: `JSON 解析失败：${msg}` });
      return;
    }

    setImporting(true);
    try {
      const res = await api.importWorldbook(parsed, importReplace);
      setLastImportResult(res);
      await loadEntries();
      pushToast({
        type: 'success',
        message: `导入成功：共 ${res.imported} 条（新增 ${res.created} / 更新 ${res.updated}${res.replaced ? ' · 已清空覆盖' : ''}）`,
      });
      setImportOpen(false);
      setImportText('');
      setImportReplace(false);
    } catch (err) {
      pushApiError(err, '导入世界书失败');
    } finally {
      setImporting(false);
    }
  };

  const handleRunTest = async () => {
    const lines = testMessages
      .split(/\r?\n/)
      .filter((line) => line.trim().length > 0);
    const parsedBudget = testMaxChars.trim() ? Number.parseInt(testMaxChars.trim(), 10) : undefined;

    setTesting(true);
    try {
      const res = await api.testWorldbook({
        messages: lines,
        character_id: testCharId || null,
        place_id: testPlaceId || null,
        room_id: testRoomId || null,
        max_chars: parsedBudget && Number.isFinite(parsedBudget) && parsedBudget > 0 ? parsedBudget : undefined,
        recursion_enabled: testRecursionEnabled,
        recursion_depth: Math.max(0, Math.min(2, Math.round(testRecursionDepth))),
      });
      setTestResult(res);
    } catch (err) {
      pushApiError(err, '世界书命中测试失败');
    } finally {
      setTesting(false);
    }
  };

  return (
    <div data-testid="wb-section" className="space-y-5">
      {/* Worldbook Toolbar + Entries Card */}
      <section className="bg-white rounded-2xl border border-[#E8E0D5] p-4 sm:p-5 shadow-[0_2px_12px_rgba(44,37,32,0.03)] space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <BookOpen className="w-4 h-4 text-[#C86D4E] shrink-0" />
              <h2 className="text-[15px] font-semibold text-[#2C2520]">世界书词条管理（Lorebook）</h2>
              <span className="text-[11px] px-2 py-0.5 rounded-full bg-[#F4EFE6] text-[#6E6259]">
                {entries.length} 条
              </span>
            </div>
            <p className="text-xs text-[#8C7F74] mt-1 leading-relaxed">
              支持常驻 / 关键词 / 正则触发、次级逻辑（含 <code className="font-mono">not_any</code> 排除）、角色 / 地点 / 房间三级作用域与受控防环递归；正文原文完整保留不做 trim。
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              data-testid="wb-export-btn"
              disabled={exporting}
              onClick={() => void handleExport()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] text-xs font-medium text-[#2C2520] hover:bg-[#F3ECE2] disabled:opacity-60 cursor-pointer"
            >
              {exporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              <span>导出 JSON</span>
            </button>
            <button
              type="button"
              data-testid="wb-import-btn"
              onClick={() => setImportOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] text-xs font-medium text-[#2C2520] hover:bg-[#F3ECE2] cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>导入 JSON</span>
            </button>
            <button
              type="button"
              data-testid="wb-add-btn"
              onClick={openCreate}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B55E41] transition-colors cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>新建词条</span>
            </button>
          </div>
        </div>

        {/* Import Panel */}
        {importOpen && (
          <div
            data-testid="wb-import-panel"
            className="rounded-xl border border-[#E6D6C7] bg-[#FAF7F2] p-3.5 sm:p-4 space-y-3"
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[#2C2520]">
                导入世界书 JSON（兼容标准导出格式与精简酒馆 Lorebook 格式）
              </span>
              <button
                type="button"
                onClick={() => setImportOpen(false)}
                className="p-1 text-[#8C7F74] hover:text-[#2C2520] cursor-pointer"
                aria-label="关闭导入面板"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <input
                type="file"
                accept=".json,application/json"
                data-testid="wb-import-file-input"
                onChange={(e) => handleImportFileChange(e.target.files?.[0] ?? null)}
                className="text-xs text-[#6E6259] file:mr-2.5 file:py-1.5 file:px-3 file:rounded-xl file:border file:border-[#E8E0D5] file:bg-white file:text-xs file:text-[#2C2520] hover:file:bg-[#F4EFE6] file:cursor-pointer max-w-full"
              />
            </div>

            <textarea
              rows={5}
              data-testid="wb-import-textarea"
              value={importText}
              onChange={(e) => setImportText(e.target.value)}
              placeholder='粘贴导出的 JSON（如 {"format":"private_rp_town_worldbook","entries":[...]} 或酒馆 {"entries":{...}}）'
              aria-label="世界书导入 JSON 内容"
              className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] ${INPUT_FOCUS_WARM}`}
            />

            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="inline-flex items-center gap-2 text-xs text-[#7D5842] cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="wb-import-replace-checkbox"
                  checked={importReplace}
                  onChange={(e) => setImportReplace(e.target.checked)}
                  className="accent-[#C86D4E] rounded"
                />
                <span>清空现有全部词条后覆盖导入（replace 模式）</span>
              </label>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  data-testid="wb-import-cancel-btn"
                  onClick={() => setImportOpen(false)}
                  className="px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-white text-xs text-[#6E6259] hover:bg-[#F5EFE6] cursor-pointer"
                >
                  取消
                </button>
                <button
                  type="button"
                  data-testid="wb-import-submit-btn"
                  disabled={importing}
                  onClick={() => void handleImportSubmit()}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B55E41] disabled:opacity-60 cursor-pointer"
                >
                  {importing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5" />}
                  <span>确认导入</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {lastImportResult && lastImportResult.warnings.length > 0 && (
          <div className="rounded-xl border border-[#ECD39E] bg-[#FDF4E2] px-3.5 py-2.5 text-xs text-[#8A5A19] space-y-1">
            <div className="font-semibold">最近一次导入提示（{lastImportResult.warnings.length}）：</div>
            <ul className="list-disc pl-4 space-y-0.5 text-[11px]">
              {lastImportResult.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Entry Create / Edit Form */}
        {editorOpen && (
          <div className="rounded-xl border border-[#E6D6C7] bg-[#FAF7F2] p-3.5 sm:p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[#2C2520]">
                {editingId ? `编辑世界书词条（${editingId}）` : '新建世界书词条'}
              </span>
              <button
                type="button"
                onClick={() => setEditorOpen(false)}
                className="p-1 text-[#8C7F74] hover:text-[#2C2520] cursor-pointer"
                aria-label="关闭表单"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <label className="block space-y-1 sm:col-span-2 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">词条名称</span>
                <input
                  type="text"
                  data-testid="wb-name-input"
                  value={form.name}
                  onChange={(e) => setForm((p) => ({ ...p, name: e.target.value }))}
                  placeholder="例如：海边咖啡馆传说 / 角色口癖补充"
                  className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs ${INPUT_FOCUS_WARM}`}
                />
              </label>

              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">触发模式（trigger_mode）</span>
                <select
                  data-testid="wb-trigger-mode-select"
                  value={form.trigger_mode}
                  onChange={(e) => {
                    const nextMode = e.target.value as WorldbookTriggerMode;
                    setForm((p) => ({
                      ...p,
                      trigger_mode: nextMode,
                      insertion_slot:
                        !editingId
                          ? nextMode === 'constant'
                            ? 'static_prefix'
                            : 'dynamic_tail'
                          : p.insertion_slot,
                    }));
                  }}
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                >
                  <option value="constant">常驻（constant）</option>
                  <option value="keyword">关键词（keyword）</option>
                  <option value="regex">正则（regex）</option>
                </select>
              </label>

              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">插入槽位（insertion_slot）</span>
                <select
                  data-testid="wb-insertion-slot-select"
                  value={form.insertion_slot}
                  onChange={(e) =>
                    setForm((p) => ({ ...p, insertion_slot: e.target.value as WorldbookInsertionSlot }))
                  }
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                >
                  <option value="static_prefix">静态前缀（static_prefix）</option>
                  <option value="dynamic_tail">尾部动态块（dynamic_tail）</option>
                </select>
              </label>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <label className="block space-y-1 sm:col-span-2 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">
                  主关键词 / 正则表达式（逗号或换行分隔）
                </span>
                <input
                  type="text"
                  data-testid="wb-keywords-input"
                  value={form.keywords_text}
                  onChange={(e) => setForm((p) => ({ ...p, keywords_text: e.target.value }))}
                  placeholder={
                    form.trigger_mode === 'constant'
                      ? '常驻模式无需关键词'
                      : form.trigger_mode === 'regex'
                        ? '例如：/星海|灯塔/i'
                        : '例如：咖啡馆, 拿铁, 手冲'
                  }
                  className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs ${INPUT_FOCUS_WARM}`}
                />
              </label>

              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">次级关键词（逗号分隔）</span>
                <input
                  type="text"
                  data-testid="wb-secondary-keys-input"
                  value={form.secondary_keys_text}
                  onChange={(e) => setForm((p) => ({ ...p, secondary_keys_text: e.target.value }))}
                  placeholder="可选过滤/排除词"
                  className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs ${INPUT_FOCUS_WARM}`}
                />
              </label>

              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">次级逻辑</span>
                <select
                  data-testid="wb-secondary-logic-select"
                  value={form.secondary_logic}
                  onChange={(e) =>
                    setForm((p) => ({
                      ...p,
                      secondary_logic: e.target.value as WorldbookSecondaryLogic,
                    }))
                  }
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                >
                  {(Object.keys(SECONDARY_LOGIC_LABELS) as WorldbookSecondaryLogic[]).map((key) => (
                    <option key={key} value={key}>
                      {SECONDARY_LOGIC_LABELS[key]}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">优先级（越小越优先）</span>
                <input
                  type="number"
                  data-testid="wb-priority-input"
                  value={form.priority}
                  onChange={(e) => setForm((p) => ({ ...p, priority: Number(e.target.value) }))}
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                />
              </label>

              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">扫描深度（条）</span>
                <input
                  type="number"
                  min={1}
                  max={50}
                  data-testid="wb-scan-depth-input"
                  value={form.scan_depth}
                  onChange={(e) => setForm((p) => ({ ...p, scan_depth: Number(e.target.value) }))}
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                />
              </label>

              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">作用域 · 角色</span>
                <select
                  data-testid="wb-scope-character-select"
                  value={form.scope_character_id}
                  onChange={(e) =>
                    setForm((p) => ({ ...p, scope_character_id: e.target.value }))
                  }
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                >
                  <option value="">全部角色</option>
                  {characters.map((ch) => (
                    <option key={ch.id} value={ch.id}>
                      {ch.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">作用域 · 小镇地点</span>
                <select
                  data-testid="wb-scope-place-select"
                  value={form.scope_place_id}
                  onChange={(e) => {
                    const nextPlace = e.target.value;
                    setForm((p) => {
                      const roomStillValid =
                        !nextPlace ||
                        !p.scope_room_id ||
                        allRooms.some((r) => r.id === p.scope_room_id && r.placeId === nextPlace);
                      return {
                        ...p,
                        scope_place_id: nextPlace,
                        scope_room_id: roomStillValid ? p.scope_room_id : '',
                      };
                    });
                  }}
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                >
                  <option value="">全部地点</option>
                  {places.map((pl) => (
                    <option key={pl.id} value={pl.id}>
                      {pl.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1 min-w-0">
                <span className="text-[11px] font-medium text-[#6E6259]">作用域 · 具体房间</span>
                <select
                  data-testid="wb-scope-room-select"
                  value={form.scope_room_id}
                  onChange={(e) => setForm((p) => ({ ...p, scope_room_id: e.target.value }))}
                  className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs"
                >
                  <option value="">全部房间</option>
                  {editorRoomOptions.map((rm) => (
                    <option key={rm.id} value={rm.id}>
                      {form.scope_place_id ? rm.name : `${rm.placeName} · ${rm.name}`}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label className="block space-y-1">
              <span className="text-[11px] font-medium text-[#6E6259]">
                词条正文（逐字节原样保存，绝不自动 trim）
              </span>
              <textarea
                rows={4}
                data-testid="wb-content-input"
                value={form.content}
                onChange={(e) => setForm((p) => ({ ...p, content: e.target.value }))}
                placeholder="输入要注入到提示词中的世界观设定、地点氛围或人物背景…"
                className={`w-full min-w-0 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono leading-relaxed ${INPUT_FOCUS_WARM}`}
              />
            </label>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <label className="inline-flex items-center gap-2 text-xs text-[#6E6259] cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="wb-enabled-checkbox"
                  checked={form.enabled}
                  onChange={(e) => setForm((p) => ({ ...p, enabled: e.target.checked }))}
                  className="accent-[#C86D4E] rounded"
                />
                <span>启用此词条</span>
              </label>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  data-testid="wb-cancel-btn"
                  onClick={() => setEditorOpen(false)}
                  className="px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-white text-xs text-[#6E6259] hover:bg-[#F5EFE6] cursor-pointer"
                >
                  取消
                </button>
                <button
                  type="button"
                  data-testid="wb-save-btn"
                  disabled={saving}
                  onClick={() => void handleSaveEntry()}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] text-white text-xs font-medium hover:bg-[#B55E41] disabled:opacity-60 cursor-pointer"
                >
                  {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
                  <span>保存词条</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Filter Bar */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ['all', '全部词条'],
                ['global', '仅全局'],
                ['scoped', '限定作用域'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setScopeFilter(key)}
                className={`px-2.5 py-1 rounded-xl text-xs font-medium border transition-colors cursor-pointer ${
                  scopeFilter === key
                    ? 'bg-[#C86D4E] text-white border-[#C86D4E]'
                    : 'bg-[#FAF7F2] text-[#6E6259] border-[#E8E0D5] hover:bg-[#F3ECE2]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="relative w-full sm:w-60 shrink-0">
            <Search className="w-3.5 h-3.5 text-[#9C8F84] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              placeholder="搜词条名 / 关键词 / 正文…"
              aria-label="搜索世界书词条"
              className={`w-full min-w-0 pl-8 pr-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] focus:bg-white ${INPUT_FOCUS_WARM}`}
            />
          </div>
        </div>

        {/* Entries List */}
        {loading ? (
          <div className="flex items-center justify-center py-8 text-xs text-[#8C7F74] gap-2">
            <Loader2 className="w-4 h-4 animate-spin text-[#C86D4E]" />
            <span>正在加载世界书词条…</span>
          </div>
        ) : filteredEntries.length === 0 ? (
          <div
            data-testid="wb-entry-list"
            className="rounded-xl border border-dashed border-[#E8E0D5] bg-[#FAF7F2]/70 py-8 px-4 text-center text-xs text-[#8C7F74]"
          >
            暂无匹配的世界书词条，点击右上角「新建词条」或「导入 JSON」开始配置。
          </div>
        ) : (
          <div data-testid="wb-entry-list" className="space-y-2.5">
            {filteredEntries.map((entry) => {
              const busy = busyId === entry.id;
              const isGlobal =
                !entry.scope_character_id && !entry.scope_place_id && !entry.scope_room_id;

              return (
                <article
                  key={entry.id}
                  data-testid={`wb-entry-${entry.id}`}
                  className={`tide-cv-item rounded-xl border p-3.5 transition-colors ${
                    entry.enabled
                      ? 'bg-[#FFFDFA] border-[#E8E0D5]'
                      : 'bg-[#F7F4EF] border-[#EAE3D8] opacity-70'
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                      <span className="text-xs font-semibold text-[#2C2520] break-words">
                        {entry.name}
                      </span>
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded-md border ${
                          entry.trigger_mode === 'constant'
                            ? 'bg-[#FCEEE8] text-[#B35B3D] border-[#F3D5C8]'
                            : entry.trigger_mode === 'regex'
                              ? 'bg-[#F5EEF8] text-[#7A4C8F] border-[#E4D4EC]'
                              : 'bg-[#EEF4F0] text-[#3F6B51] border-[#CFE3D6]'
                        }`}
                      >
                        {TRIGGER_MODE_LABELS[entry.trigger_mode]}
                      </span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded-md bg-[#F4EFE6] text-[#6E6259] font-mono">
                        {entry.insertion_slot}
                      </span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded-md bg-[#F4EFE6] text-[#6E6259] font-mono">
                        P{entry.priority}
                      </span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded-md bg-[#FAF7F2] border border-[#E8E0D5] text-[#8C7F74]">
                        扫深 {entry.scan_depth}
                      </span>
                    </div>

                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        data-testid={`wb-toggle-${entry.id}`}
                        disabled={busy}
                        onClick={() => void handleToggleEntry(entry)}
                        className={`px-2 py-0.5 rounded-lg text-[10px] font-medium border cursor-pointer ${
                          entry.enabled
                            ? 'bg-[#ECF4EE] text-[#3F6B51] border-[#C9E0CF]'
                            : 'bg-white text-[#8C7F74] border-[#E8E0D5]'
                        }`}
                      >
                        {entry.enabled ? '已启用' : '已停用'}
                      </button>
                      <button
                        type="button"
                        data-testid={`wb-edit-${entry.id}`}
                        disabled={busy}
                        onClick={() => openEdit(entry)}
                        aria-label={`编辑词条「${entry.name}」`}
                        className={`p-1.5 rounded-lg text-[#6E6259] hover:bg-[#F4EFE6] hover:text-[#2C2520] cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <Edit3 className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        data-testid={`wb-delete-${entry.id}`}
                        disabled={busy}
                        onClick={() => setPendingDeleteEntry(entry)}
                        aria-label={`删除词条「${entry.name}」`}
                        className={`p-1.5 rounded-lg text-[#9E2F2A] hover:bg-[#FDF0EF] cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        {busy ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                        ) : (
                          <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                        )}
                      </button>
                    </div>
                  </div>

                  {/* Scope & Keyword Pills */}
                  <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[10px]">
                    {isGlobal ? (
                      <span className="px-1.5 py-0.5 rounded bg-[#FAF7F2] border border-[#E8E0D5] text-[#8C7F74]">
                        作用域：全局
                      </span>
                    ) : (
                      <>
                        {entry.scope_character_id && (
                          <span className="px-1.5 py-0.5 rounded bg-[#FCEEE8] text-[#B35B3D]">
                            角色：{charNameMap.get(entry.scope_character_id) ?? entry.scope_character_id}
                          </span>
                        )}
                        {entry.scope_place_id && (
                          <span className="px-1.5 py-0.5 rounded bg-[#EEF4F0] text-[#3F6B51]">
                            地点：{placeNameMap.get(entry.scope_place_id) ?? entry.scope_place_id}
                          </span>
                        )}
                        {entry.scope_room_id && (
                          <span className="px-1.5 py-0.5 rounded bg-[#EEF2F7] text-[#455F7A]">
                            房间：{roomNameMap.get(entry.scope_room_id) ?? entry.scope_room_id}
                          </span>
                        )}
                      </>
                    )}

                    {entry.keywords.length > 0 && (
                      <span className="px-1.5 py-0.5 rounded bg-[#F4EFE6] text-[#4A3F38]">
                        主词：{entry.keywords.join(' / ')}
                      </span>
                    )}
                    {entry.secondary_keys.length > 0 && (
                      <span
                        className={`px-1.5 py-0.5 rounded ${
                          entry.secondary_logic === 'not_any'
                            ? 'bg-[#FDF0EF] text-[#9E2F2A]'
                            : 'bg-[#FDF4E2] text-[#9A6520]'
                        }`}
                      >
                        {entry.secondary_logic}：{entry.secondary_keys.join(' / ')}
                      </span>
                    )}
                  </div>

                  <pre className="mt-2 text-xs text-[#3C332C] leading-relaxed whitespace-pre-wrap break-words font-sans bg-[#FAF7F2]/80 rounded-lg px-2.5 py-2 border border-[#F0E9DF]">
                    {entry.content}
                  </pre>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Worldbook Hit & Budget Tester */}
      <section
        data-testid="wb-tester"
        className="bg-white rounded-2xl border border-[#E8E0D5] p-4 sm:p-5 shadow-[0_2px_12px_rgba(44,37,32,0.03)] space-y-4"
      >
        <div>
          <div className="flex items-center gap-2">
            <BookMarked className="w-4 h-4 text-[#5E836D] shrink-0" />
            <h2 className="text-[15px] font-semibold text-[#2C2520]">世界书命中与预算测试器</h2>
          </div>
          <p className="text-xs text-[#8C7F74] mt-1 leading-relaxed">
            输入样本消息（每行一条）并选择模拟的角色 / 地点 / 房间与字符预算，实时核验常驻槽位、关键词命中、递归深度与超预算裁剪明细。
          </p>
        </div>

        <label className="block space-y-1">
          <span className="text-[11px] font-medium text-[#6E6259]">样本消息（每行一条，从旧到新）</span>
          <textarea
            rows={3}
            data-testid="wb-test-messages-input"
            value={testMessages}
            onChange={(e) => setTestMessages(e.target.value)}
            placeholder="例如：今天我们去海边咖啡馆喝拿铁吧"
            className={`w-full min-w-0 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] leading-relaxed focus:bg-white ${INPUT_FOCUS_SAGE}`}
          />
        </label>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <label className="block space-y-1 min-w-0">
            <span className="text-[11px] font-medium text-[#6E6259]">模拟角色</span>
            <select
              data-testid="wb-test-character-select"
              value={testCharId}
              onChange={(e) => setTestCharId(e.target.value)}
              className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs"
            >
              <option value="">不指定角色</option>
              {characters.map((ch) => (
                <option key={ch.id} value={ch.id}>
                  {ch.name}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1 min-w-0">
            <span className="text-[11px] font-medium text-[#6E6259]">模拟地点</span>
            <select
              data-testid="wb-test-place-select"
              value={testPlaceId}
              onChange={(e) => {
                const nextPlace = e.target.value;
                setTestPlaceId(nextPlace);
                if (
                  nextPlace &&
                  testRoomId &&
                  !allRooms.some((r) => r.id === testRoomId && r.placeId === nextPlace)
                ) {
                  setTestRoomId('');
                }
              }}
              className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs"
            >
              <option value="">不指定地点</option>
              {places.map((pl) => (
                <option key={pl.id} value={pl.id}>
                  {pl.name}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1 min-w-0">
            <span className="text-[11px] font-medium text-[#6E6259]">模拟房间</span>
            <select
              data-testid="wb-test-room-select"
              value={testRoomId}
              onChange={(e) => setTestRoomId(e.target.value)}
              className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs"
            >
              <option value="">不指定房间</option>
              {testRoomOptions.map((rm) => (
                <option key={rm.id} value={rm.id}>
                  {testPlaceId ? rm.name : `${rm.placeName} · ${rm.name}`}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1 min-w-0">
            <span className="text-[11px] font-medium text-[#6E6259]">字符预算（max_chars）</span>
            <input
              type="number"
              min={1}
              max={50000}
              data-testid="wb-test-max-chars-input"
              value={testMaxChars}
              onChange={(e) => setTestMaxChars(e.target.value)}
              className="w-full min-w-0 px-2.5 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4 text-xs text-[#6E6259]">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={testRecursionEnabled}
                onChange={(e) => setTestRecursionEnabled(e.target.checked)}
                className="accent-[#5E836D] rounded"
              />
              <span>开启递归扫描</span>
            </label>
            <label className="inline-flex items-center gap-1.5">
              <span>最大递归深度（0–2）</span>
              <input
                type="number"
                min={0}
                max={2}
                value={testRecursionDepth}
                onChange={(e) => setTestRecursionDepth(Number(e.target.value))}
                className="w-14 px-2 py-1 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-center"
              />
            </label>
          </div>

          <button
            type="button"
            data-testid="wb-test-btn"
            disabled={testing}
            onClick={() => void handleRunTest()}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#5E836D] text-white text-xs font-medium hover:bg-[#4F715D] disabled:opacity-60 transition-colors cursor-pointer shrink-0"
          >
            {testing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            <span>运行命中测试</span>
          </button>
        </div>

        {testResult && (
          <div className="space-y-4 pt-2 border-t border-[#F2ECE3]">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="px-2.5 py-1 rounded-lg bg-[#EEF4F0] border border-[#CFE3D6] text-[#355A44] font-medium">
                命中 {testResult.matched_entries.length} 条
              </span>
              <span className="px-2.5 py-1 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-[#6E6259] font-mono">
                字符预算：{testResult.used_chars} / {testResult.max_chars}
              </span>
              <span
                className={`px-2.5 py-1 rounded-lg border font-medium ${
                  testResult.dropped_items.length > 0
                    ? 'bg-[#FDF4E2] border-[#ECD39E] text-[#9A6520]'
                    : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#8C7F74]'
                }`}
              >
                预算裁剪：{testResult.dropped_items.length} 条
              </span>
            </div>

            {/* Matched Entries */}
            <div data-testid="wb-test-matched-list" className="space-y-2">
              <div className="text-xs font-semibold text-[#2C2520]">命中词条明细</div>
              {testResult.matched_entries.length === 0 ? (
                <div className="rounded-xl border border-dashed border-[#E8E0D5] bg-[#FAF7F2]/60 px-3.5 py-3 text-xs text-[#8C7F74]">
                  未命中任何世界书词条。
                </div>
              ) : (
                <div className="space-y-1.5">
                  {testResult.matched_entries.map((m, idx) => (
                    <div
                      key={`${m.id}-${idx}`}
                      className="flex flex-wrap items-center gap-2 rounded-xl border border-[#E8E0D5] bg-[#FFFDFA] px-3 py-2 text-xs"
                    >
                      <span className="font-semibold text-[#2C2520]">{m.name}</span>
                      <span className="px-1.5 py-0.5 rounded bg-[#EEF4F0] text-[#3F6B51] text-[10px] font-mono">
                        {m.insertion_slot}
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-[#FCEEE8] text-[#B35B3D] text-[10px]">
                        命中：{m.hit || m.trigger_mode}
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-[#F5EEF8] text-[#7A4C8F] text-[10px] font-mono">
                        递归深度 {m.recursion_depth}
                      </span>
                      <span className="ml-auto text-[10px] font-mono text-[#8C7F74]">
                        {m.chars} chars{m.priority !== undefined ? ` · P${m.priority}` : ''}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Dropped Items */}
            <div
              data-testid="wb-test-dropped-list"
              className="rounded-xl border border-[#EFE0D4] bg-[#FFFBF7] p-3.5 space-y-2"
            >
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[#7D5842]">
                <AlertTriangle className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" />
                <span>预算裁剪明细（dropped_items · {testResult.dropped_items.length} 条）</span>
              </div>
              {testResult.dropped_items.length === 0 ? (
                <div className="text-[11px] text-[#8C7F74]">本轮无被裁剪词条。</div>
              ) : (
                <div className="space-y-1.5">
                  {testResult.dropped_items.map((d, idx) => (
                    <div
                      key={`${d.id ?? d.source}-${idx}`}
                      className="flex flex-wrap items-center gap-2 rounded-lg bg-white border border-[#EFE5DB] px-2.5 py-1.5 text-xs"
                    >
                      <span className="font-medium text-[#2C2520]">{d.name ?? d.source}</span>
                      <span className="px-1.5 py-0.5 rounded bg-[#FDF0EF] border border-[#F3C4C1] text-[#9E2F2A] text-[10px] font-mono">
                        {d.reason}
                      </span>
                      {d.insertion_slot && (
                        <span className="text-[10px] font-mono text-[#8C7F74]">
                          {d.insertion_slot}
                        </span>
                      )}
                      {d.chars !== undefined && (
                        <span className="ml-auto text-[10px] font-mono text-[#8C7F74]">
                          {d.chars} chars{d.priority !== undefined ? ` · P${d.priority}` : ''}
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Rendered Static & Dynamic Text Preview */}
            {(testResult.static_text || testResult.dynamic_text) && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                <div className="rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] p-3 space-y-1 min-w-0">
                  <div className="text-[11px] font-semibold text-[#6E6259] font-mono">
                    static_prefix 注入预览
                  </div>
                  <pre className="text-[11px] text-[#2C2520] whitespace-pre-wrap break-words font-mono max-h-40 overflow-y-auto">
                    {testResult.static_text || '（无）'}
                  </pre>
                </div>
                <div className="rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] p-3 space-y-1 min-w-0">
                  <div className="text-[11px] font-semibold text-[#6E6259] font-mono">
                    dynamic_tail 注入预览
                  </div>
                  <pre className="text-[11px] text-[#2C2520] whitespace-pre-wrap break-words font-mono max-h-40 overflow-y-auto">
                    {testResult.dynamic_text || '（无）'}
                  </pre>
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      <ConfirmDialog
        open={Boolean(pendingDeleteEntry)}
        title={pendingDeleteEntry ? `删除世界书词条「${pendingDeleteEntry.name}」？` : '删除世界书词条'}
        description={
          pendingDeleteEntry
            ? `确定删除世界书词条「${pendingDeleteEntry.name}」吗？删除后将立即从世界书中永久移除且不可撤销。`
            : ''
        }
        confirmLabel="确认删除"
        cancelLabel="取消"
        danger
        testId="wb-delete-dialog"
        cancelTestId="wb-delete-cancel-btn"
        confirmTestId="wb-delete-confirm-btn"
        onConfirm={() => {
          const target = pendingDeleteEntry;
          setPendingDeleteEntry(null);
          if (target) void handleDeleteEntry(target);
        }}
        onCancel={() => setPendingDeleteEntry(null)}
      />
    </div>
  );
}

// ============================================================================
// Main Page: KnowledgePage (Memory & Worldbook)
// ============================================================================

export function KnowledgePage() {
  const characters = useAppStore((s) => s.characters);
  const places = useAppStore((s) => s.places);
  const bootstrapLoaded = useAppStore((s) => s.bootstrapLoaded);
  const loadBootstrap = useAppStore((s) => s.loadBootstrap);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const [activeTab, setActiveTab] = useState<MainTab>('memory');
  const [selectedCharId, setSelectedCharId] = useState<string>('');
  const [memoryFilter, setMemoryFilter] = useState<MemoryFilter>('all');
  const mainTabIdPrefix = useId();
  const mainTabListRef = useRef<HTMLDivElement | null>(null);
  const prevMainTabRef = useRef<MainTab | null>(null);

  const [coreCards, setCoreCards] = useState<CharacterCoreCard[]>([]);
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [loadingCards, setLoadingCards] = useState(false);
  const [loadingMemories, setLoadingMemories] = useState(false);
  const [summarizing, setSummarizing] = useState(false);
  const [reindexing, setReindexing] = useState(false);

  const loadSeqRef = useRef(0);

  useEffect(() => {
    if (prevMainTabRef.current !== null && prevMainTabRef.current !== activeTab) {
      const activeEl = mainTabListRef.current?.querySelector<HTMLElement>('[aria-selected="true"]');
      scrollTabIntoView(activeEl ?? null);
    }
    prevMainTabRef.current = activeTab;
  }, [activeTab]);

  useEffect(() => {
    if (!bootstrapLoaded) {
      void loadBootstrap();
    }
  }, [bootstrapLoaded, loadBootstrap]);

  // Select default character once loaded
  useEffect(() => {
    if (characters.length === 0) return;
    const exists = characters.some((c) => c.id === selectedCharId);
    if (!exists) {
      const firstEnabled = characters.find((c) => c.enabled) ?? characters[0];
      setSelectedCharId(firstEnabled.id);
    }
  }, [characters, selectedCharId]);

  const activeCharacter = useMemo(
    () => characters.find((c) => c.id === selectedCharId) ?? null,
    [characters, selectedCharId],
  );

  const fetchCharacterCoreCards = useCallback(
    async (charId: string, seq: number) => {
      setLoadingCards(true);
      try {
        const cards = await api.getCoreCards(charId);
        if (seq !== loadSeqRef.current) return;
        setCoreCards(cards);
      } catch (err) {
        if (seq !== loadSeqRef.current) return;
        pushApiError(err, '加载核心人物卡失败');
      } finally {
        if (seq === loadSeqRef.current) {
          setLoadingCards(false);
        }
      }
    },
    [pushApiError],
  );

  const fetchCharacterMemories = useCallback(
    async (charId: string, filter: MemoryFilter, seq: number) => {
      setLoadingMemories(true);
      try {
        const params: {
          character_id: string;
          tier?: string;
          status?: string;
          imprint_level?: string;
          limit: number;
        } = { character_id: charId, limit: 200 };

        if (filter === 'superseded') {
          params.status = 'superseded';
        } else if (filter === 'imprint') {
          params.imprint_level = 'imprint';
        } else if (filter !== 'all') {
          params.tier = filter;
        }

        const list = await api.getMemories(params);
        if (seq !== loadSeqRef.current) return;
        setMemories(list);
      } catch (err) {
        if (seq !== loadSeqRef.current) return;
        pushApiError(err, '加载长期记忆失败');
      } finally {
        if (seq === loadSeqRef.current) {
          setLoadingMemories(false);
        }
      }
    },
    [pushApiError],
  );

  // Immediately clear prior character's state on character switch to guarantee zero cross-character flash
  const handleSelectCharacter = (charId: string) => {
    if (charId === selectedCharId) return;
    loadSeqRef.current += 1;
    setCoreCards([]);
    setMemories([]);
    setSelectedCharId(charId);
  };

  useEffect(() => {
    if (activeTab !== 'memory' || !selectedCharId) return;
    const seq = ++loadSeqRef.current;
    void Promise.all([
      fetchCharacterCoreCards(selectedCharId, seq),
      fetchCharacterMemories(selectedCharId, memoryFilter, seq),
    ]);
  }, [activeTab, selectedCharId, memoryFilter, fetchCharacterCoreCards, fetchCharacterMemories]);

  const reloadActiveCharacter = useCallback(async () => {
    if (!selectedCharId) return;
    const seq = ++loadSeqRef.current;
    await Promise.all([
      fetchCharacterCoreCards(selectedCharId, seq),
      fetchCharacterMemories(selectedCharId, memoryFilter, seq),
    ]);
  }, [selectedCharId, memoryFilter, fetchCharacterCoreCards, fetchCharacterMemories]);

  const handleSummarizeNow = async () => {
    if (!activeCharacter) return;
    setSummarizing(true);
    try {
      const res = await api.summarizeMemoriesNow({
        character_id: activeCharacter.id,
        force: true,
      });
      const detail = res.skipped_reason
        ? `（${res.skipped_reason}）`
        : `（新增 ${res.created_count ?? 0} / 合并 ${res.merged_count ?? 0}）`;
      pushToast({
        type: 'success',
        message: `已完成「${activeCharacter.name}」批沉淀${detail}`,
      });
      await reloadActiveCharacter();
    } catch (err) {
      pushApiError(err, '触发立即批沉淀失败');
    } finally {
      setSummarizing(false);
    }
  };

  const handleReindexEmbeddings = async () => {
    if (!activeCharacter) return;
    setReindexing(true);
    try {
      const res = await api.reindexMemoryEmbeddings({ character_id: activeCharacter.id });
      const dimText = res.dim ? ` · 维度 ${res.dim}` : '';
      pushToast({
        type: 'success',
        message: `已重建「${activeCharacter.name}」向量索引（重建 ${res.reindexed ?? 0} 条${dimText}）`,
      });
    } catch (err) {
      pushApiError(err, '重建向量索引失败');
    } finally {
      setReindexing(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto w-full px-4 sm:px-6 pt-5 sm:pt-7 pb-6 space-y-5 overflow-x-hidden">
      {/* Page Header & Main Tab Switcher */}
      <header className="bg-white rounded-2xl border border-[#E8E0D5] p-4 sm:p-5 shadow-[0_2px_12px_rgba(44,37,32,0.03)] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="min-w-0">
          <h1 className="text-lg sm:text-xl font-semibold text-[#2C2520] tracking-tight">
            记忆与世界书
          </h1>
          <p className="text-xs text-[#8C7F74] mt-1 leading-relaxed">
            按角色严格隔离的长期记忆与核心人物卡，以及支持三级作用域与预算归因的 Lorebook 世界书。
          </p>
        </div>

        <div
          ref={mainTabListRef}
          role="tablist"
          aria-label="知识库主分类"
          onKeyDown={handleTabListKeyDown}
          {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
          className="inline-flex flex-nowrap max-w-full overflow-x-auto no-scrollbar tide-tab-scroll p-1 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] shrink-0 self-start sm:self-auto gap-1"
        >
          {(
            [
              ['memory', 'knowledge-tab-memory', '长期记忆（按角色隔离）', Brain],
              ['worldbook', 'knowledge-tab-worldbook', '世界书（Lorebook）', BookOpen],
            ] as const
          ).map(([key, testId, label, Icon]) => {
            const active = activeTab === key;
            return (
              <button
                key={key}
                id={`${mainTabIdPrefix}-${key}`}
                type="button"
                role="tab"
                aria-selected={active}
                tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : active ? 0 : -1}
                data-testid={testId}
                onClick={() => setActiveTab(key)}
                onFocus={(e) => scrollTabIntoView(e.currentTarget)}
                {...(active ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
                className={`tide-tab shrink-0 inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium whitespace-nowrap transition-colors cursor-pointer border ${TAB_FOCUS_RING_CLS} ${
                  active
                    ? 'bg-white text-[#C86D4E] shadow-sm border-[#EFE6DA]'
                    : 'text-[#6E6259] hover:text-[#2C2520] border-transparent'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <div role="tabpanel" aria-labelledby={`${mainTabIdPrefix}-${activeTab}`}>
      {activeTab === 'memory' ? (
        <div className="space-y-5">
          {/* Character Isolation Bar */}
          <section className="bg-white rounded-2xl border border-[#E8E0D5] p-4 shadow-[0_2px_12px_rgba(44,37,32,0.03)] space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                {characters.length === 0 ? (
                  <span className="text-xs text-[#8C7F74]">暂无角色，请先在「角色管理」中创建角色。</span>
                ) : (
                  characters.map((ch) => {
                    const active = ch.id === selectedCharId;
                    return (
                      <button
                        key={ch.id}
                        type="button"
                        data-testid={`memory-char-tab-${ch.id}`}
                        onClick={() => handleSelectCharacter(ch.id)}
                        className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-xl text-xs font-medium border transition-colors cursor-pointer ${
                          active
                            ? 'bg-[#FCEEE8] text-[#B35B3D] border-[#E7BFA9] shadow-sm'
                            : 'bg-[#FAF7F2] text-[#6E6259] border-[#E8E0D5] hover:bg-[#F3ECE2]'
                        }`}
                      >
                        <StorybookAvatar char={ch} size={22} />
                        <span>{ch.name}</span>
                      </button>
                    );
                  })
                )}
              </div>

              {activeCharacter && (
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    data-testid="memory-summarize-btn"
                    disabled={summarizing}
                    onClick={() => void handleSummarizeNow()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] text-xs font-medium text-[#2C2520] hover:bg-[#F3ECE2] disabled:opacity-60 cursor-pointer"
                  >
                    {summarizing ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C86D4E]" />
                    ) : (
                      <Sparkles className="w-3.5 h-3.5 text-[#C86D4E]" />
                    )}
                    <span>立即批沉淀</span>
                  </button>
                  <button
                    type="button"
                    data-testid="memory-reindex-btn"
                    disabled={reindexing}
                    onClick={() => void handleReindexEmbeddings()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] text-xs font-medium text-[#2C2520] hover:bg-[#F3ECE2] disabled:opacity-60 cursor-pointer"
                  >
                    {reindexing ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-[#5E836D]" />
                    ) : (
                      <RefreshCw className="w-3.5 h-3.5 text-[#5E836D]" />
                    )}
                    <span>重建向量索引</span>
                  </button>
                  <button
                    type="button"
                    data-testid="memory-refresh-btn"
                    disabled={loadingCards || loadingMemories}
                    onClick={() => void reloadActiveCharacter()}
                    aria-label="刷新记忆库"
                    className="p-1.5 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] text-[#6E6259] hover:bg-[#F3ECE2] cursor-pointer"
                  >
                    <RefreshCw
                      className={`w-3.5 h-3.5 ${loadingCards || loadingMemories ? 'animate-spin' : ''}`}
                    />
                  </button>
                </div>
              )}
            </div>

            {activeCharacter && (
              <div className="flex items-center gap-2 rounded-xl bg-[#FAF7F2] border border-[#EFE8DE] px-3 py-2 text-[11px] text-[#6E6259]">
                <Shield className="w-3.5 h-3.5 text-[#5E836D] shrink-0" />
                <span>
                  硬隔离模式：当前仅查看、编辑与检索{' '}
                  <strong className="text-[#2C2520]">{activeCharacter.name}</strong>{' '}
                  的独立核心人物卡与长期记忆库，与其他角色数据零共享、零串库。
                </span>
              </div>
            )}
          </section>

          {activeCharacter && (
            <>
              <CoreCardsPanel
                character={activeCharacter}
                cards={coreCards}
                loading={loadingCards}
                onReload={reloadActiveCharacter}
              />

              <RecallTesterPanel character={activeCharacter} />

              <MemoryLibraryPanel
                character={activeCharacter}
                filter={memoryFilter}
                onFilterChange={setMemoryFilter}
                memories={memories}
                loading={loadingMemories}
                onReload={reloadActiveCharacter}
              />
            </>
          )}
        </div>
      ) : (
        <WorldbookPanel characters={characters} places={places} />
      )}
      </div>
    </div>
  );
}

export default KnowledgePage;
