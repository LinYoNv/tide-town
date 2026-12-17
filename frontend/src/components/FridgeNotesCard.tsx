import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
} from 'react';
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Clock,
  Loader2,
  Plus,
  RefreshCw,
  StickyNote,
  X,
} from 'lucide-react';
import { ApiError, api } from '../lib/api';
import type { FridgeNote } from '../lib/types';
import { useAppStore } from '../stores/appStore';

const FRIDGE_COLLAPSED_STORAGE_KEY = 'rp_town_fridge_collapsed';
const MAX_NOTE_CHARS = 120;
const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--t-accent)]';

function readStoredCollapsed(): boolean {
  try {
    return localStorage.getItem(FRIDGE_COLLAPSED_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function isNoteActive(note: FridgeNote, nowMs: number): boolean {
  const expMs = Date.parse(note.expires_at);
  if (!Number.isFinite(expMs)) return true;
  return expMs > nowMs;
}

function formatRemainingHours(expiresAt: string, nowMs: number): string {
  const expMs = Date.parse(expiresAt);
  if (!Number.isFinite(expMs)) return '有效期内';
  const diffMs = expMs - nowMs;
  if (diffMs <= 0) return '即将过期';
  const mins = Math.ceil(diffMs / 60_000);
  if (mins < 60) return `剩约 ${Math.max(1, mins)} 分钟`;
  const hours = Math.ceil(diffMs / 3_600_000);
  return `剩约 ${hours} 小时`;
}

export interface FridgeNotesCardProps {
  /** Increment to trigger a silent refresh from parent page actions. */
  refreshSignal?: number;
}

/**
 * Warm hand-journal living-room fridge sticky notes card (D5).
 * Notes stay active for 24h or 48h (up to 3 active notes, <= 120 chars each)
 * and are naturally noticed by residents in live state & next-day scheduling.
 */
export function FridgeNotesCard({ refreshSignal = 0 }: FridgeNotesCardProps) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const [notes, setNotes] = useState<FridgeNote[]>([]);
  const [maxCount, setMaxCount] = useState<number>(3);
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [collapsed, setCollapsed] = useState<boolean>(readStoredCollapsed);
  const [composing, setComposing] = useState<boolean>(false);
  const [draftText, setDraftText] = useState<string>('');
  const [ttlHours, setTtlHours] = useState<24 | 48>(24);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const bodyId = useId();
  const inputId = useId();
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const loadSeqRef = useRef<number>(0);
  const hasLoadedOnceRef = useRef<boolean>(false);
  const draftRevRef = useRef<number>(0);
  const isComposingRef = useRef<boolean>(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const loadNotes = useCallback(async (silent = false) => {
    const seq = ++loadSeqRef.current;
    if (!silent) {
      setLoading(true);
      setLoadError(null);
    }
    try {
      const res = await api.getFridgeNotes();
      if (!mountedRef.current || seq !== loadSeqRef.current) return;
      setNotes(Array.isArray(res.notes) ? res.notes : []);
      if (typeof res.max_count === 'number' && res.max_count > 0) {
        setMaxCount(res.max_count);
      }
      setLoadError(null);
      setNowMs(Date.now());
    } catch (err) {
      if (!mountedRef.current || seq !== loadSeqRef.current) return;
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error && err.message.trim()
            ? err.message.trim()
            : '暂时没能读到冰箱门上的便签，请稍后重试';
      setLoadError(msg);
    } finally {
      if (mountedRef.current && seq === loadSeqRef.current) {
        hasLoadedOnceRef.current = true;
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    // Always perform a visible initial load on mount even if remounted with refreshSignal > 0;
    // subsequent refreshSignal updates run silently in the background.
    void loadNotes(hasLoadedOnceRef.current);
  }, [loadNotes, refreshSignal]);

  // Keep remaining-hours countdown & expired-note pruning fresh every minute
  useEffect(() => {
    const timer = window.setInterval(() => {
      setNowMs(Date.now());
    }, 60_000);
    return () => window.clearInterval(timer);
  }, []);

  const activeNotes = useMemo(
    () => notes.filter((note) => isNoteActive(note, nowMs)),
    [notes, nowMs],
  );
  const isFull = activeNotes.length >= maxCount;
  const charCount = draftText.length;
  const isOverLimit = charCount > MAX_NOTE_CHARS;
  const canSubmit = !submitting && !isFull && draftText.trim().length > 0 && !isOverLimit;

  const persistCollapsed = (next: boolean) => {
    setCollapsed(next);
    try {
      localStorage.setItem(FRIDGE_COLLAPSED_STORAGE_KEY, next ? '1' : '0');
    } catch {
      // ignore storage errors
    }
  };

  const handleOpenCompose = () => {
    if (collapsed) persistCollapsed(false);
    setComposing(true);
    requestAnimationFrame(() => {
      textareaRef.current?.focus();
    });
  };

  const submitNote = async () => {
    if (!canSubmit) return;
    const submittedText = draftText;
    const submittedTtl = ttlHours;
    const submitRev = draftRevRef.current;
    setSubmitting(true);
    try {
      // Preserve verbatim user input (backend validates trimmed non-empty & stores verbatim text)
      const res = await api.createFridgeNote({ text: submittedText, ttl_hours: submittedTtl });
      if (!mountedRef.current) return;
      setNotes(Array.isArray(res.notes) ? res.notes : []);
      if (typeof res.max_count === 'number' && res.max_count > 0) {
        setMaxCount(res.max_count);
      }
      setLoadError(null);
      if (draftRevRef.current === submitRev) {
        draftRevRef.current += 1;
        setDraftText('');
        setComposing(false);
      }
      setNowMs(Date.now());
      pushToast({ type: 'success', message: '小纸条已贴到客厅冰箱门上' });
    } catch (err) {
      pushApiError(err, '贴上冰箱贴失败');
    } finally {
      if (mountedRef.current) setSubmitting(false);
    }
  };

  const handleSubmitForm = (e: FormEvent) => {
    e.preventDefault();
    void submitNote();
  };

  const handleTextareaKeyDown = (e: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (submitting || e.nativeEvent.isComposing || isComposingRef.current || e.keyCode === 229) {
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      void submitNote();
    }
  };

  const handleDeleteNote = async (noteId: string) => {
    if (deletingId) return;
    setDeletingId(noteId);
    try {
      const res = await api.deleteFridgeNote(noteId);
      if (!mountedRef.current) return;
      setNotes((prev) => (Array.isArray(res.notes) ? res.notes : prev.filter((n) => n.id !== noteId)));
      if (typeof res.max_count === 'number' && res.max_count > 0) {
        setMaxCount(res.max_count);
      }
      setLoadError(null);
      setNowMs(Date.now());
      pushToast({ type: 'info', message: '已撕下这张冰箱贴' });
    } catch (err) {
      pushApiError(err, '撕下冰箱贴失败');
    } finally {
      if (mountedRef.current) setDeletingId(null);
    }
  };

  return (
    <section
      data-testid="fridge-notes-card"
      aria-label="客厅冰箱贴"
      className="rounded-2xl overflow-hidden transition-colors"
      style={{
        background: 'var(--t-surface)',
        border: '1px solid var(--t-line)',
        boxShadow: 'var(--t-shadow-sm)',
        color: 'var(--t-ink)',
      }}
    >
      {/* Header Bar */}
      <div className="px-3.5 sm:px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0 flex-1">
          <span
            aria-hidden="true"
            className="inline-flex items-center justify-center w-6 h-6 rounded-lg shrink-0"
            style={{ background: 'var(--t-accent-soft)', color: 'var(--t-accent)' }}
          >
            <StickyNote className="w-3.5 h-3.5" />
          </span>
          <div className="min-w-0 flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <h2 className="text-sm font-bold tracking-tight shrink-0">客厅冰箱贴</h2>
            <span
              data-testid="fridge-notes-count"
              className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold tabular-nums shrink-0"
              style={{ background: 'var(--t-paper)', border: '1px solid var(--t-line)', color: 'var(--t-ink-soft)' }}
            >
              {activeNotes.length} / {maxCount}
            </span>
            <span className="text-[11px] truncate hidden sm:inline" style={{ color: 'var(--t-ink-soft)' }}>
              给明天的大家留张小纸条，会在聊天与排班里自然被看到
            </span>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {!composing && (
            <button
              type="button"
              data-testid="fridge-note-open-compose"
              disabled={isFull}
              title={isFull ? `最多同时贴 ${maxCount} 张便签，请先撕下一张` : '贴一张新冰箱贴'}
              onClick={handleOpenCompose}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed transition-opacity hover:opacity-95 whitespace-nowrap ${FOCUS_RING}`}
              style={{
                background: 'var(--t-accent-btn-bg, var(--t-accent))',
                color: 'var(--t-accent-btn-ink, #ffffff)',
              }}
            >
              <Plus className="w-3 h-3 shrink-0" aria-hidden="true" />
              <span>贴纸条</span>
            </button>
          )}

          <button
            type="button"
            data-testid="fridge-notes-toggle"
            aria-expanded={!collapsed}
            aria-controls={bodyId}
            onClick={() => persistCollapsed(!collapsed)}
            className={`town-topbar-pill inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer whitespace-nowrap ${FOCUS_RING}`}
          >
            <span>{collapsed ? '展开' : '收起'}</span>
            {collapsed ? (
              <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
            ) : (
              <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Body */}
      {!collapsed && (
        <div
          id={bodyId}
          className="px-3.5 sm:px-4 pb-3.5 pt-2.5 space-y-3"
          style={{ borderTop: '1px solid var(--t-line)' }}
        >
          {/* Compose Form */}
          {composing && (
            <form
              data-testid="fridge-note-form"
              onSubmit={handleSubmitForm}
              className="rounded-xl p-3 space-y-2.5"
              style={{
                background: 'var(--t-paper)',
                border: '1px solid var(--t-line)',
              }}
            >
              <div className="flex items-center justify-between gap-2">
                <label htmlFor={inputId} className="text-xs font-semibold">
                  写一张贴在冰箱门上的小纸条
                </label>
                <span
                  className="text-[11px] tabular-nums font-medium"
                  style={{ color: isOverLimit ? '#C2413B' : 'var(--t-ink-soft)' }}
                >
                  {charCount} / {MAX_NOTE_CHARS}
                </span>
              </div>

              <textarea
                ref={textareaRef}
                id={inputId}
                data-testid="fridge-note-input"
                rows={2}
                maxLength={MAX_NOTE_CHARS}
                disabled={submitting}
                value={draftText}
                onChange={(e) => {
                  if (submitting) return;
                  draftRevRef.current += 1;
                  setDraftText(e.target.value);
                }}
                onCompositionStart={() => {
                  isComposingRef.current = true;
                }}
                onCompositionEnd={() => {
                  isComposingRef.current = false;
                }}
                onBlur={() => {
                  isComposingRef.current = false;
                }}
                onKeyDown={handleTextareaKeyDown}
                placeholder="例如：明天上午想一起去街角买刚出炉的面包，或者今晚会晚一点回家～"
                className={`w-full rounded-xl px-3 py-2 text-xs leading-relaxed resize-none disabled:opacity-65 disabled:cursor-not-allowed ${FOCUS_RING}`}
                style={{
                  background: 'var(--t-surface-solid)',
                  border: `1px solid ${isOverLimit ? '#C2413B' : 'var(--t-line)'}`,
                  color: 'var(--t-ink)',
                }}
              />

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5" role="group" aria-label="便签有效时长">
                  <span className="text-[11px]" style={{ color: 'var(--t-ink-soft)' }}>
                    保留时长：
                  </span>
                  {([24, 48] as const).map((hours) => {
                    const active = ttlHours === hours;
                    return (
                      <button
                        key={hours}
                        type="button"
                        data-testid={`fridge-ttl-${hours}`}
                        aria-pressed={active}
                        disabled={submitting}
                        onClick={() => setTtlHours(hours)}
                        className={`px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed transition-colors ${FOCUS_RING}`}
                        style={
                          active
                            ? {
                                background: 'var(--t-accent-soft)',
                                border: '1px solid var(--t-accent)',
                                color: 'var(--t-accent)',
                              }
                            : {
                                background: 'var(--t-surface-solid)',
                                border: '1px solid var(--t-line)',
                                color: 'var(--t-ink-soft)',
                              }
                        }
                      >
                        {hours} 小时
                      </button>
                    );
                  })}
                </div>

                <div className="flex items-center gap-1.5 ml-auto">
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={() => {
                      if (submitting) return;
                      draftRevRef.current += 1;
                      setComposing(false);
                      setDraftText('');
                    }}
                    className={`town-topbar-pill px-3 py-1 rounded-full text-[11px] font-medium cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${FOCUS_RING}`}
                  >
                    取消
                  </button>
                  <button
                    type="submit"
                    data-testid="fridge-note-submit"
                    disabled={!canSubmit}
                    className={`inline-flex items-center gap-1 px-3 py-1 rounded-full text-[11px] font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed transition-opacity hover:opacity-95 ${FOCUS_RING}`}
                    style={{
                      background: 'var(--t-accent-btn-bg, var(--t-accent))',
                      color: 'var(--t-accent-btn-ink, #ffffff)',
                    }}
                  >
                    {submitting ? (
                      <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <StickyNote className="w-3 h-3" aria-hidden="true" />
                    )}
                    <span>贴到冰箱门</span>
                  </button>
                </div>
              </div>
            </form>
          )}

          {/* Inline refresh error when existing notes are already displayed */}
          {loadError && activeNotes.length > 0 && (
            <div
              data-testid="fridge-notes-error"
              role="alert"
              className="rounded-xl px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px]"
              style={{
                background: 'var(--t-paper)',
                border: '1px solid var(--t-line)',
                color: 'var(--t-ink-soft)',
              }}
            >
              <span className="inline-flex items-center gap-1.5 min-w-0">
                <AlertCircle className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                <span className="break-words">刷新冰箱贴失败：{loadError}</span>
              </span>
              <button
                type="button"
                data-testid="fridge-notes-retry"
                disabled={loading}
                onClick={() => void loadNotes(false)}
                className={`town-topbar-pill inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold cursor-pointer disabled:opacity-50 shrink-0 ${FOCUS_RING}`}
              >
                <RefreshCw className={`w-3 h-3 ${loading ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
                <span>重试</span>
              </button>
            </div>
          )}

          {/* Active Notes Grid, Error State, or Empty State */}
          {loading && activeNotes.length === 0 ? (
            <div className="h-14 rounded-xl motion-safe:animate-pulse" style={{ background: 'var(--t-paper)' }} />
          ) : loadError && activeNotes.length === 0 ? (
            <div
              data-testid="fridge-notes-error"
              role="alert"
              className="rounded-xl px-3.5 py-3 flex flex-wrap items-center justify-between gap-2 text-xs"
              style={{
                background: 'var(--t-paper)',
                border: '1px dashed var(--t-line)',
                color: 'var(--t-ink-soft)',
              }}
            >
              <span className="inline-flex items-center gap-1.5 min-w-0">
                <AlertCircle className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                <span className="break-words">加载冰箱贴失败：{loadError}</span>
              </span>
              <button
                type="button"
                data-testid="fridge-notes-retry"
                disabled={loading}
                onClick={() => void loadNotes(false)}
                className={`town-topbar-pill inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer disabled:opacity-50 shrink-0 ${FOCUS_RING}`}
              >
                <RefreshCw className={`w-3 h-3 ${loading ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
                <span>重试</span>
              </button>
            </div>
          ) : activeNotes.length === 0 ? (
            <div
              data-testid="fridge-notes-empty"
              className="rounded-xl px-3.5 py-3 flex flex-wrap items-center justify-between gap-2 text-xs"
              style={{
                background: 'var(--t-paper)',
                border: '1px dashed var(--t-line)',
                color: 'var(--t-ink-soft)',
              }}
            >
              <span>冰箱门上现在空空的——可以留一句明天的小计划、想吃的东西或出门提醒。</span>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              {activeNotes.map((note) => {
                const isDeleting = deletingId === note.id;
                const remainingLabel = formatRemainingHours(note.expires_at, nowMs);
                return (
                  <article
                    key={note.id}
                    data-testid={`fridge-note-item-${note.id}`}
                    className="fridge-note-paper pt-5 pb-3 px-3.5 flex flex-col justify-between gap-2.5 min-w-0"
                  >
                    <p className="text-xs leading-relaxed whitespace-pre-wrap break-words min-w-0">
                      {note.text}
                    </p>

                    <div
                      className="flex items-center justify-between gap-2 pt-2 text-[10.5px]"
                      style={{
                        borderTop: '1px dashed var(--t-line)',
                        color: 'var(--t-ink-soft)',
                      }}
                    >
                      <span className="inline-flex items-center gap-1 min-w-0 tabular-nums">
                        <Clock className="w-3 h-3 shrink-0" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                        <span className="truncate">{remainingLabel}</span>
                      </span>

                      <button
                        type="button"
                        data-testid={`fridge-note-delete-${note.id}`}
                        disabled={Boolean(deletingId)}
                        onClick={() => void handleDeleteNote(note.id)}
                        aria-label="撕下这张冰箱贴"
                        title="撕下便签"
                        className={`inline-flex items-center gap-0.5 px-2 py-0.5 rounded-full text-[10.5px] font-medium cursor-pointer disabled:opacity-50 transition-colors hover:opacity-100 shrink-0 ${FOCUS_RING}`}
                        style={{
                          background: 'var(--t-accent-soft)',
                          color: 'var(--t-accent)',
                        }}
                      >
                        {isDeleting ? (
                          <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                        ) : (
                          <X className="w-3 h-3" aria-hidden="true" />
                        )}
                        <span>撕下</span>
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          )}

          {isFull && (
            <p className="text-[11px]" style={{ color: 'var(--t-ink-soft)' }}>
              冰箱门已贴满 {maxCount} 张便签，如需贴新纸条请先撕下一张旧便签。
            </p>
          )}
        </div>
      )}
    </section>
  );
}

export default FridgeNotesCard;
