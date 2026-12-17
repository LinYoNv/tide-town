import { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  BookHeart,
  Bookmark,
  CalendarHeart,
  Clock,
  Feather,
  Flame,
  HeartHandshake,
  Home,
  Loader2,
  MessageCircleHeart,
  RefreshCw,
  Sparkles,
  Users,
  X,
} from 'lucide-react';
import { ApiError, api, buildApiUrl } from '../../lib/api';
import type { Character, CharacterBondBookResponse, CharacterBondSocialPeer } from '../../lib/types';
import { StorybookAvatar } from '../StorybookAvatar';

export interface BondBookModalProps {
  open: boolean;
  character: Character | null;
  onClose: () => void;
}

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

const CORE_CARD_KIND_META: Record<string, { label: string; badgeCls: string }> = {
  address: {
    label: '专属称呼',
    badgeCls: 'bg-[#FCEEE8] border-[#ECC5B4] text-[#9E4A2F]',
  },
  profile: {
    label: '她眼中的你',
    badgeCls: 'bg-[#F4EFE6] border-[#DFD2C0] text-[#5C4E43]',
  },
  relationship: {
    label: '彼此羁绊',
    badgeCls: 'bg-[#FEF3DF] border-[#EBD2A0] text-[#9A6517]',
  },
  promise: {
    label: '重要约定',
    badgeCls: 'bg-[#EEF5F0] border-[#C9DFD0] text-[#3B6952]',
  },
  boundary: {
    label: '在意与边界',
    badgeCls: 'bg-[#F7EEF3] border-[#E4CBD8] text-[#834663]',
  },
  rule: {
    label: '相处默契',
    badgeCls: 'bg-[#EDF2F8] border-[#CEDAE8] text-[#3F597A]',
  },
};

const SLEEP_STATE_META: Record<string, { label: string; cls: string }> = {
  asleep: {
    label: '正在熟睡',
    cls: 'bg-[#233348] text-[#FFD982] border-[#334863]',
  },
  drowsy: {
    label: '微微犯困',
    cls: 'bg-[#EEF1F7] text-[#4A5D7A] border-[#D5DDE9]',
  },
  awake: {
    label: '清醒陪伴中',
    cls: 'bg-[#EEF5F0] text-[#3B6952] border-[#CFE3D6]',
  },
};

function formatDateShort(raw: string | null | undefined): string {
  if (!raw) return '';
  const trimmed = raw.trim();
  if (!trimmed) return '';
  if (/^\d{4}-\d{2}-\d{2}/.test(trimmed)) {
    return trimmed.slice(0, 10);
  }
  const dt = new Date(trimmed);
  if (Number.isNaN(dt.getTime())) return trimmed;
  return `${dt.getFullYear()}-${String(dt.getMonth() + 1).padStart(2, '0')}-${String(dt.getDate()).padStart(2, '0')}`;
}

function PeerAvatar({ peer }: { peer: CharacterBondSocialPeer }) {
  const [failed, setFailed] = useState(false);
  const src = peer.avatar_url ? buildApiUrl(peer.avatar_url) : null;
  const initial = (peer.name || '?').trim().slice(0, 1) || '?';

  useEffect(() => {
    setFailed(false);
  }, [peer.avatar_url, peer.character_id]);

  if (src && !failed) {
    return (
      <img
        src={src}
        alt={`${peer.name} 头像`}
        decoding="async"
        onError={() => setFailed(true)}
        className="w-10 h-10 rounded-full object-cover object-top border border-[#E5D9C8] bg-[#F4EFE6] shrink-0"
      />
    );
  }
  return (
    <span
      aria-hidden="true"
      className="w-10 h-10 rounded-full bg-[#FCEEE8] border border-[#EBC5B3] text-[#B35B3D] font-bold text-sm inline-flex items-center justify-center shrink-0"
    >
      {initial}
    </span>
  );
}

/**
 * 「她眼中的我们」羁绊温度册 — 原生 <dialog> showModal() 暖纸手账弹窗
 * 严格零冰冷好感数值条，用里程碑、此刻余温、珍藏印记与社交小圈子传达长期陪伴感。
 */
export function BondBookModal({ open, character, onClose }: BondBookModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closingByPropRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const titleId = useId();
  const fetchSeqRef = useRef(0);

  const [data, setData] = useState<CharacterBondBookResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadBondBook = useCallback(async (charId: string) => {
    const seq = ++fetchSeqRef.current;
    setLoading(true);
    setError(null);
    try {
      const res = await api.getCharacterBondBook(charId);
      if (seq !== fetchSeqRef.current) return;
      setData(res);
    } catch (err) {
      if (seq !== fetchSeqRef.current) return;
      const msg =
        err instanceof ApiError
          ? err.message
          : err instanceof Error
            ? err.message
            : '读取羁绊温度册失败';
      setError(msg);
    } finally {
      if (seq === fetchSeqRef.current) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!open || !character?.id) return;
    setData(null);
    void loadBondBook(character.id);
  }, [open, character?.id, loadBondBook]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open]);

  // Safari fallback for declarative <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (
      !dialog ||
      typeof HTMLDialogElement === 'undefined' ||
      'closedBy' in HTMLDialogElement.prototype
    ) {
      return;
    }
    const isOutside = (e: PointerEvent) => {
      const rect = dialog.getBoundingClientRect();
      return (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
      );
    };
    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (dialog.open && pressedOutside && isOutside(e)) {
        dialog.close('');
      }
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const handleClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  const charName = data?.character.name || character?.name || '居民';
  const sleepMeta =
    SLEEP_STATE_META[data?.mood_warmth.sleep_state || character?.sleep_state || 'awake'] ??
    SLEEP_STATE_META.awake;

  return (
    <dialog
      ref={dialogRef}
      data-testid={open ? 'bond-book-dialog' : undefined}
      aria-labelledby={titleId}
      onClose={handleClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
      style={{
        backgroundColor: '#FFFDFA',
        borderColor: '#E6D6C7',
      }}
    >
      {open && character && (
        <div className="flex flex-col max-h-[86dvh] sm:max-h-[84dvh] bg-[#FFFDFA] text-[#2C2520] min-w-0">
          {/* Warm Stationery Header */}
          <header className="px-4 sm:px-6 pt-4 pb-3.5 border-b border-[#EFE7DA] bg-gradient-to-b from-[#FAF5EC] to-[#FFFDFA] flex items-center justify-between gap-3 shrink-0">
            <div className="flex items-center gap-3 min-w-0">
              <StorybookAvatar char={character} size={42} showMoodDot={false} />
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[#9E4A2F]">
                  <BookHeart className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>她眼中的我们 · 羁绊温度册</span>
                </div>
                <h1
                  id={titleId}
                  className="text-base sm:text-lg font-bold text-[#2C2520] truncate leading-snug"
                >
                  {charName}与你的小镇手账
                </h1>
              </div>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => void loadBondBook(character.id)}
                disabled={loading}
                aria-label="刷新温度册"
                title="刷新温度册"
                className={`inline-flex items-center justify-center min-w-8 min-h-8 p-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F3ECE1] border border-[#E8E0D5] text-[#6E6259] hover:text-[#2C2520] disabled:opacity-50 cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <RefreshCw
                  className={`w-4 h-4 ${loading ? 'motion-safe:animate-spin' : ''}`}
                  aria-hidden="true"
                />
              </button>
              <button
                type="button"
                data-testid="bond-book-close-btn"
                onClick={() => dialogRef.current?.close('')}
                aria-label="关闭羁绊温度册"
                className={`inline-flex items-center justify-center min-w-8 min-h-8 p-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E8E0D5] text-[#6E6259] hover:text-[#B35B3D] cursor-pointer motion-safe:transition-colors ${FOCUS_RING_CLS}`}
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>
          </header>

          {/* Scrollable Body */}
          <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-4 sm:py-5 space-y-5 tide-thin-scrollbar min-w-0">
            {loading && !data ? (
              <div className="py-12 flex flex-col items-center justify-center gap-2.5 text-[#7D7066]">
                <Loader2 className="w-6 h-6 text-[#C86D4E] motion-safe:animate-spin" aria-hidden="true" />
                <p className="text-xs font-medium">正在翻开{charName}的羁绊温度册…</p>
              </div>
            ) : error ? (
              <div className="rounded-2xl bg-[#FDF0EF] border border-[#F0C8C5] p-4 text-center space-y-2.5">
                <p className="text-xs text-[#9E342F] break-words">{error}</p>
                <button
                  type="button"
                  onClick={() => void loadBondBook(character.id)}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#FFFDFA] border border-[#E5B8B5] text-xs font-semibold text-[#9E342F] hover:bg-[#FAF0EF] cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                  重新读取
                </button>
              </div>
            ) : data ? (
              <>
                {/* Section 1: 陪伴里程碑 */}
                <section
                  aria-label="陪伴里程碑"
                  data-testid="bond-book-milestones"
                  className="rounded-2xl bg-[#FAF6EE] border border-[#EAE0D0] p-3.5 sm:p-4 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="w-7 h-7 rounded-xl bg-[#FCEEE8] border border-[#F2D3C5] text-[#C86D4E] inline-flex items-center justify-center shrink-0">
                        <Clock className="w-3.5 h-3.5" aria-hidden="true" />
                      </span>
                      <div className="min-w-0">
                        <h2 className="text-sm font-bold text-[#2C2520]">陪伴里程碑</h2>
                        {data.milestones.first_met_date && (
                          <p className="text-[11px] text-[#6B5D51]">
                            相识于 {formatDateShort(data.milestones.first_met_date)}
                          </p>
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                    <div className="rounded-xl bg-[#FFFDFA] border border-[#EDE5D9] px-3 py-2.5 min-w-0">
                      <div className="text-[11px] text-[#6B5D51] flex items-center gap-1">
                        <HeartHandshake className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
                        <span className="truncate">相识相伴</span>
                      </div>
                      <div className="mt-1 text-lg font-bold text-[#2C2520] tabular-nums">
                        {data.milestones.days_together}
                        <span className="text-xs font-medium text-[#6B5D51] ml-0.5">天</span>
                      </div>
                    </div>

                    <div className="rounded-xl bg-[#FFFDFA] border border-[#EDE5D9] px-3 py-2.5 min-w-0">
                      <div className="text-[11px] text-[#6B5D51] flex items-center gap-1">
                        <Home className="w-3 h-3 text-[#5E836D] shrink-0" aria-hidden="true" />
                        <span className="truncate">聊过房间</span>
                      </div>
                      <div className="mt-1 text-lg font-bold text-[#2C2520] tabular-nums">
                        {data.milestones.rooms_chatted_count}
                        <span className="text-xs font-medium text-[#6B5D51] ml-0.5">处</span>
                      </div>
                    </div>

                    <div className="rounded-xl bg-[#FFFDFA] border border-[#EDE5D9] px-3 py-2.5 min-w-0">
                      <div className="text-[11px] text-[#6B5D51] flex items-center gap-1">
                        <MessageCircleHeart className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
                        <span className="truncate">互动消息</span>
                      </div>
                      <div className="mt-1 text-lg font-bold text-[#2C2520] tabular-nums">
                        {data.milestones.total_messages}
                        <span className="text-xs font-medium text-[#6B5D51] ml-0.5">条</span>
                      </div>
                    </div>

                    <div className="rounded-xl bg-[#FFFDFA] border border-[#EDE5D9] px-3 py-2.5 min-w-0">
                      <div className="text-[11px] text-[#6B5D51] flex items-center gap-1">
                        <Bookmark className="w-3 h-3 text-[#C98A2C] shrink-0" aria-hidden="true" />
                        <span className="truncate">珍藏金句</span>
                      </div>
                      <div className="mt-1 text-lg font-bold text-[#2C2520] tabular-nums">
                        {data.milestones.bookmarked_count}
                        <span className="text-xs font-medium text-[#6B5D51] ml-0.5">句</span>
                      </div>
                    </div>

                    <div className="col-span-2 sm:col-span-1 rounded-xl bg-[#FFFDFA] border border-[#EDE5D9] px-3 py-2.5 min-w-0">
                      <div className="text-[11px] text-[#6B5D51] flex items-center gap-1">
                        <Feather className="w-3 h-3 text-[#5E836D] shrink-0" aria-hidden="true" />
                        <span className="truncate">手账日记</span>
                      </div>
                      <div className="mt-1 text-lg font-bold text-[#2C2520] tabular-nums">
                        {data.milestones.diary_count}
                        <span className="text-xs font-medium text-[#6B5D51] ml-0.5">篇</span>
                      </div>
                    </div>
                  </div>

                  {data.milestones.next_important_date && (
                    <div className="rounded-xl bg-gradient-to-r from-[#FFF7E8] to-[#FCEEE8] border border-[#EED3AE] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <CalendarHeart className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                        <div className="min-w-0">
                          <div className="text-xs font-bold text-[#5E3A1E] break-words">
                            下一个重要日子：{data.milestones.next_important_date.title || data.milestones.next_important_date.name}
                          </div>
                          <div className="text-[11px] text-[#8C623D]">
                            {data.milestones.next_important_date.target_date}
                            {data.milestones.next_important_date.note
                              ? ` · ${data.milestones.next_important_date.note}`
                              : ''}
                          </div>
                        </div>
                      </div>
                      <span className="inline-flex items-center px-2.5 py-1 rounded-full bg-[#FFFDFA] border border-[#E8C59B] text-xs font-bold text-[#B35B3D] tabular-nums shrink-0">
                        {data.milestones.next_important_date.is_today ||
                        data.milestones.next_important_date.days_until === 0
                          ? '就是今天'
                          : `还有 ${data.milestones.next_important_date.days_until} 天`}
                      </span>
                    </div>
                  )}
                </section>

                {/* Section 2: 此刻情绪余温 */}
                <section
                  aria-label="此刻情绪余温"
                  data-testid="bond-book-mood"
                  className="rounded-2xl bg-[#FFFDFA] border border-[#EAE0D0] p-3.5 sm:p-4 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="w-7 h-7 rounded-xl bg-[#FFF3E6] border border-[#F2D9BE] text-[#C86D4E] inline-flex items-center justify-center shrink-0">
                        <Flame className="w-3.5 h-3.5" aria-hidden="true" />
                      </span>
                      <h2 className="text-sm font-bold text-[#2C2520]">此刻情绪余温</h2>
                    </div>
                    <span
                      className={`inline-flex items-center px-2.5 py-0.5 rounded-full border text-[11px] font-semibold ${sleepMeta.cls}`}
                    >
                      {sleepMeta.label}
                    </span>
                  </div>

                  {data.mood_warmth.mood_whisper ? (
                    <blockquote className="rounded-xl bg-[#FFF7F1] border border-[#F3D8CC] px-3.5 py-3 text-sm text-[#4A352A] leading-relaxed break-words">
                      「{data.mood_warmth.mood_whisper}」
                    </blockquote>
                  ) : (
                    <p className="text-xs text-[#6B5D51] bg-[#FAF7F2] rounded-xl px-3.5 py-2.5 border border-[#EFE7DA]">
                      此刻心境平缓安静，正等待下一次闲聊的微风。
                    </p>
                  )}

                  {data.mood_warmth.tone_summary && (
                    <p className="text-xs text-[#5E5248] leading-relaxed break-words">
                      {data.mood_warmth.tone_summary}
                    </p>
                  )}

                  {data.mood_warmth.active_conditions.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-0.5">
                      {data.mood_warmth.active_conditions.map((cond, idx) => (
                        <span
                          key={`${cond.label}-${idx}`}
                          title={cond.description || cond.label}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FEF6EB] border border-[#EED8B8] text-[11px] font-medium text-[#7D5324] max-w-full"
                        >
                          <Sparkles className="w-3 h-3 text-[#C98A2C] shrink-0" aria-hidden="true" />
                          <span className="truncate">{cond.label}</span>
                        </span>
                      ))}
                    </div>
                  )}
                </section>

                {/* Section 3: 她珍藏的印记 */}
                <section
                  aria-label="她珍藏的印记"
                  data-testid="bond-book-imprints"
                  className="rounded-2xl bg-[#FFFDFA] border border-[#EAE0D0] p-3.5 sm:p-4 space-y-3.5"
                >
                  <div className="flex items-center gap-2">
                    <span className="w-7 h-7 rounded-xl bg-[#EEF5F0] border border-[#CFE3D6] text-[#4C7A61] inline-flex items-center justify-center shrink-0">
                      <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
                    </span>
                    <h2 className="text-sm font-bold text-[#2C2520]">她珍藏的印记</h2>
                  </div>

                  {data.core_cards.length === 0 && data.imprints.length === 0 ? (
                    <p className="text-xs text-[#6B5D51] bg-[#FAF7F2] rounded-xl px-3.5 py-3 border border-[#EFE7DA] leading-relaxed">
                      你们的日常故事才刚开始落笔。随着对话与陪伴积累，她记在心底的核心卡片与刻骨瞬间会温柔地收录在这里。
                    </p>
                  ) : (
                    <div className="space-y-3.5">
                      {data.core_cards.length > 0 && (
                        <div className="space-y-2">
                          <h3 className="text-xs font-semibold text-[#6B5D51]">
                            心底核心卡片（{data.core_cards.length}）
                          </h3>
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                            {data.core_cards.map((card) => {
                              const kindMeta = CORE_CARD_KIND_META[card.kind] ?? {
                                label: card.kind || '心意',
                                badgeCls: 'bg-[#F4EFE6] border-[#DFD2C0] text-[#5C4E43]',
                              };
                              return (
                                <article
                                  key={card.id}
                                  className="rounded-xl bg-[#FAF7F2] border border-[#EAE0D0] p-3 space-y-1.5 min-w-0"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                                    <span className="text-xs font-bold text-[#2C2520] break-words">
                                      {card.label}
                                    </span>
                                    <span
                                      className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold shrink-0 ${kindMeta.badgeCls}`}
                                    >
                                      {kindMeta.label}
                                    </span>
                                  </div>
                                  <p className="text-xs text-[#554940] leading-relaxed whitespace-pre-wrap break-words">
                                    {card.content}
                                  </p>
                                </article>
                              );
                            })}
                          </div>
                        </div>
                      )}

                      {data.imprints.length > 0 && (
                        <div className="space-y-2">
                          <h3 className="text-xs font-semibold text-[#6B5D51]">
                            刻骨记忆与温柔片段（{data.imprints.length}）
                          </h3>
                          <div className="space-y-2">
                            {data.imprints.map((imp) => {
                              const isDeepImprint = imp.imprint_level === 'imprint';
                              return (
                                <article
                                  key={imp.id}
                                  className={`rounded-xl border p-3 space-y-1.5 min-w-0 ${
                                    isDeepImprint
                                      ? 'bg-[#FFF8F3] border-[#EBC7B4]'
                                      : 'bg-[#FAF7F2] border-[#EAE0D0]'
                                  }`}
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                                    <span
                                      className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                                        isDeepImprint
                                          ? 'bg-[#FCEEE8] border-[#E8BCA7] text-[#9E4A2F]'
                                          : 'bg-[#FEF6E6] border-[#EBD5A9] text-[#8F5F1A]'
                                      }`}
                                    >
                                      {isDeepImprint ? '刻骨印记' : '珍贵记忆'}
                                    </span>
                                    {(imp.event_time || imp.created_at) && (
                                      <span className="text-[11px] text-[#6E6054] tabular-nums">
                                        {formatDateShort(imp.event_time || imp.created_at)}
                                      </span>
                                    )}
                                  </div>

                                  <p className="text-xs sm:text-[13px] text-[#352C26] leading-relaxed whitespace-pre-wrap break-words">
                                    {imp.content}
                                  </p>

                                  {imp.evidence_excerpt && (
                                    <blockquote className="pl-2.5 border-l-2 border-[#DEC8B4] text-[11px] text-[#6B5D51] italic leading-relaxed break-words">
                                      「{imp.evidence_excerpt}」
                                    </blockquote>
                                  )}

                                  {imp.topics.length > 0 && (
                                    <div className="flex flex-wrap gap-1 pt-0.5">
                                      {imp.topics.slice(0, 6).map((topic, idx) => (
                                        <span
                                          key={`${imp.id}-topic-${idx}`}
                                          className="px-2 py-0.5 rounded-full bg-[#FFFDFA] border border-[#E6DDD0] text-[10px] text-[#6B5D51]"
                                        >
                                          #{topic}
                                        </span>
                                      ))}
                                    </div>
                                  )}
                                </article>
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </section>

                {/* Section 4: 小镇社交小圈子 */}
                <section
                  aria-label="小镇社交小圈子"
                  data-testid="bond-book-social-circle"
                  className="rounded-2xl bg-[#FFFDFA] border border-[#EAE0D0] p-3.5 sm:p-4 space-y-3"
                >
                  <div className="flex items-center gap-2">
                    <span className="w-7 h-7 rounded-xl bg-[#F3EFFA] border border-[#DDD4EC] text-[#6B548E] inline-flex items-center justify-center shrink-0">
                      <Users className="w-3.5 h-3.5" aria-hidden="true" />
                    </span>
                    <h2 className="text-sm font-bold text-[#2C2520]">小镇社交小圈子</h2>
                  </div>

                  {data.social_circle.length === 0 ? (
                    <p className="text-xs text-[#6B5D51] bg-[#FAF7F2] rounded-xl px-3.5 py-3 border border-[#EFE7DA] leading-relaxed">
                      最近还没有和其他小镇居民同框互动的记录。一起在群聊房间偶遇或幕后串门后，这里会出现她的小圈子。
                    </p>
                  ) : (
                    <ul className="space-y-2">
                      {data.social_circle.map((peer) => (
                        <li
                          key={peer.character_id}
                          className="rounded-xl bg-[#FAF7F2] border border-[#EAE0D0] p-3 flex items-start gap-3 min-w-0"
                        >
                          <PeerAvatar peer={peer} />
                          <div className="min-w-0 flex-1 space-y-1">
                            <div className="flex flex-wrap items-center justify-between gap-1.5">
                              <span className="text-xs font-bold text-[#2C2520] truncate">
                                {peer.name}
                              </span>
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FFFDFA] border border-[#E5D9C8] text-[10.5px] font-semibold text-[#6E6259] tabular-nums shrink-0">
                                共处 {peer.interaction_count} 次
                                {peer.backstage_count > 0 ? ` · 幕后 ${peer.backstage_count}` : ''}
                              </span>
                            </div>
                            {peer.recent_summary && (
                              <p className="text-xs text-[#5E5248] leading-relaxed break-words">
                                {peer.recent_summary}
                              </p>
                            )}
                            {peer.last_together_at && (
                              <div className="text-[10.5px] text-[#6E6054] tabular-nums">
                                最近同框：{formatDateShort(peer.last_together_at)}
                              </div>
                            )}
                          </div>
                        </li>
                      ))}
                    </ul>
                  )}
                </section>
              </>
            ) : null}
          </div>
        </div>
      )}
    </dialog>
  );
}

export default BondBookModal;
