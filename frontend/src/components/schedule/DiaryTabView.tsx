import { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  Calendar,
  ChevronDown,
  ChevronUp,
  Feather,
  Quote,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import type { MemoryItem } from '../../lib/types';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';

export type DiaryFilterMode = 'date' | 'all';

export interface DiaryTabViewProps {
  characterName: string;
  selectedDate: string;
  todayStr: string;
  diaries: MemoryItem[];
  loading?: boolean;
  /** Optional controlled filter mode; omit to use built-in date/all mode with auto-fallback */
  filterMode?: DiaryFilterMode;
  /** True when the user explicitly chose a date or filter tab */
  dateLinkedExplicitly?: boolean;
  onChangeFilterMode?: (mode: DiaryFilterMode) => void;
  onRefresh: () => void | Promise<void>;
  onOpenDiarySource: (msgId: number, diary: MemoryItem) => void | Promise<void>;
}

function formatTimeStamp(iso: string): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function resolveMoodBadge(
  diary: MemoryItem,
  characterName: string,
): { label: string; cls: string } | null {
  const subject = diary.subject?.trim();
  if (
    subject &&
    subject.length <= 16 &&
    subject !== characterName &&
    subject !== diary.character_id &&
    subject !== 'self' &&
    subject !== 'diary' &&
    subject !== 'user'
  ) {
    return {
      label: subject,
      cls: 'bg-[#EEF4F0] border-[#D2E3D7] text-[#3B664E]',
    };
  }
  if (diary.imprint_level === 'important') {
    return {
      label: '珍贵片段',
      cls: 'bg-[#FCEEE8] border-[#F0CFC0] text-[#B35B3D]',
    };
  }
  return null;
}

export function DiaryTabView({
  characterName,
  selectedDate,
  todayStr,
  diaries,
  loading = false,
  filterMode,
  dateLinkedExplicitly,
  onChangeFilterMode,
  onRefresh,
  onOpenDiarySource,
}: DiaryTabViewProps) {
  const [internalFilterMode, setInternalFilterMode] = useState<DiaryFilterMode>('date');
  const [internalExplicit, setInternalExplicit] = useState(false);
  const [expandedDiaryIds, setExpandedDiaryIds] = useState<Record<number, boolean>>({});

  // Reset expanded provenance disclosures when character changes
  useEffect(() => {
    setExpandedDiaryIds({});
  }, [characterName]);

  // Reset uncontrolled auto-fallback hint when date changes
  useEffect(() => {
    if (filterMode === undefined) {
      setInternalFilterMode('date');
      setInternalExplicit(false);
    }
  }, [selectedDate, filterMode]);

  const activeFilterMode = filterMode ?? internalFilterMode;
  const isExplicit =
    dateLinkedExplicitly !== undefined ? dateLinkedExplicitly : internalExplicit;

  const setMode = (nextMode: DiaryFilterMode) => {
    if (filterMode === undefined) {
      setInternalFilterMode(nextMode);
      setInternalExplicit(true);
    }
    onChangeFilterMode?.(nextMode);
  };

  const diariesForSelectedDate = useMemo(
    () =>
      diaries.filter((d) => {
        const dDate = d.diary_date || d.created_at.slice(0, 10) || '';
        return dDate === selectedDate;
      }),
    [diaries, selectedDate],
  );

  // Smooth auto-fallback to 'all' when selectedDate has no diary yet and user didn't force empty date view
  const autoSwitchedToAll =
    activeFilterMode === 'date' &&
    !isExplicit &&
    diariesForSelectedDate.length === 0 &&
    diaries.length > 0;

  const effectiveFilterMode: DiaryFilterMode = autoSwitchedToAll
    ? 'all'
    : activeFilterMode;

  const visibleDiaries =
    effectiveFilterMode === 'date' ? diariesForSelectedDate : diaries;

  const dateFilterLabel =
    selectedDate === todayStr ? '当日日记' : `${selectedDate}`;

  return (
    <section
      data-testid="diary-list"
      className="space-y-4 min-w-0"
    >
      {/* Top Lightweight Filter Bar */}
      <div className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-2xl px-3.5 sm:px-4 py-3 flex flex-wrap items-center justify-between gap-2.5 min-w-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-xl bg-[#ECF4EE] border border-[#D4E6D9] text-[#5E836D] flex items-center justify-center shrink-0">
            <BookOpen className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h2 className="text-sm font-bold text-[#2C2520] truncate">
              {characterName ? `${characterName} 的手账日记` : '角色独立日记'}
            </h2>
            <p className="text-[11px] text-[#7D7066]">
              第一人称私密心事 · 角色间严格隔离
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0 max-w-full">
          {/* Date vs All Segmented Pill */}
          <div
            role="group"
            aria-label="日记范围筛选"
            className="inline-flex items-center p-0.5 rounded-full bg-[#F4EFE6] border border-[#E6DDD0] text-[11px] font-semibold"
          >
            <button
              type="button"
              data-testid="diary-filter-date"
              aria-pressed={effectiveFilterMode === 'date'}
              onClick={() => setMode('date')}
              className={`min-h-7 px-3 py-1 rounded-full motion-safe:transition-colors cursor-pointer tabular-nums whitespace-nowrap ${FOCUS_RING} ${
                effectiveFilterMode === 'date'
                  ? 'bg-white text-[#B35B3D] shadow-2xs'
                  : 'text-[#6E6259] hover:text-[#2C2520]'
              }`}
            >
              {dateFilterLabel} ({diariesForSelectedDate.length})
            </button>
            <button
              type="button"
              data-testid="diary-filter-all"
              aria-pressed={effectiveFilterMode === 'all'}
              onClick={() => setMode('all')}
              className={`min-h-7 px-3 py-1 rounded-full motion-safe:transition-colors cursor-pointer tabular-nums whitespace-nowrap ${FOCUS_RING} ${
                effectiveFilterMode === 'all'
                  ? 'bg-white text-[#3B6952] shadow-2xs'
                  : 'text-[#6E6259] hover:text-[#2C2520]'
              }`}
            >
              全部日记 ({diaries.length})
            </button>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={() => void onRefresh()}
            aria-label="刷新角色日记"
            className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-full bg-white hover:bg-[#FAF7F2] border border-[#E8E0D5] text-[#6E6259] disabled:opacity-55 motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${loading ? 'motion-safe:animate-spin' : ''}`}
              aria-hidden="true"
            />
          </button>
        </div>
      </div>

      {/* Gentle Auto-Fallback Notice when Selected Date Has No Entry */}
      {autoSwitchedToAll && (
        <div
          role="status"
          className="rounded-2xl bg-[#FAF6EE] border border-[#EAE0CF] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-[#6A5C50]"
        >
          <span className="inline-flex items-center gap-1.5 min-w-0">
            <Feather className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <span className="break-words">
              {characterName || '她'}在{' '}
              <span className="font-semibold tabular-nums">{selectedDate}</span>{' '}
              还没有新日记，已为你平滑展开全部{' '}
              <span className="font-semibold tabular-nums">{diaries.length}</span> 篇日记。
            </span>
          </span>
        </div>
      )}

      {/* Body Area */}
      {loading && diaries.length === 0 ? (
        <div
          className="grid grid-cols-1 lg:grid-cols-2 gap-4"
          aria-busy="true"
          aria-label="正在加载角色日记"
        >
          {[1, 2].map((n) => (
            <div
              key={n}
              className="h-40 rounded-3xl bg-[#FFFDFA] border border-[#EAE1D3] motion-safe:animate-pulse"
            />
          ))}
        </div>
      ) : visibleDiaries.length === 0 ? (
        <div className="rounded-3xl bg-[#FFFDFA] border border-dashed border-[#DFD2C0] p-8 sm:p-10 text-center space-y-3">
          <div className="w-11 h-11 rounded-2xl bg-[#ECF4EE] border border-[#D4E6D9] text-[#5E836D] mx-auto flex items-center justify-center">
            <BookOpen className="w-5 h-5" aria-hidden="true" />
          </div>

          {diaries.length > 0 && effectiveFilterMode === 'date' ? (
            <>
              <h3 className="text-sm font-bold text-[#2C2520]">
                {characterName || '她'}在 {selectedDate} 还没有写下日记
              </h3>
              <p className="text-xs text-[#6E6259]">
                其它日期共有{' '}
                <span className="font-semibold tabular-nums">{diaries.length}</span>{' '}
                篇已保存的日记
              </p>
              <button
                type="button"
                onClick={() => setMode('all')}
                className={`min-h-9 inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-[#5E836D] hover:bg-[#4D705B] text-white text-xs font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                <span>查看全部日记 ({diaries.length})</span>
              </button>
            </>
          ) : (
            <>
              <h3 className="text-sm font-bold text-[#2C2520]">
                {characterName ? `${characterName} 还没有写下日记` : '暂无角色日记'}
              </h3>
              <p className="text-xs text-[#6E6259] leading-relaxed max-w-md mx-auto">
                每晚睡前后台生活 Tick 会基于她当日真实可见的互动与日程写下第一人称独立日记；切换上方角色胶囊可查看另一位角色的私密手账。
              </p>
            </>
          )}
        </div>
      ) : (
        <div
          className={
            visibleDiaries.length > 1
              ? 'grid grid-cols-1 lg:grid-cols-2 gap-4 items-start min-w-0'
              : 'max-w-3xl space-y-4 min-w-0'
          }
        >
          {visibleDiaries.map((diary, idx) => {
            const dateLabel =
              diary.diary_date || diary.created_at.slice(0, 10) || '未标注日期';
            const isImprint = diary.imprint_level === 'imprint';
            const moodBadge = resolveMoodBadge(diary, characterName);
            const hasProvenance = Boolean(
              diary.evidence_excerpt ||
                diary.source_msg_ids.length > 0 ||
                diary.event_time,
            );
            const isExpanded = Boolean(expandedDiaryIds[diary.id]);

            return (
              <article
                key={diary.id}
                data-testid={`diary-card-${diary.id}`}
                className={`${idx >= 2 ? 'tide-cv-item' : ''} relative overflow-hidden rounded-3xl border p-4 sm:p-5 space-y-3 shadow-[0_4px_16px_rgba(44,37,32,0.035)] min-w-0 ${
                  isImprint
                    ? 'bg-[#FFFEFA] border-[#E7CFA0]'
                    : 'bg-[#FFFDFA] border-[#EAE0D2]'
                }`}
              >
                {/* Stationery Top Accent Strip */}
                <div
                  aria-hidden="true"
                  className={`absolute inset-x-0 top-0 h-1 ${
                    isImprint
                      ? 'bg-gradient-to-r from-[#E6B85C] via-[#F2D591] to-[#E6B85C]'
                      : 'bg-gradient-to-r from-[#E8C5B5]/70 via-[#D7E6DC]/80 to-[#E8C5B5]/70'
                  }`}
                />

                {/* Card Header: Date, Imprint Gold Badge, Mood/Atmosphere Badge, Timestamp */}
                <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 min-w-0">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F3D8CC] text-xs font-semibold text-[#B35B3D] tabular-nums">
                      <Calendar className="w-3 h-3 shrink-0" aria-hidden="true" />
                      <span>{dateLabel}</span>
                    </span>

                    {isImprint && (
                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-[#FDF3DC] border border-[#E7C87E] text-[11px] font-bold text-[#8E5710]">
                        <Sparkles className="w-3 h-3 shrink-0 text-[#C98E26]" aria-hidden="true" />
                        <span>刻骨印记</span>
                      </span>
                    )}

                    {moodBadge && (
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded-full border text-[11px] font-medium ${moodBadge.cls}`}
                      >
                        {moodBadge.label}
                      </span>
                    )}
                  </div>

                  {diary.created_at && (
                    <span className="text-[11px] text-[#9C8F84] tabular-nums shrink-0">
                      写于 {formatTimeStamp(diary.created_at)}
                    </span>
                  )}
                </div>

                {/* Stationery Body Text */}
                <div className="rounded-2xl bg-[#FCF9F3]/80 border border-[#F2EAE0] px-3.5 py-3 text-[14px] sm:text-[14.5px] text-[#2C2520] leading-[1.82] whitespace-pre-wrap break-words">
                  {diary.content}
                </div>

                {/* Topic Capsules */}
                {diary.topics.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    {diary.topics.map((topic) => (
                      <span
                        key={topic}
                        className="px-2.5 py-0.5 rounded-full bg-[#F4EFE6] border border-[#EAE1D3] text-[11px] font-medium text-[#6B5F55]"
                      >
                        #{topic}
                      </span>
                    ))}
                  </div>
                )}

                {/* Expandable Diary Provenance */}
                {hasProvenance && (
                  <div className="pt-2 border-t border-[#EFE8DC]">
                    <button
                      type="button"
                      aria-expanded={isExpanded}
                      onClick={() =>
                        setExpandedDiaryIds((prev) => ({
                          ...prev,
                          [diary.id]: !isExpanded,
                        }))
                      }
                      className={`min-h-7 inline-flex items-center gap-1.5 text-xs font-medium text-[#7A6B5D] hover:text-[#B35B3D] motion-safe:transition-colors cursor-pointer rounded-lg px-1 -ml-1 ${FOCUS_RING}`}
                    >
                      <Quote className="w-3 h-3 shrink-0" aria-hidden="true" />
                      <span>{isExpanded ? '收起日记溯源' : '查看日记溯源'}</span>
                      {isExpanded ? (
                        <ChevronUp className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      ) : (
                        <ChevronDown className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      )}
                    </button>

                    {isExpanded && (
                      <div className="mt-2 rounded-2xl bg-[#FAF7F2] border border-[#ECE4D8] p-3 space-y-2 text-xs text-[#6E6259]">
                        {diary.evidence_excerpt && (
                          <p className="leading-relaxed whitespace-pre-wrap break-words italic text-[#534A43]">
                            “{diary.evidence_excerpt}”
                          </p>
                        )}
                        {diary.source_msg_ids.length > 0 && (
                          <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[#8C7F74]">
                            <span>溯源原消息：</span>
                            {diary.source_msg_ids.map((msgId) => (
                              <button
                                key={msgId}
                                type="button"
                                data-testid={`diary-source-msg-${msgId}`}
                                onClick={() => void onOpenDiarySource(msgId, diary)}
                                className={`min-h-6 inline-flex items-center gap-0.5 px-2 py-0.5 rounded-md bg-[#FCEEE8] hover:bg-[#F5D8CA] border border-[#F2D5C7] text-[#B35B3D] font-mono text-[11px] font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                              >
                                <span>#{msgId}</span>
                              </button>
                            ))}
                          </div>
                        )}
                        {diary.event_time && (
                          <div className="text-[11px] text-[#8C7F74] tabular-nums">
                            关联时间：{diary.event_time}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}

export default DiaryTabView;
