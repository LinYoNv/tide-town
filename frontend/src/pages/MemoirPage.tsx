import {
  useCallback, useEffect, useId, useMemo, useRef, useState,
  type KeyboardEvent,
} from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  ArrowUpRight, BookHeart, BookOpen, Calendar, CalendarClock, Check, ChevronDown, ChevronUp,
  CloudSun, Download, ExternalLink, Globe, ImageOff, Images, Loader2, Pencil, Quote,
  RefreshCw, Search, Shirt, Sparkles, Stamp, Theater, Tv, X,
} from 'lucide-react';
import { ImageLightbox, type ImageLightboxItem } from '../components/ImageLightbox';
import { StorybookAvatar } from '../components/StorybookAvatar';
import { BackstageTabView, groupBackstageMessages } from '../components/schedule/BackstageTabView';
import { DiaryTabView, type DiaryFilterMode } from '../components/schedule/DiaryTabView';
import { DiarySourceDialog, type DiarySourceModalData } from '../components/schedule/ScheduleDialogs';
import { formatHourMinute } from '../components/schedule/scheduleHelpers';
import { api, buildApiUrl } from '../lib/api';
import { listDirectedScenes } from '../lib/directedScenes';
import { downloadPolaroidPostcard, type PolaroidPostcardInput } from '../lib/polaroidPostcard';
import type {
  BackgroundTickResult, Character, MemoirBookmarkItem, MemoirDayGroup,
  MemoirImageItem, MemoirResponse, MemoirSummary, MemoirTvWatchItem, MemoryItem,
  MessageBookmarkItem, TimelineMessage, WorldScope,
} from '../lib/types';
import { townWs } from '../lib/ws';
import { findRoomMeta, useAppStore } from '../stores/appStore';

type MemoirTab = 'timeline' | 'bookmarks' | 'backstage' | 'diary';
type RangeMode = 'month' | 'recent30';
type MemoirImageWithOrigin = MemoirImageItem & { message_id?: number | null; room_key?: string | null };

interface DiaryLoadState {
  charId: string;
  items: MemoryItem[];
  settled: boolean;
  succeeded: boolean;
}

const RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const PILL = `inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${RING}`;
const HAS_NATIVE_FOCUSGROUP =
  typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'focusGroup');
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const BOOKMARK_NOTE_MAX_CHARS = 500;
const BOOKMARKS_PAGE_SIZE = 100;
const IMG_KIND: Record<string, string> = {
  chat_selfie: '自拍', chat_scene: '场景画', wardrobe_ref: '服饰参考',
  character_ref: '角色参考', daily_outfit: '今日穿搭', test: '测试',
};
const TV_SOURCE_LABELS: Record<string, string> = {
  bilibili: 'B站',
  youtube: 'YouTube',
  local: '本地影片',
  url: '在线视频',
  direct: '直链视频',
  hls: '流媒体',
};

function formatTvSourceKind(raw: string): string {
  const key = raw.trim().toLowerCase();
  return TV_SOURCE_LABELS[key] || raw || '共看';
}

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function parseTabParam(raw: string | null): MemoirTab | null {
  return raw === 'timeline' || raw === 'bookmarks' || raw === 'backstage' || raw === 'diary' ? raw : null;
}

function readUrlCharParam(params: URLSearchParams): string | null {
  const raw = params.get('char')?.trim() || params.get('character_id')?.trim() || '';
  return raw || null;
}

function isValidIsoDate(val: string | null | undefined): val is string {
  if (!val || !ISO_DATE_RE.test(val)) return false;
  const [y, m, d] = val.split('-').map((n) => Number.parseInt(n, 10));
  if (m < 1 || m > 12 || d < 1 || d > 31) return false;
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
}

function getTodayInTz(tz: string): string {
  try {
    const s = new Intl.DateTimeFormat('en-CA', { timeZone: tz, year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date());
    if (/^\d{4}-\d{2}-\d{2}$/.test(s)) return s;
  } catch { /* fallback */ }
  return new Date().toISOString().slice(0, 10);
}

function roomKeyToHighlightRoute(roomKey: string | null | undefined, messageId?: number | null): string | null {
  if (!roomKey) return null;
  const base = roomKey === 'phone:group' ? '/phone/group'
    : roomKey.startsWith('room:') && roomKey.slice(5).trim() ? `/room/${encodeURIComponent(roomKey.slice(5).trim())}`
    : roomKey.startsWith('phone:dm:') && roomKey.slice(9).trim() ? `/phone/${encodeURIComponent(roomKey.slice(9).trim())}`
    : null;
  if (!base) return null;
  return typeof messageId === 'number' && Number.isFinite(messageId) && messageId > 0 ? `${base}?highlight_msg=${Math.round(messageId)}` : base;
}

function sumMemoirDays(days: MemoirDayGroup[]): MemoirSummary {
  const s: MemoirSummary = { diaries: 0, bookmarks: 0, outfits: 0, images: 0, backstage: 0 };
  for (const d of days) { s.diaries += d.diaries.length; s.bookmarks += d.bookmarks.length; s.outfits += d.outfits.length; s.images += d.images.length; s.backstage += d.backstage.length; }
  return s;
}

function countNoteChars(text: string): number {
  return Array.from(text).length;
}

function syncTvWatchlistQuoteNote(
  list: MemoirTvWatchItem[] | undefined,
  messageId: number,
  rawNote: string,
): MemoirTvWatchItem[] | undefined {
  if (!list) return list;
  return list.map((tv) => ({
    ...tv,
    bookmarked_quotes: Array.isArray(tv.bookmarked_quotes)
      ? tv.bookmarked_quotes.map((q) =>
          q.message_id === messageId ? { ...q, note: rawNote } : q,
        )
      : [],
  }));
}

function removeTvWatchlistQuote(
  list: MemoirTvWatchItem[] | undefined,
  messageId: number,
): MemoirTvWatchItem[] | undefined {
  if (!list) return list;
  return list.map((tv) => ({
    ...tv,
    bookmarked_quotes: Array.isArray(tv.bookmarked_quotes)
      ? tv.bookmarked_quotes.filter((q) => q.message_id !== messageId)
      : [],
  }));
}

function sortDiariesDesc(items: MemoryItem[]): MemoryItem[] {
  return items.toSorted((a, b) => {
    const dA = a.diary_date || a.created_at.slice(0, 10) || '';
    const dB = b.diary_date || b.created_at.slice(0, 10) || '';
    return dB.localeCompare(dA) || (b.created_at || '').localeCompare(a.created_at || '') || b.id - a.id;
  });
}

function formatTickSummary(res: BackgroundTickResult | null | undefined): string {
  const tick = (res?.tick ?? res ?? {}) as Record<string, unknown>;
  const countOf = (v: unknown) => (typeof v === 'number' ? v : Array.isArray(v) ? v.length : 0);
  const parts: string[] = [];
  if (typeof tick.current_hour === 'number') parts.push(formatHourMinute(tick.current_hour, 0));
  if (typeof tick.advanced_slots === 'number' && tick.advanced_slots > 0) parts.push(`推进 ${tick.advanced_slots} 条日程`);
  if (Array.isArray(tick.moved_characters) && tick.moved_characters.length > 0) parts.push(`${tick.moved_characters.length} 位角色更新位置`);
  const bsCount = countOf(tick.backstage_generated ?? tick.backstage_count);
  const dyCount = countOf(tick.diaries_generated ?? tick.diary_count);
  if (bsCount > 0) parts.push(`生成 ${bsCount} 段幕后`);
  if (dyCount > 0) parts.push(`写入 ${dyCount} 篇日记`);
  return parts.length > 0 ? `后台生活 Tick 完成（${parts.join(' · ')}）` : '已触发后台生活 Tick，并刷新幕后小剧场与角色日记';
}

function scrollTabIntoView(el: HTMLElement | null) {
  el?.scrollIntoView({ block: 'nearest', inline: 'nearest', container: 'nearest' } as ScrollIntoViewOptions);
}

function handleTabListKeyDown(e: KeyboardEvent<HTMLDivElement>) {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const isArrow = e.key === 'ArrowLeft' || e.key === 'ArrowRight';
  const isEdge = e.key === 'Home' || e.key === 'End';
  if ((!isArrow && !isEdge) || (HAS_NATIVE_FOCUSGROUP && isArrow)) return;
  const tabs = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'));
  const idx = tabs.indexOf(document.activeElement as HTMLButtonElement);
  if (tabs.length <= 1 || idx === -1) return;
  e.preventDefault();
  const nextIdx = e.key === 'ArrowRight' ? (idx + 1) % tabs.length
    : e.key === 'ArrowLeft' ? (idx - 1 + tabs.length) % tabs.length
      : e.key === 'Home' ? 0 : tabs.length - 1;
  tabs[nextIdx]?.focus();
  scrollTabIntoView(tabs[nextIdx] ?? null);
}

function scrollPageToTop() {
  if (typeof window === 'undefined') return;
  const reduced = typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
}

function PolaroidTile({
  src, title, subtitle, originRoute, originTestId, broken, postcardBusy,
  onBroken, onOpen, onExportPostcard,
}: {
  src: string; title: string; subtitle?: string; originRoute?: string | null;
  originTestId?: string; broken: boolean; postcardBusy?: boolean;
  onBroken: () => void; onOpen: () => void; onExportPostcard?: () => void;
}) {
  return (
    <figure className="rounded-2xl border border-[#E8DFD2] bg-white p-2 pb-2.5 shadow-xs flex flex-col gap-1.5 min-w-0">
      <button type="button" onClick={onOpen} aria-label={`查看大图：${title}`} className={`block w-full aspect-[4/5] rounded-xl overflow-hidden bg-[#F4EFE6] cursor-zoom-in group ${RING}`}>
        {broken ? (
          <span className="w-full h-full flex flex-col items-center justify-center gap-1 text-[11px] text-[#8C7F74]">
            <ImageOff className="w-5 h-5 text-[#C86D4E]" aria-hidden="true" /><span>加载失败</span>
          </span>
        ) : (
          <img src={src} alt={title} loading="lazy" decoding="async" onError={onBroken} className="w-full h-full object-cover transition-transform duration-300 group-hover:scale-[1.03]" />
        )}
      </button>
      <figcaption className="px-0.5 flex items-center justify-between gap-1 text-[11px] text-[#5A4F47] min-w-0">
        <span className="truncate font-medium text-[#2C2520]">{title}</span>
        <div className="flex items-center gap-1 shrink-0">
          {onExportPostcard && (
            <button
              type="button"
              disabled={postcardBusy}
              onClick={onExportPostcard}
              aria-label={`导出明信片（${title}）`}
              title="生成拍立得明信片"
              className={`inline-flex items-center justify-center w-6 h-6 rounded-md border border-[#EAE0D3] bg-[#FAF7F2] hover:bg-[#FCEEE8] text-[#B35B3D] disabled:opacity-50 cursor-pointer ${RING}`}
            >
              {postcardBusy ? <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" /> : <Stamp className="w-3 h-3" aria-hidden="true" />}
            </button>
          )}
          {originRoute ? (
            <Link to={originRoute} data-testid={originTestId} aria-label={`原对话（${title}）`} className={`shrink-0 text-[10px] font-medium text-[#B35B3D] hover:underline rounded ${RING}`}>原对话</Link>
          ) : subtitle ? (
            <span className="shrink-0 text-[10px] text-[#8C7F74] truncate max-w-[68px]">{subtitle}</span>
          ) : null}
        </div>
      </figcaption>
    </figure>
  );
}

function DiaryCharacterSwitcher({
  characters, selectedCharId, onSelectChar,
}: {
  characters: Character[];
  selectedCharId: string;
  onSelectChar: (charId: string) => void;
}) {
  if (characters.length === 0) return null;
  return (
    <div
      role="group"
      aria-label="切换日记角色"
      className="flex flex-nowrap items-center gap-1.5 overflow-x-auto no-scrollbar py-0.5"
    >
      {characters.map((ch) => {
        const active = ch.id === selectedCharId;
        return (
          <button
            key={ch.id}
            type="button"
            data-testid={`memoir-diary-char-${ch.id}`}
            aria-pressed={active}
            onClick={() => onSelectChar(ch.id)}
            className={`shrink-0 min-h-8 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-semibold motion-safe:transition-colors whitespace-nowrap cursor-pointer ${RING} ${
              active
                ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] shadow-2xs'
                : 'bg-white/90 border-[#E6DDD0] text-[#534A43] hover:border-[#D4C5B4] hover:text-[#2C2520]'
            }`}
          >
            <StorybookAvatar char={ch} size={22} moodWhisper={ch.mood_whisper} />
            <span>{ch.name}</span>
          </button>
        );
      })}
    </div>
  );
}

function BookmarkNoteEditor({
  messageId,
  inputId,
  draft,
  saving,
  placeholder,
  surface,
  onChange,
  onCancel,
  onSave,
}: {
  messageId: number;
  inputId: string;
  draft: string;
  saving: boolean;
  placeholder: string;
  surface: 'timeline' | 'tab';
  onChange: (val: string) => void;
  onCancel: () => void;
  onSave: () => void;
}) {
  const charCount = countNoteChars(draft);
  const isOverLimit = charCount > BOOKMARK_NOTE_MAX_CHARS;
  const limitErrorId = `${inputId}-limit-error`;
  const wrapperCls =
    surface === 'timeline'
      ? 'space-y-2 rounded-xl bg-white border border-[#E8D5C4] p-2.5'
      : 'space-y-2 rounded-xl bg-[#FAF7F2] border border-[#E8D5C4] p-3';
  const textareaBg = surface === 'timeline' ? 'bg-[#FAF7F2]' : 'bg-white';

  return (
    <div className={wrapperCls}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label htmlFor={inputId} className="block text-[11px] font-semibold text-[#8A5A3B]">
          手账批注（留空保存可清除批注）
        </label>
        <span
          data-testid={`memoir-bookmark-note-counter-${messageId}`}
          className={`text-[11px] tabular-nums font-medium ${
            isOverLimit ? 'text-[#A63530] font-semibold' : 'text-[#6E594B]'
          }`}
        >
          {charCount} / {BOOKMARK_NOTE_MAX_CHARS}
        </span>
      </div>
      <textarea
        id={inputId}
        data-testid={`memoir-bookmark-note-input-${messageId}`}
        rows={2}
        value={draft}
        disabled={saving}
        aria-invalid={isOverLimit || undefined}
        aria-describedby={isOverLimit ? limitErrorId : undefined}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className={`w-full rounded-lg border ${
          isOverLimit ? 'border-[#D9534F]' : 'border-[#E5DACB]'
        } ${textareaBg} px-2.5 py-1.5 text-base sm:text-xs text-[#2C2520] placeholder:text-[#8C7F74] resize-y ${RING}`}
      />
      {isOverLimit && (
        <p id={limitErrorId} role="alert" className="text-[11px] font-medium text-[#A63530]">
          手账批注最多 {BOOKMARK_NOTE_MAX_CHARS} 字，当前已超出 {charCount - BOOKMARK_NOTE_MAX_CHARS} 字，请精简后再保存
        </p>
      )}
      <div className="flex flex-wrap items-center justify-end gap-1.5">
        <button
          type="button"
          disabled={saving}
          onClick={onCancel}
          className={`px-2.5 py-1 rounded-lg border border-[#E2D6C5] bg-white hover:bg-[#FAF7F2] text-[11px] font-medium text-[#5A4F47] disabled:opacity-50 cursor-pointer ${RING}`}
        >
          取消
        </button>
        <button
          type="button"
          data-testid={`memoir-bookmark-save-note-${messageId}`}
          disabled={saving || isOverLimit}
          onClick={onSave}
          className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-[11px] font-semibold disabled:opacity-50 cursor-pointer ${RING}`}
        >
          {saving ? (
            <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
          ) : (
            <Check className="w-3 h-3" aria-hidden="true" />
          )}
          <span>{saving ? '保存中…' : '保存批注'}</span>
        </button>
      </div>
    </div>
  );
}

interface MemoirTimelinePanelProps {
  memoirTitle: string;
  worldName: string;
  worldShortName: string;
  rangeMode: RangeMode;
  selectedMonth: string;
  memoir: MemoirResponse | null;
  days: MemoirDayGroup[];
  charMap: Map<string, Character>;
  loading: boolean;
  memoirSettled: boolean;
  loadError: string | null;
  unbookmarkBusy: Record<number, boolean>;
  editingNoteIds: Record<number, boolean>;
  noteDraftsByMsgId: Record<number, string>;
  savingNoteByMsg: Record<number, boolean>;
  postcardBusyKey: string | null;
  expandedBackstage: Record<string, boolean>;
  brokenImgs: Record<string, boolean>;
  onRetry: () => void;
  onUnbookmark: (bm: MemoirBookmarkItem) => void;
  onStartEditNote: (messageId: number, currentNote: string) => void;
  onChangeNoteDraft: (messageId: number, val: string) => void;
  onCancelEditNote: (messageId: number) => void;
  onSaveNote: (messageId: number) => void;
  onExportPostcard: (key: string, input: PolaroidPostcardInput) => void;
  onToggleBackstage: (localDate: string) => void;
  onOpenDiaryFromTimeline: (characterId: string, diaryDate: string) => void;
  onOpenBackstageTab: () => void;
  onImageBroken: (fullUrl: string) => void;
  onOpenLightboxBySrc: (src: string) => void;
}

function MemoirTimelinePanel({
  memoirTitle, worldName, worldShortName, rangeMode, selectedMonth, memoir, days, charMap,
  loading, memoirSettled, loadError, unbookmarkBusy, editingNoteIds, noteDraftsByMsgId,
  savingNoteByMsg, postcardBusyKey, expandedBackstage, brokenImgs,
  onRetry, onUnbookmark, onStartEditNote, onChangeNoteDraft, onCancelEditNote, onSaveNote,
  onExportPostcard, onToggleBackstage, onOpenDiaryFromTimeline,
  onOpenBackstageTab, onImageBroken, onOpenLightboxBySrc,
}: MemoirTimelinePanelProps) {
  return (
    <div className="space-y-5 min-w-0">
      {loadError && (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#F3C4C1] bg-[#FDF0EF] px-4 py-3 text-xs text-[#9E2F2A]">
          <span>加载{memoirTitle}失败：{loadError}</span>
          <button type="button" onClick={onRetry} className={`rounded-lg border border-[#EBC4B5] bg-white px-3 py-1 font-medium hover:bg-[#FDF5F4] cursor-pointer ${RING}`}>重试</button>
        </div>
      )}

      {(loading || !memoirSettled) && !memoir ? (
        <div role="progressbar" aria-label={`正在翻开${memoirTitle}`} className="rounded-3xl border border-[#E8E0D5] bg-[#FFFDFA] py-16 flex items-center justify-center text-sm text-[#7D7066]">
          <Loader2 className="w-4 h-4 mr-2 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" /><span>正在装订你们的{worldShortName}手账…</span>
        </div>
      ) : days.length === 0 ? (
        <section data-testid="memoir-empty" className="rounded-3xl border border-dashed border-[#DFD3C3] bg-[#FFFDFA] py-14 px-6 text-center space-y-3">
          <div className="w-12 h-12 rounded-2xl bg-[#FDF4EB] border border-[#EFE0CC] text-[#C86D4E] flex items-center justify-center mx-auto"><BookHeart className="w-6 h-6" aria-hidden="true" /></div>
          <h2 className="text-base font-semibold text-[#2C2520]">{rangeMode === 'recent30' ? '最近 30 天还没有手账记录' : `${selectedMonth} 还没有手账记录`}</h2>
          <p className="text-xs sm:text-sm text-[#7D7066] max-w-md mx-auto leading-relaxed">可以在聊天中点击『收藏』金句、生图或等待每晚日记生成，这里会自动汇集成你们的{worldShortName}手账</p>
          <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
            <Link to="/town" className={`inline-flex items-center gap-1 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3.5 py-1.5 text-xs font-medium text-[#B35B3D] ${RING}`}><span>回{worldShortName}聊天</span><ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" /></Link>
            <Link to="/gallery" className={`inline-flex items-center gap-1 rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] px-3.5 py-1.5 text-xs font-medium text-[#5A4F47] ${RING}`}><Images className="w-3.5 h-3.5" aria-hidden="true" /><span>查看生图记录</span></Link>
          </div>
        </section>
      ) : (
        <ol role="list" className={`space-y-5 transition-opacity ${loading ? 'opacity-70' : ''}`}>
          {days.map((day) => {
            const [yr = '', mo = '', dd = ''] = day.local_date.split('-');
            const polaroidOutfits = day.outfits.filter((o) => Boolean(o.image_url));
            const textOutfits = day.outfits.filter((o) => !o.image_url);
            const hasMedia = polaroidOutfits.length > 0 || day.images.length > 0;
            const tvList = day.tv_watchlist ?? [];
            const backstageOpen = Boolean(expandedBackstage[day.local_date]);
            const backstageId = `memoir-backstage-${day.local_date}`;

            return (
              <li key={day.local_date} data-testid={`memoir-day-${day.local_date}`} className="tide-cv-item rounded-3xl border border-[#E8DFD2] bg-[#FFFDFA] shadow-[0_3px_16px_rgba(44,37,32,0.04)] overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-3 px-4 sm:px-5 py-3.5 bg-gradient-to-r from-[#FAF3E8] via-[#FDF8F1] to-[#FFFDFA] border-b border-[#EFE5D7]">
                  <div className="flex items-center gap-3 min-w-0">
                    <div aria-hidden="true" className="w-12 h-12 rounded-2xl border-2 border-dashed border-[#D9A791] bg-[#FFFBF6] flex flex-col items-center justify-center shrink-0 rotate-[-2deg]">
                      <span className="text-[11px] font-bold tracking-tight text-[#B35B3D] leading-none">{mo && dd ? `${mo}.${dd}` : day.local_date}</span>
                      <span className="text-[9px] text-[#9C7D6B] mt-0.5 leading-none">{yr}</span>
                    </div>
                    <div className="min-w-0 space-y-1">
                      <h2 className="text-sm sm:text-base font-bold text-[#2C2520] flex flex-wrap items-center gap-x-2 gap-y-0.5">
                        <span>{day.local_date}</span>{day.weekday_cn && <span className="text-xs font-medium text-[#7D7066]">{day.weekday_cn}</span>}
                      </h2>
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                        {day.lunar_text && <span className="rounded-full border border-[#E6DAC8] bg-white px-2 py-0.5 text-[#6E594B]">{day.lunar_text}</span>}
                        {day.solar_term && <span className="rounded-full border border-[#CFE3D6] bg-[#EEF4F0] px-2 py-0.5 text-[#3B6952] font-medium">{day.solar_term}</span>}
                        {day.festival && <span className="rounded-full border border-[#F1D0C0] bg-[#FCEEE8] px-2 py-0.5 text-[#B35B3D] font-medium">{day.festival}</span>}
                        {day.weather && <span className="inline-flex items-center gap-1 rounded-full border border-[#D3DFEC] bg-[#EEF2F7] px-2 py-0.5 text-[#3F5872]"><CloudSun className="w-3 h-3 shrink-0" aria-hidden="true" /><span>{day.weather}</span></span>}
                      </div>
                    </div>
                  </div>
                  <Link
                    to={`/characters?section=schedule&date=${encodeURIComponent(day.local_date)}`}
                    data-testid={`memoir-day-schedule-${day.local_date}`}
                    className={`inline-flex items-center gap-1 rounded-xl border border-[#E6DAC8] bg-white/90 hover:bg-[#FAF3E8] px-2.5 py-1 text-[11px] font-medium text-[#6E594B] ${RING}`}
                  >
                    <CalendarClock className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                    <span>查看日程</span>
                    <ArrowUpRight className="w-3 h-3" aria-hidden="true" />
                  </Link>
                </div>

                <div className="p-4 sm:p-5 space-y-4">
                  {day.diaries.length > 0 && (
                    <section className="space-y-2.5">
                      <h3 className="text-xs font-semibold text-[#8A5A3B] flex items-center gap-1.5"><BookOpen className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" /><span>当日角色日记</span></h3>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        {day.diaries.map((diary) => {
                          const diaryPostcardKey = `diary-${diary.id}`;
                          const diaryChar = charMap.get(diary.character_id);
                          return (
                            <article key={diary.id} className="rounded-2xl border border-[#EFE2CD] bg-[#FDF9F1] p-3.5 space-y-2 shadow-[inset_0_1px_0_rgba(255,255,255,0.8)] min-w-0">
                              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                                <span className="font-semibold text-[#2C2520]">{diary.character_name} 的日记</span>
                                <div className="flex items-center gap-1.5 shrink-0">
                                  <button
                                    type="button"
                                    data-testid={`memoir-diary-postcard-${diary.id}`}
                                    disabled={postcardBusyKey === diaryPostcardKey}
                                    onClick={() =>
                                      onExportPostcard(diaryPostcardKey, {
                                        kind: 'diary',
                                        title: `${diary.character_name} 的日记`,
                                        subtitle: day.local_date,
                                        content: diary.content,
                                        imageUrl: diaryChar?.avatar_url || diaryChar?.ref_image_url || null,
                                        dateStr: day.local_date,
                                        weekdayCn: day.weekday_cn,
                                        lunarText: day.lunar_text,
                                        solarTerm: day.solar_term,
                                        festival: day.festival,
                                        weather: day.weather,
                                        worldName,
                                      })
                                    }
                                    className={`inline-flex items-center gap-1 rounded-lg border border-[#E8D5C4] bg-white hover:bg-[#FCEEE8] px-2 py-0.5 text-[11px] font-medium text-[#B35B3D] disabled:opacity-50 cursor-pointer ${RING}`}
                                  >
                                    {postcardBusyKey === diaryPostcardKey ? (
                                      <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                                    ) : (
                                      <Stamp className="w-3 h-3" aria-hidden="true" />
                                    )}
                                    <span>明信片</span>
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => onOpenDiaryFromTimeline(diary.character_id, diary.diary_date || day.local_date)}
                                    aria-label={`日记溯源（${diary.character_name} ${day.local_date}）`}
                                    className={`inline-flex items-center gap-0.5 text-[11px] font-medium text-[#B35B3D] hover:underline rounded cursor-pointer ${RING}`}
                                  >
                                    <span>日记溯源</span>
                                    <ArrowUpRight className="w-3 h-3" aria-hidden="true" />
                                  </button>
                                </div>
                              </div>
                              <p className="text-xs sm:text-[13px] text-[#433932] leading-relaxed whitespace-pre-wrap break-words">{diary.content}</p>
                            </article>
                          );
                        })}
                      </div>
                    </section>
                  )}

                  {day.bookmarks.length > 0 && (
                    <section className="space-y-2.5">
                      <h3 className="text-xs font-semibold text-[#8A5A3B] flex items-center gap-1.5"><Quote className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" /><span>收藏金句</span></h3>
                      <ul role="list" className="space-y-2.5">
                        {day.bookmarks.map((bm) => {
                          const originRoute = roomKeyToHighlightRoute(bm.room_key, bm.message_id);
                          const busy = Boolean(unbookmarkBusy[bm.message_id]);
                          const isEditingNote = Boolean(editingNoteIds[bm.message_id]);
                          const currentDraft = noteDraftsByMsgId[bm.message_id] ?? bm.note ?? '';
                          const savingNote = Boolean(savingNoteByMsg[bm.message_id]);
                          const quotePostcardKey = `quote-${bm.message_id}`;
                          const senderChar = charMap.get(bm.sender_id);
                          return (
                            <li key={bm.id} className="rounded-2xl border border-[#EFE4D8] border-l-4 border-l-[#D48264] bg-[#FFFAF5] px-3.5 py-3 space-y-2 min-w-0">
                              <blockquote className="text-xs sm:text-[13px] text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">“{bm.content}”</blockquote>

                              {isEditingNote ? (
                                <BookmarkNoteEditor
                                  messageId={bm.message_id}
                                  inputId={`memoir-note-input-${bm.message_id}`}
                                  draft={currentDraft}
                                  saving={savingNote}
                                  placeholder="记下那一刻的心情、背景或想对她说的话…"
                                  surface="timeline"
                                  onChange={(val) => onChangeNoteDraft(bm.message_id, val)}
                                  onCancel={() => onCancelEditNote(bm.message_id)}
                                  onSave={() => onSaveNote(bm.message_id)}
                                />
                              ) : bm.note ? (
                                <p className="text-[11px] text-[#8A5A3B] bg-[#FAF0E4]/70 rounded-lg px-2.5 py-1.5 whitespace-pre-wrap break-words">
                                  手账批注：{bm.note}
                                </p>
                              ) : null}

                              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#7D7066]">
                                <span className="truncate min-w-0">—— {bm.sender_name} · {bm.room_label || bm.room_key} {bm.local_time}</span>
                                <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                                  <button
                                    type="button"
                                    data-testid={`memoir-bookmark-edit-note-${bm.message_id}`}
                                    onClick={() => onStartEditNote(bm.message_id, bm.note || '')}
                                    className={`inline-flex items-center gap-1 rounded-lg border border-[#E6DAC8] bg-white hover:bg-[#FAF7F2] px-2 py-1 text-[11px] font-medium text-[#6E594B] cursor-pointer ${RING}`}
                                  >
                                    <Pencil className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                                    <span>{bm.note ? '编辑批注' : '写批注'}</span>
                                  </button>
                                  <button
                                    type="button"
                                    data-testid={`memoir-quote-postcard-${bm.message_id}`}
                                    disabled={postcardBusyKey === quotePostcardKey}
                                    onClick={() =>
                                      onExportPostcard(quotePostcardKey, {
                                        kind: 'quote',
                                        title: bm.sender_name,
                                        subtitle: `${bm.room_label || bm.room_key} ${bm.local_time}`.trim(),
                                        content: bm.content,
                                        note: bm.note,
                                        imageUrl: senderChar?.avatar_url || null,
                                        dateStr: day.local_date,
                                        weekdayCn: day.weekday_cn,
                                        lunarText: day.lunar_text,
                                        solarTerm: day.solar_term,
                                        festival: day.festival,
                                        weather: day.weather,
                                        worldName,
                                      })
                                    }
                                    className={`inline-flex items-center gap-1 rounded-lg border border-[#E8D5C4] bg-white hover:bg-[#FCEEE8] px-2 py-1 text-[11px] font-medium text-[#B35B3D] disabled:opacity-50 cursor-pointer ${RING}`}
                                  >
                                    {postcardBusyKey === quotePostcardKey ? (
                                      <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                                    ) : (
                                      <Stamp className="w-3 h-3" aria-hidden="true" />
                                    )}
                                    <span>明信片</span>
                                  </button>
                                  {originRoute && (
                                    <Link to={originRoute} aria-label={`原对话（${bm.sender_name} ${bm.local_time}）`} className={`inline-flex items-center gap-1 rounded-lg border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] px-2 py-1 text-[11px] font-medium text-[#5A4F47] ${RING}`}><ExternalLink className="w-3 h-3" aria-hidden="true" /><span>原对话</span></Link>
                                  )}
                                  <button type="button" data-testid={`memoir-unbookmark-${bm.message_id}`} disabled={busy} aria-label={`取消收藏（${bm.sender_name} ${bm.local_time}）`} onClick={() => onUnbookmark(bm)} className={`inline-flex items-center gap-1 rounded-lg border border-[#E8E0D5] bg-white hover:border-[#F3C4C1] hover:bg-[#FDF0EF] hover:text-[#A63530] disabled:opacity-50 px-2 py-1 text-[11px] font-medium text-[#7D7066] cursor-pointer ${RING}`}>
                                    {busy ? <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" /> : <X className="w-3 h-3" aria-hidden="true" />}<span>取消收藏</span>
                                  </button>
                                </div>
                              </div>
                            </li>
                          );
                        })}
                      </ul>
                    </section>
                  )}

                  {tvList.length > 0 && (
                    <section
                      data-testid={`memoir-tv-watchlist-${day.local_date}`}
                      className="rounded-2xl border border-[#DCE5EB] bg-[#F5F8FA] p-3.5 space-y-2.5"
                    >
                      <h3 className="text-xs font-semibold text-[#3C5870] flex items-center gap-1.5">
                        <Tv className="w-3.5 h-3.5 text-[#527A9A]" aria-hidden="true" />
                        <span>一起看过的片单（{tvList.length}）</span>
                      </h3>
                      <div className="space-y-2">
                        {tvList.map((tv, idx) => (
                          <article
                            key={`${day.local_date}-tv-${idx}`}
                            className="rounded-xl border border-[#DCE5EB] bg-white/90 px-3 py-2.5 space-y-1.5 min-w-0"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                                <span className="text-xs font-bold text-[#2C2520] break-words">
                                  《{tv.title}》
                                </span>
                                {tv.source_kind && (
                                  <span className="px-2 py-0.5 rounded-full bg-[#EDF3F7] border border-[#D2DFE9] text-[10px] font-semibold text-[#3F5D75] shrink-0">
                                    {formatTvSourceKind(tv.source_kind)}
                                  </span>
                                )}
                              </div>
                              {tv.message_count > 0 && (
                                <span className="text-[11px] text-[#7D7066] tabular-nums shrink-0">
                                  同屏聊了 {tv.message_count} 句
                                </span>
                              )}
                            </div>

                            {tv.companions.length > 0 && (
                              <p className="text-[11px] text-[#5C6A75]">
                                同看居民：{tv.companions.join('、')}
                              </p>
                            )}

                            {tv.bookmarked_quotes && tv.bookmarked_quotes.length > 0 && (
                              <ul className="space-y-1 pt-1 border-t border-[#EDF2F6]">
                                {tv.bookmarked_quotes.map((q) => (
                                  <li
                                    key={q.message_id}
                                    className="text-[11px] text-[#4A413A] leading-relaxed break-words"
                                  >
                                    <span className="font-semibold text-[#3C5870]">{q.sender_name}：</span>
                                    <span>“{q.content}”</span>
                                    {q.note && (
                                      <span className="ml-1 text-[#8A5A3B]">（{q.note}）</span>
                                    )}
                                  </li>
                                ))}
                              </ul>
                            )}
                          </article>
                        ))}
                      </div>
                    </section>
                  )}

                  {(hasMedia || textOutfits.length > 0) && (
                    <section className="space-y-2.5">
                      <h3 className="text-xs font-semibold text-[#8A5A3B] flex items-center gap-1.5"><Shirt className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" /><span>当日穿搭与拍立得</span></h3>
                      {textOutfits.length > 0 && (
                        <div className="flex flex-wrap gap-2">
                          {textOutfits.map((o) => (
                            <span key={o.id} className="inline-flex items-center gap-1.5 rounded-xl border border-[#E8DFD2] bg-[#FAF7F2] px-2.5 py-1 text-[11px] text-[#5A4F47]">
                              <strong className="text-[#2C2520]">{o.character_name}</strong><span>{o.outfit_name || o.outfit_description}</span>{o.state_note && <span className="text-[#8C7F74]">· {o.state_note}</span>}
                            </span>
                          ))}
                        </div>
                      )}
                      {hasMedia && (
                        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
                          {polaroidOutfits.map((o) => {
                            const fullUrl = buildApiUrl(o.image_url!);
                            const title = `${o.character_name} · ${o.outfit_name || '今日穿搭'}`;
                            const pKey = `outfit-${o.id}`;
                            return (
                              <PolaroidTile
                                key={pKey}
                                src={fullUrl}
                                title={title}
                                subtitle={o.state_note || '穿搭'}
                                broken={Boolean(brokenImgs[fullUrl])}
                                postcardBusy={postcardBusyKey === pKey}
                                onBroken={() => onImageBroken(fullUrl)}
                                onOpen={() => onOpenLightboxBySrc(fullUrl)}
                                onExportPostcard={() =>
                                  onExportPostcard(pKey, {
                                    kind: 'photo',
                                    title,
                                    subtitle: o.state_note || '今日穿搭',
                                    content: o.outfit_description || '',
                                    imageUrl: o.image_url,
                                    dateStr: day.local_date,
                                    weekdayCn: day.weekday_cn,
                                    lunarText: day.lunar_text,
                                    solarTerm: day.solar_term,
                                    festival: day.festival,
                                    weather: day.weather,
                                    worldName,
                                  })
                                }
                              />
                            );
                          })}
                          {day.images.map((rawImg) => {
                            const img = rawImg as MemoirImageWithOrigin;
                            const fullUrl = buildApiUrl(img.asset_url);
                            const title = `${img.character_name ? `${img.character_name} · ` : ''}${IMG_KIND[img.kind] || '拍立得'}`;
                            const pKey = `img-${img.id}`;
                            return (
                              <PolaroidTile
                                key={pKey}
                                src={fullUrl}
                                title={title}
                                subtitle={img.local_time}
                                originRoute={roomKeyToHighlightRoute(img.room_key, img.message_id)}
                                originTestId={`memoir-img-origin-${img.id}`}
                                broken={Boolean(brokenImgs[fullUrl])}
                                postcardBusy={postcardBusyKey === pKey}
                                onBroken={() => onImageBroken(fullUrl)}
                                onOpen={() => onOpenLightboxBySrc(fullUrl)}
                                onExportPostcard={() =>
                                  onExportPostcard(pKey, {
                                    kind: 'photo',
                                    title,
                                    subtitle: img.local_time,
                                    content: img.prompt || '',
                                    imageUrl: img.asset_url,
                                    dateStr: day.local_date,
                                    weekdayCn: day.weekday_cn,
                                    lunarText: day.lunar_text,
                                    solarTerm: day.solar_term,
                                    festival: day.festival,
                                    weather: day.weather,
                                    worldName,
                                  })
                                }
                              />
                            );
                          })}
                        </div>
                      )}
                    </section>
                  )}

                  {day.backstage.length > 0 && (
                    <section className="rounded-2xl border border-[#EAE2D7] bg-[#FAF7F2] px-3.5 py-2.5 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h3 className="text-xs font-semibold text-[#6E594B] flex items-center gap-1.5"><Theater className="w-3.5 h-3.5 text-[#8B5FA0]" aria-hidden="true" /><span>幕后小剧场片段（{day.backstage.length} 条）</span></h3>
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={onOpenBackstageTab}
                            className={`inline-flex items-center gap-0.5 rounded-lg px-2 py-1 text-[11px] font-medium text-[#B35B3D] hover:bg-[#FCEEE8] cursor-pointer ${RING}`}
                          >
                            <span>小剧场</span>
                            <ArrowUpRight className="w-3 h-3" aria-hidden="true" />
                          </button>
                          <button type="button" aria-expanded={backstageOpen} aria-controls={backstageId} onClick={() => onToggleBackstage(day.local_date)} className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium text-[#6E594B] hover:bg-[#EFE8DC] cursor-pointer ${RING}`}>
                            <span>{backstageOpen ? '收起' : '展开全部'}</span>{backstageOpen ? <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" /> : <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />}
                          </button>
                        </div>
                      </div>
                      <div id={backstageId}>
                        {!backstageOpen ? (
                          <p className="text-xs text-[#5A4F47] line-clamp-2 leading-relaxed"><strong className="text-[#2C2520]">{day.backstage[0].sender_name}：</strong>{day.backstage[0].content}</p>
                        ) : (
                          <div className="space-y-1.5 pt-1 border-t border-[#EAE2D7]">
                            {day.backstage.map((line) => (
                              <div key={line.id} className="text-xs text-[#433932] leading-relaxed">
                                <span className="text-[10px] text-[#8C7F74] mr-1.5">[{line.local_time} · {line.room_label || line.room_key}]</span>
                                <strong className="text-[#2C2520]">{line.sender_name}：</strong><span className="whitespace-pre-wrap break-words">{line.content}</span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </section>
                  )}
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}

export function MemoirPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const systemConfig = useAppStore((s) => s.systemConfig);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const characters = useAppStore((s) => s.characters);
  const places = useAppStore((s) => s.places);
  const unreadBackstageCount = useAppStore((s) => s.unreadBackstageCount);
  const unreadDiaryCount = useAppStore((s) => s.unreadDiaryCount);
  const clearBackstageUnread = useAppStore((s) => s.clearBackstageUnread);
  const clearDiaryUnread = useAppStore((s) => s.clearDiaryUnread);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const systemTz = systemConfig?.system_timezone || 'Asia/Shanghai';
  const userBadgeName = systemConfig?.user_persona?.name?.trim() || '你';
  const activeWorldId = activeWorld?.id ?? '';
  const worldName = activeWorld?.name || '潮汐小镇';
  const worldShortName = activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';
  const memoirTitle = activeWorld && !activeWorld.is_builtin ? `${worldName}回忆录` : '潮汐回忆录';

  const enabledChars = useMemo(() => characters.filter((c) => c.enabled), [characters]);
  const charMap = useMemo(() => new Map(characters.map((c) => [c.id, c])), [characters]);
  const charNameMap = useMemo(() => new Map(characters.map((c) => [c.id, c.name])), [characters]);

  const monthInputId = useId();
  const tabIdPrefix = useId();
  const todayStr = useMemo(() => getTodayInTz(systemTz), [systemTz]);
  const currentMonth = todayStr.slice(0, 7);

  // Top-level 3-tab state + URL-synced diary character
  const [activeTab, setActiveTab] = useState<MemoirTab>(() => parseTabParam(searchParams.get('tab')) ?? 'timeline');
  const [selectedCharId, setSelectedCharId] = useState<string>(() => {
    const charParam = readUrlCharParam(searchParams);
    if (charParam && enabledChars.some((c) => c.id === charParam)) return charParam;
    return enabledChars[0]?.id ?? '';
  });

  // Timeline memoir state
  const [rangeMode, setRangeMode] = useState<RangeMode>('month');
  const [selectedMonth, setSelectedMonth] = useState<string>(currentMonth);
  const [worldScope, setWorldScope] = useState<WorldScope>('active');
  const [embedImages, setEmbedImages] = useState<boolean>(true);
  const [memoir, setMemoir] = useState<MemoirResponse | null>(null);
  const [memoirSettled, setMemoirSettled] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [unbookmarkBusy, setUnbookmarkBusy] = useState<Record<number, boolean>>({});
  const [editingNoteIds, setEditingNoteIds] = useState<Record<number, boolean>>({});
  const [noteDraftsByMsgId, setNoteDraftsByMsgId] = useState<Record<number, string>>({});
  const [savingNoteByMsg, setSavingNoteByMsg] = useState<Record<number, boolean>>({});
  const [postcardBusyKey, setPostcardBusyKey] = useState<string | null>(null);
  const [expandedBackstage, setExpandedBackstage] = useState<Record<string, boolean>>({});
  const [brokenImgs, setBrokenImgs] = useState<Record<string, boolean>>({});
  const [exportingFmt, setExportingFmt] = useState<'md' | 'html' | null>(null);
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);

  // Bookmarks tab state
  const [bookmarksList, setBookmarksList] = useState<MessageBookmarkItem[]>([]);
  const [bookmarksTotal, setBookmarksTotal] = useState(0);
  const [bookmarksHasMore, setBookmarksHasMore] = useState(false);
  const [bookmarksLoading, setBookmarksLoading] = useState(false);
  const [bookmarksLoadingMore, setBookmarksLoadingMore] = useState(false);
  const [bookmarksSettled, setBookmarksSettled] = useState(false);
  const [bookmarksError, setBookmarksError] = useState<string | null>(null);
  const [bookmarksLoadMoreError, setBookmarksLoadMoreError] = useState<string | null>(null);
  const [bookmarksSearch, setBookmarksSearch] = useState('');
  const [bookmarksCharFilter, setBookmarksCharFilter] = useState('');
  const bookmarksSearchId = useId();
  const embedImagesId = useId();

  // Backstage state
  const [backstageMessages, setBackstageMessages] = useState<TimelineMessage[]>([]);
  const [directedSceneCount, setDirectedSceneCount] = useState(0);
  const [loadingBackstage, setLoadingBackstage] = useState(false);
  const [backstageSettled, setBackstageSettled] = useState(false);
  const [ticking, setTicking] = useState(false);

  // Diary & provenance state
  const [diaryState, setDiaryState] = useState<DiaryLoadState>({ charId: '', items: [], settled: false, succeeded: false });
  const [loadingDiaries, setLoadingDiaries] = useState(false);
  const [diaryFilterMode, setDiaryFilterMode] = useState<DiaryFilterMode>('all');
  const [diaryDateLinkedExplicitly, setDiaryDateLinkedExplicitly] = useState(false);
  const [customDiaryDate, setCustomDiaryDate] = useState<string | null>(null);
  const [sourceModal, setSourceModal] = useState<DiarySourceModalData | null>(null);

  // Sequence guards & mutable refs to prevent stale async responses and redundant re-subscriptions
  const reqSeqRef = useRef({ memoir: 0, bookmarks: 0, backstage: 0, directed: 0, diary: 0, source: 0 });
  const renderCommitIdRef = useRef(0);
  renderCommitIdRef.current += 1;
  const lastDiaryEffectCommitRef = useRef(0);
  const fromTimelineDiaryJumpRef = useRef(false);
  const prevTabRef = useRef<MemoirTab>(activeTab);
  const prevSearchTabRef = useRef<MemoirTab>(activeTab);
  const backstageSucceededRef = useRef(false);
  const bookmarksSucceededRef = useRef(false);
  const noteDraftsRef = useRef<Record<number, string>>({});
  noteDraftsRef.current = noteDraftsByMsgId;
  const noteDraftRevRef = useRef<Record<number, number>>({});
  const latestRef = useRef({ activeTab, selectedCharId, customDiaryDate, memoir, diaryState });
  latestRef.current = { activeTab, selectedCharId, customDiaryDate, memoir, diaryState };
  const initialUrlChar = readUrlCharParam(searchParams);
  const urlCharGuardRef = useRef<string | null>(
    initialUrlChar && enabledChars.some((c) => c.id === initialUrlChar) ? initialUrlChar : null,
  );

  const closeSourceModal = useCallback(() => {
    reqSeqRef.current.source += 1;
    setSourceModal(null);
  }, []);

  // Sync ?tab from URL changes (browser navigation / toast deep-links)
  useEffect(() => {
    const nextTab = parseTabParam(searchParams.get('tab')) ?? 'timeline';
    const prevTab = prevSearchTabRef.current;
    prevSearchTabRef.current = nextTab;
    setActiveTab(nextTab);
    if (fromTimelineDiaryJumpRef.current) {
      fromTimelineDiaryJumpRef.current = false;
    } else if (nextTab === 'diary' && prevTab !== 'diary') {
      setCustomDiaryDate(null);
      setDiaryFilterMode('all');
      setDiaryDateLinkedExplicitly(false);
    }
  }, [searchParams]);

  // Sync ?char (or ?character_id alias) from URL and guarantee fallback to first enabled character
  useEffect(() => {
    if (enabledChars.length === 0) {
      if (selectedCharId !== '') setSelectedCharId('');
      return;
    }
    const charParam = readUrlCharParam(searchParams);
    if (!charParam) {
      urlCharGuardRef.current = null;
    } else if (charParam !== urlCharGuardRef.current && enabledChars.some((c) => c.id === charParam)) {
      urlCharGuardRef.current = charParam;
      setSelectedCharId(charParam);
      if (latestRef.current.customDiaryDate !== null) {
        setCustomDiaryDate(null);
        setDiaryFilterMode('all');
        setDiaryDateLinkedExplicitly(false);
      }
      return;
    }
    if (!selectedCharId || !enabledChars.some((c) => c.id === selectedCharId)) {
      setSelectedCharId(enabledChars[0].id);
    }
  }, [enabledChars, selectedCharId, searchParams]);

  // Automatically clear corresponding unread counter whenever viewing backstage or diary tab
  useEffect(() => {
    if (activeTab === 'backstage' && unreadBackstageCount > 0) {
      clearBackstageUnread();
    } else if (activeTab === 'diary' && unreadDiaryCount > 0) {
      clearDiaryUnread();
    }
  }, [activeTab, unreadBackstageCount, unreadDiaryCount, clearBackstageUnread, clearDiaryUnread]);

  // Reset world-scoped caches cleanly when switching worlds
  const prevWorldIdRef = useRef(activeWorldId);
  useEffect(() => {
    if (prevWorldIdRef.current === activeWorldId) return;
    prevWorldIdRef.current = activeWorldId;
    reqSeqRef.current.memoir += 1;
    reqSeqRef.current.bookmarks += 1;
    reqSeqRef.current.backstage += 1;
    reqSeqRef.current.directed += 1;
    reqSeqRef.current.diary += 1;
    setMemoir(null);
    setMemoirSettled(false);
    setLoading(false);
    setLoadError(null);
    setBookmarksList([]);
    setBookmarksTotal(0);
    setBookmarksHasMore(false);
    setBookmarksLoading(false);
    setBookmarksLoadingMore(false);
    setBookmarksSettled(false);
    setBookmarksError(null);
    setBookmarksLoadMoreError(null);
    bookmarksSucceededRef.current = false;
    setEditingNoteIds({});
    setNoteDraftsByMsgId({});
    noteDraftRevRef.current = {};
    setBackstageMessages([]);
    setDirectedSceneCount(0);
    setLoadingBackstage(false);
    setBackstageSettled(false);
    backstageSucceededRef.current = false;
    setDiaryState({ charId: '', items: [], settled: false, succeeded: false });
    setLoadingDiaries(false);
    setCustomDiaryDate(null);
    setBrokenImgs({});
    setExpandedBackstage({});
    closeSourceModal();
    setLightboxIndex(null);
  }, [activeWorldId, closeSourceModal]);

  // Data fetchers (all sequence-guarded against race conditions)
  const loadMemoir = useCallback(async (silent = false) => {
    const seq = ++reqSeqRef.current.memoir;
    if (!silent) {
      setLoading(true);
      setLoadError(null);
    }
    try {
      const res = rangeMode === 'recent30'
        ? await api.getMemoir({ days: 30, world_scope: worldScope })
        : await api.getMemoir({ month: selectedMonth, limit_days: 31, world_scope: worldScope });
      const data: MemoirResponse = {
        ...res,
        days: res.days.toSorted((a, b) => b.local_date.localeCompare(a.local_date)),
      };
      if (seq !== reqSeqRef.current.memoir) return;
      setMemoir(data);
      setLoadError(null);
      setMemoirSettled(true);
    } catch (err) {
      if (seq !== reqSeqRef.current.memoir) return;
      setMemoirSettled(true);
      if (!silent) {
        setLoadError(err instanceof Error ? err.message : `加载${memoirTitle}失败`);
        pushApiError(err, `加载${memoirTitle}失败`);
      }
    } finally {
      if (seq === reqSeqRef.current.memoir) setLoading(false);
    }
  }, [activeWorldId, memoirTitle, pushApiError, rangeMode, selectedMonth, worldScope]);

  const loadBookmarksTab = useCallback(async (silent = false) => {
    const seq = ++reqSeqRef.current.bookmarks;
    if (!silent) {
      setBookmarksLoading(true);
      setBookmarksError(null);
    }
    setBookmarksLoadingMore(false);
    setBookmarksLoadMoreError(null);
    try {
      const res = await api.getBookmarks({
        world_scope: worldScope,
        character_id: bookmarksCharFilter || undefined,
        q: bookmarksSearch.trim() || undefined,
        limit: BOOKMARKS_PAGE_SIZE,
        offset: 0,
      });
      if (seq !== reqSeqRef.current.bookmarks) return;
      bookmarksSucceededRef.current = true;
      setBookmarksList(res.items);
      setBookmarksTotal(res.total);
      setBookmarksHasMore(
        typeof res.has_more === 'boolean' ? res.has_more : res.items.length < res.total,
      );
      setBookmarksError(null);
      setBookmarksSettled(true);
    } catch (err) {
      if (seq !== reqSeqRef.current.bookmarks) return;
      setBookmarksSettled(true);
      if (!silent) {
        setBookmarksError(err instanceof Error ? err.message : '加载金句书签失败');
        pushApiError(err, '加载金句书签失败');
      }
    } finally {
      if (seq === reqSeqRef.current.bookmarks) setBookmarksLoading(false);
    }
  }, [activeWorldId, bookmarksCharFilter, bookmarksSearch, pushApiError, worldScope]);

  const handleLoadMoreBookmarks = useCallback(async () => {
    if (bookmarksLoading || bookmarksLoadingMore || !bookmarksHasMore) return;
    const reqSeq = reqSeqRef.current.bookmarks;
    const nextOffset = bookmarksList.length;
    setBookmarksLoadingMore(true);
    setBookmarksLoadMoreError(null);
    try {
      const res = await api.getBookmarks({
        world_scope: worldScope,
        character_id: bookmarksCharFilter || undefined,
        q: bookmarksSearch.trim() || undefined,
        limit: BOOKMARKS_PAGE_SIZE,
        offset: nextOffset,
      });
      if (reqSeq !== reqSeqRef.current.bookmarks) return;
      setBookmarksList((prev) => {
        const seen = new Set(prev.map((item) => item.message_id));
        const appended = res.items.filter((item) => !seen.has(item.message_id));
        return [...prev, ...appended];
      });
      setBookmarksTotal(res.total);
      const computedHasMore =
        typeof res.has_more === 'boolean'
          ? res.has_more
          : nextOffset + res.items.length < res.total;
      setBookmarksHasMore(computedHasMore && res.items.length > 0);
    } catch (err) {
      if (reqSeq !== reqSeqRef.current.bookmarks) return;
      setBookmarksLoadMoreError(err instanceof Error ? err.message : '加载更多金句失败');
      pushApiError(err, '加载更多金句失败');
    } finally {
      if (reqSeq === reqSeqRef.current.bookmarks) {
        setBookmarksLoadingMore(false);
      }
    }
  }, [
    bookmarksCharFilter,
    bookmarksHasMore,
    bookmarksList.length,
    bookmarksLoading,
    bookmarksLoadingMore,
    bookmarksSearch,
    pushApiError,
    worldScope,
  ]);

  const fetchBackstageData = useCallback(async (silent = false) => {
    const seq = ++reqSeqRef.current.backstage;
    if (!silent) setLoadingBackstage(true);
    try {
      const list = await api.getTimeline({ channel: 'backstage', limit: 50 });
      if (seq !== reqSeqRef.current.backstage) return;
      backstageSucceededRef.current = true;
      setBackstageMessages(list.filter((m) => !m.recalled_at));
      setBackstageSettled(true);
    } catch (err) {
      if (seq !== reqSeqRef.current.backstage) return;
      setBackstageSettled(true);
      if (!silent) pushApiError(err, '加载幕后小剧场失败');
    } finally {
      if (seq === reqSeqRef.current.backstage) setLoadingBackstage(false);
    }
  }, [pushApiError]);

  const fetchDirectedSceneCount = useCallback(async () => {
    const seq = ++reqSeqRef.current.directed;
    try {
      const scenes = await listDirectedScenes({ limit: 30 });
      if (seq !== reqSeqRef.current.directed) return;
      setDirectedSceneCount(scenes.length);
    } catch {
      // Background tab badge prefetch fails silently; DirectedScenesPanel surfaces visible errors when opened.
    }
  }, []);

  const fetchDiaryData = useCallback(async (charId: string, silent = false) => {
    if (!charId) return;
    const seq = ++reqSeqRef.current.diary;
    if (!silent) setLoadingDiaries(true);
    try {
      const list = await api.getMemories({ character_id: charId, tier: 'diary' });
      if (seq !== reqSeqRef.current.diary) return;
      setDiaryState({ charId, items: sortDiariesDesc(list), settled: true, succeeded: true });
    } catch (err) {
      if (seq !== reqSeqRef.current.diary) return;
      setDiaryState((prev) =>
        prev.charId === charId
          ? { ...prev, settled: true }
          : { charId, items: [], settled: true, succeeded: false },
      );
      if (!silent) pushApiError(err, '加载角色日记失败');
    } finally {
      if (seq === reqSeqRef.current.diary) setLoadingDiaries(false);
    }
  }, [pushApiError]);

  // Initial & reactive data loads (prefetch background tabs silently for crisp badges & flicker-free switching)
  useEffect(() => {
    void loadMemoir(latestRef.current.activeTab !== 'timeline');
  }, [loadMemoir]);

  useEffect(() => {
    void loadBookmarksTab(latestRef.current.activeTab !== 'bookmarks');
  }, [loadBookmarksTab]);

  useEffect(() => {
    void fetchBackstageData(latestRef.current.activeTab !== 'backstage');
  }, [fetchBackstageData, activeWorldId]);

  useEffect(() => {
    if (latestRef.current.activeTab === 'backstage') return;
    void fetchDirectedSceneCount();
  }, [fetchDirectedSceneCount, activeWorldId]);

  useEffect(() => {
    closeSourceModal();
    if (!selectedCharId) return;
    lastDiaryEffectCommitRef.current = renderCommitIdRef.current;
    void fetchDiaryData(selectedCharId, latestRef.current.activeTab !== 'diary');
  }, [selectedCharId, activeWorldId, fetchDiaryData, closeSourceModal]);

  // Refresh cleanly when switching between tabs
  useEffect(() => {
    const prev = prevTabRef.current;
    prevTabRef.current = activeTab;
    if (prev === activeTab) return;
    if (activeTab !== 'diary') closeSourceModal();
    if (activeTab === 'timeline') {
      void loadMemoir(latestRef.current.memoir !== null);
    } else if (activeTab === 'bookmarks') {
      void loadBookmarksTab(bookmarksSucceededRef.current);
    } else if (activeTab === 'backstage') {
      void fetchBackstageData(backstageSucceededRef.current);
    } else if (activeTab === 'diary' && selectedCharId && lastDiaryEffectCommitRef.current !== renderCommitIdRef.current) {
      const curDiary = latestRef.current.diaryState;
      const alreadyLoaded = curDiary.charId === selectedCharId && curDiary.succeeded;
      void fetchDiaryData(selectedCharId, alreadyLoaded);
    }
  }, [activeTab, selectedCharId, closeSourceModal, loadMemoir, loadBookmarksTab, fetchBackstageData, fetchDiaryData]);

  // Real-time WebSocket sync for backstage, directed scenes & diary creation inside MemoirPage
  useEffect(() => {
    let directedDebounceTimer: number | null = null;
    const scheduleDirectedCountFetch = () => {
      if (directedDebounceTimer !== null) {
        window.clearTimeout(directedDebounceTimer);
      }
      directedDebounceTimer = window.setTimeout(() => {
        directedDebounceTimer = null;
        if (latestRef.current.activeTab !== 'backstage') {
          void fetchDirectedSceneCount();
        }
      }, 250);
    };

    const unsubEvents = townWs.subscribeTypes(
      ['backstage.created', 'backstage.directed.updated', 'diary.created', 'memory.updated'],
      (msg) => {
        if (msg.type === 'backstage.created') {
          void fetchBackstageData(true);
          if (latestRef.current.activeTab === 'backstage') clearBackstageUnread();
          else if (latestRef.current.activeTab === 'timeline') void loadMemoir(true);
          return;
        }

        if (msg.type === 'backstage.directed.updated') {
          if (latestRef.current.activeTab !== 'backstage') {
            scheduleDirectedCountFetch();
          }
          return;
        }

        const targetCharId = typeof msg.character_id === 'string' ? msg.character_id.trim() : '';
        const activeChar = latestRef.current.selectedCharId;
        const affectsChar = !targetCharId || targetCharId === activeChar;
        if (affectsChar && activeChar) {
          void fetchDiaryData(activeChar, true);
        }
        if (msg.type === 'diary.created') {
          if (latestRef.current.activeTab === 'diary') clearDiaryUnread();
          else if (latestRef.current.activeTab === 'timeline') void loadMemoir(true);
        }
      },
    );

    const unsubReconnect = townWs.onReconnect(() => {
      if (latestRef.current.activeTab !== 'backstage') {
        void fetchDirectedSceneCount();
      }
    });

    return () => {
      unsubEvents();
      unsubReconnect();
      if (directedDebounceTimer !== null) {
        window.clearTimeout(directedDebounceTimer);
      }
    };
  }, [
    fetchBackstageData,
    fetchDirectedSceneCount,
    fetchDiaryData,
    loadMemoir,
    clearBackstageUnread,
    clearDiaryUnread,
  ]);

  // URL-synced navigation handlers
  const handleTabChange = useCallback((nextTab: MemoirTab) => {
    setActiveTab(nextTab);
    if (nextTab === 'backstage') {
      clearBackstageUnread();
    } else if (nextTab === 'diary') {
      clearDiaryUnread();
      if (customDiaryDate !== null) {
        setCustomDiaryDate(null);
        setDiaryFilterMode('all');
        setDiaryDateLinkedExplicitly(false);
      }
    }
    setSearchParams((prev) => {
      const next = new URLSearchParams(prev);
      if (nextTab === 'timeline') next.delete('tab');
      else next.set('tab', nextTab);
      return next;
    }, { replace: true });
  }, [clearBackstageUnread, clearDiaryUnread, customDiaryDate, setSearchParams]);

  const handleSelectChar = useCallback((charId: string) => {
    if (!charId) return;
    urlCharGuardRef.current = charId;
    setSelectedCharId(charId);
    if (customDiaryDate !== null) {
      setCustomDiaryDate(null);
      setDiaryFilterMode('all');
      setDiaryDateLinkedExplicitly(false);
    }
    setSearchParams((prev) => {
      if (prev.get('char') === charId && !prev.has('character_id')) return prev;
      const next = new URLSearchParams(prev);
      next.delete('character_id');
      next.set('char', charId);
      return next;
    }, { replace: true });
  }, [customDiaryDate, setSearchParams]);

  const handleOpenDiaryFromTimeline = useCallback((characterId: string, diaryDate: string) => {
    const isEnabledTarget = enabledChars.some((c) => c.id === characterId);
    if (isEnabledTarget) {
      urlCharGuardRef.current = characterId;
      setSelectedCharId(characterId);
    } else if (characterId) {
      pushToast({ type: 'info', message: '该角色当前未启用，已为你切至日记页' });
    }
    const targetDate = isValidIsoDate(diaryDate) ? diaryDate : todayStr;
    fromTimelineDiaryJumpRef.current = true;
    setCustomDiaryDate(targetDate === todayStr ? null : targetDate);
    setDiaryFilterMode('date');
    setDiaryDateLinkedExplicitly(false);
    setActiveTab('diary');
    clearDiaryUnread();
    setSearchParams((prev) => {
      const next = new URLSearchParams(prev);
      next.delete('character_id');
      next.set('tab', 'diary');
      if (isEnabledTarget) next.set('char', characterId);
      return next;
    }, { replace: true });
    scrollPageToTop();
  }, [clearDiaryUnread, enabledChars, pushToast, setSearchParams, todayStr]);

  const handleChangeDiaryFilterMode = useCallback((mode: DiaryFilterMode) => {
    setDiaryFilterMode(mode);
    setDiaryDateLinkedExplicitly(true);
    if (mode === 'all') setCustomDiaryDate(null);
  }, []);

  // Room label lookup shared by BackstageTabView
  const resolveLocationLabel = useCallback((roomId?: string | null, placeName?: string | null, roomName?: string | null): string => {
    if (placeName && roomName) return `${placeName} · ${roomName}`;
    if (roomId) {
      const meta = findRoomMeta(places, roomId);
      if (meta) return `${meta.place.name} · ${meta.room.name}`;
    }
    return roomName || placeName || roomId || '未指定地点';
  }, [places]);

  // Action handlers
  const handleTriggerTick = async () => {
    if (ticking) return;
    setTicking(true);
    try {
      const res = await api.triggerBackgroundTick();
      pushToast({ type: 'success', message: formatTickSummary(res) });
      const tasks: Array<Promise<unknown>> = [
        refreshWorld({ immediate: true }),
        fetchBackstageData(true),
        loadMemoir(true),
      ];
      if (latestRef.current.selectedCharId) tasks.push(fetchDiaryData(latestRef.current.selectedCharId, true));
      await Promise.all(tasks);
    } catch (err) {
      pushApiError(err, '触发后台生活 Tick 失败');
    } finally {
      setTicking(false);
    }
  };

  const handleOpenDiarySource = async (msgId: number, diary: MemoryItem) => {
    const seq = ++reqSeqRef.current.source;
    const localHit = backstageMessages.find((m) => m.id === msgId) ?? null;
    if (localHit) {
      setSourceModal({ msgId, diary, loading: false, message: localHit, notFound: false });
      return;
    }
    setSourceModal({ msgId, diary, loading: true, message: null, notFound: false });
    try {
      let found: TimelineMessage | null = null;
      let beforeSeq: number | undefined;
      const targetCharId = diary.character_id || selectedCharId;
      for (let page = 0; page < 3 && !found; page += 1) {
        const batch = await api.getTimeline({ character_id: targetCharId || undefined, before_seq: beforeSeq, limit: 200 });
        if (seq !== reqSeqRef.current.source) return;
        found = batch.find((m) => m.id === msgId) ?? null;
        if (found || batch.length < 200) break;
        const minSeq = batch.reduce((min, item) => (item.seq > 0 && item.seq < min ? item.seq : min), Number.POSITIVE_INFINITY);
        if (!Number.isFinite(minSeq) || minSeq <= 1) break;
        beforeSeq = minSeq;
      }
      if (seq !== reqSeqRef.current.source) return;
      setSourceModal({ msgId, diary, loading: false, message: found, notFound: !found });
    } catch {
      if (seq !== reqSeqRef.current.source) return;
      setSourceModal({ msgId, diary, loading: false, message: null, notFound: true });
    }
  };

  const handleDownloadExport = async (fmt: 'md' | 'html') => {
    if (exportingFmt) return;
    setExportingFmt(fmt);
    try {
      const { blob, filename } = await api.downloadMemoirExport({
        ...(rangeMode === 'recent30' ? { days: 30 } : { month: selectedMonth }),
        format: fmt,
        ...(fmt === 'html' ? { embed_images: embedImages } : {}),
        world_scope: worldScope,
      });
      triggerBlobDownload(blob, filename);
      const rangeDesc = rangeMode === 'recent30' ? '最近 30 天' : selectedMonth;
      pushToast({
        type: 'success',
        message:
          fmt === 'html' && embedImages
            ? `已导出 ${rangeDesc} 离线含图手账（${filename}）`
            : `已导出 ${rangeDesc} 回忆录（${filename}）`,
      });
    } catch (err) {
      pushApiError(err, '导出回忆录失败');
    } finally {
      setExportingFmt(null);
    }
  };

  const handleStartEditNote = (messageId: number, currentNote: string) => {
    setEditingNoteIds((prev) => (prev[messageId] ? prev : { ...prev, [messageId]: true }));
    setNoteDraftsByMsgId((prev) =>
      messageId in prev ? prev : { ...prev, [messageId]: currentNote },
    );
  };

  const handleChangeNoteDraft = (messageId: number, val: string) => {
    noteDraftRevRef.current[messageId] = (noteDraftRevRef.current[messageId] ?? 0) + 1;
    setNoteDraftsByMsgId((prev) => ({ ...prev, [messageId]: val }));
  };

  const handleCancelEditNote = (messageId: number) => {
    if (savingNoteByMsg[messageId]) return;
    setEditingNoteIds((prev) => {
      if (!prev[messageId]) return prev;
      const next = { ...prev };
      delete next[messageId];
      return next;
    });
    setNoteDraftsByMsgId((prev) => {
      if (!(messageId in prev)) return prev;
      const next = { ...prev };
      delete next[messageId];
      return next;
    });
  };

  const handleSaveNote = async (messageId: number) => {
    if (savingNoteByMsg[messageId]) return;
    // Preserve verbatim user input (never silently .trim() away spaces/newlines)
    const rawNote = noteDraftsRef.current[messageId] ?? '';
    if (countNoteChars(rawNote) > BOOKMARK_NOTE_MAX_CHARS) {
      pushToast({
        type: 'error',
        code: 'VALIDATION_ERROR',
        message: `手账批注不能超过 ${BOOKMARK_NOTE_MAX_CHARS} 字`,
      });
      return;
    }
    const saveRev = noteDraftRevRef.current[messageId] ?? 0;
    setSavingNoteByMsg((p) => ({ ...p, [messageId]: true }));
    try {
      await api.bookmarkMessage(messageId, rawNote);
      setMemoir((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          tv_watchlist: syncTvWatchlistQuoteNote(prev.tv_watchlist, messageId, rawNote),
          days: prev.days.map((d) => ({
            ...d,
            bookmarks: d.bookmarks.map((b) =>
              b.message_id === messageId ? { ...b, note: rawNote } : b,
            ),
            tv_watchlist: syncTvWatchlistQuoteNote(d.tv_watchlist, messageId, rawNote),
          })),
        };
      });
      setBookmarksList((prev) =>
        prev.map((b) => (b.message_id === messageId ? { ...b, note: rawNote } : b)),
      );
      if ((noteDraftRevRef.current[messageId] ?? 0) === saveRev) {
        setEditingNoteIds((prev) => {
          if (!prev[messageId]) return prev;
          const next = { ...prev };
          delete next[messageId];
          return next;
        });
        setNoteDraftsByMsgId((prev) => {
          if (!(messageId in prev)) return prev;
          const next = { ...prev };
          delete next[messageId];
          return next;
        });
      }
      pushToast({
        type: 'success',
        message: rawNote.trim() ? '已保存手账批注' : '已清空手账批注',
      });
    } catch (err) {
      pushApiError(err, '保存手账批注失败');
    } finally {
      setSavingNoteByMsg((p) => {
        const next = { ...p };
        delete next[messageId];
        return next;
      });
    }
  };

  const handleExportPostcard = async (key: string, input: PolaroidPostcardInput) => {
    if (postcardBusyKey) return;
    setPostcardBusyKey(key);
    try {
      const filename = await downloadPolaroidPostcard(input);
      pushToast({ type: 'success', message: `已导出拍立得明信片（${filename}）` });
    } catch (err) {
      pushApiError(err, '生成拍立得明信片失败');
    } finally {
      setPostcardBusyKey((cur) => (cur === key ? null : cur));
    }
  };

  const handleUnbookmark = async (messageId: number) => {
    if (unbookmarkBusy[messageId]) return;
    setUnbookmarkBusy((p) => ({ ...p, [messageId]: true }));
    try {
      await api.unbookmarkMessage(messageId);
      setEditingNoteIds((prev) => {
        if (!prev[messageId]) return prev;
        const next = { ...prev };
        delete next[messageId];
        return next;
      });
      setNoteDraftsByMsgId((prev) => {
        if (!(messageId in prev)) return prev;
        const next = { ...prev };
        delete next[messageId];
        return next;
      });
      setMemoir((prev) => {
        if (!prev) return prev;
        const nextDays = prev.days
          .map((d) => ({
            ...d,
            bookmarks: d.bookmarks.filter((b) => b.message_id !== messageId),
            tv_watchlist: removeTvWatchlistQuote(d.tv_watchlist, messageId),
          }))
          .filter(
            (d) =>
              d.diaries.length +
                d.bookmarks.length +
                d.outfits.length +
                d.images.length +
                d.backstage.length +
                (d.tv_watchlist?.length ?? 0) >
              0,
          );
        return {
          ...prev,
          tv_watchlist: removeTvWatchlistQuote(prev.tv_watchlist, messageId),
          days: nextDays,
          total_days: nextDays.length,
          summary: sumMemoirDays(nextDays),
        };
      });
      setBookmarksList((prev) => prev.filter((b) => b.message_id !== messageId));
      setBookmarksTotal((prev) => Math.max(0, prev - 1));
      pushToast({ type: 'success', message: '已取消收藏该金句' });
    } catch (err) { pushApiError(err, '取消收藏失败'); } finally {
      setUnbookmarkBusy((p) => { const next = { ...p }; delete next[messageId]; return next; });
    }
  };

  // Derived view models
  const days = memoir?.days ?? [];
  const summary = memoir?.summary;
  const memoirLightboxItems = useMemo<ImageLightboxItem[]>(() => {
    const out: ImageLightboxItem[] = [];
    for (const day of days) {
      for (const o of day.outfits) {
        if (!o.image_url) continue;
        const fullUrl = buildApiUrl(o.image_url);
        const title = `${o.character_name} · ${o.outfit_name || '今日穿搭'}`;
        out.push({ src: fullUrl, alt: title, caption: o.outfit_description || title });
      }
      for (const rawImg of day.images) {
        const img = rawImg as MemoirImageWithOrigin;
        const fullUrl = buildApiUrl(img.asset_url);
        const title = `${img.character_name ? `${img.character_name} · ` : ''}${IMG_KIND[img.kind] || '拍立得'}`;
        out.push({ src: fullUrl, alt: title, caption: img.prompt || title });
      }
    }
    return out;
  }, [days]);

  const handleOpenLightboxBySrc = useCallback(
    (src: string) => {
      const idx = memoirLightboxItems.findIndex((item) => item.src === src);
      setLightboxIndex(idx >= 0 ? idx : 0);
    },
    [memoirLightboxItems],
  );

  const activeLightboxItem =
    lightboxIndex !== null && lightboxIndex >= 0 && lightboxIndex < memoirLightboxItems.length
      ? memoirLightboxItems[lightboxIndex]
      : null;

  const selectedChar = useMemo(() => enabledChars.find((c) => c.id === selectedCharId) ?? null, [enabledChars, selectedCharId]);
  const backstageSceneCount = useMemo(() => groupBackstageMessages(backstageMessages).length, [backstageMessages]);
  const totalBackstageTabCount = backstageSceneCount + directedSceneCount;
  const currentDiaries = diaryState.charId === selectedCharId ? diaryState.items : [];
  const isDiaryLoading = loadingDiaries || (Boolean(selectedCharId) && (diaryState.charId !== selectedCharId || !diaryState.settled));
  const diarySelectedDate = customDiaryDate ?? todayStr;

  const memoirTabs = [
    {
      key: 'timeline' as const,
      id: `${tabIdPrefix}-tab-timeline`,
      label: '时光手账',
      testId: 'memoir-tab-timeline',
      icon: BookHeart,
      activeIconCls: 'text-[#C86D4E]',
      badgeCount: days.length,
      activeBadgeCls: 'bg-[#FCEEE8] text-[#B35B3D]',
      unreadCount: 0,
      unreadTestId: undefined,
      unreadAriaNoun: '',
    },
    {
      key: 'bookmarks' as const,
      id: `${tabIdPrefix}-tab-bookmarks`,
      label: '金句书签',
      testId: 'memoir-tab-bookmarks',
      icon: Quote,
      activeIconCls: 'text-[#C86D4E]',
      badgeCount: bookmarksTotal,
      activeBadgeCls: 'bg-[#FCEEE8] text-[#B35B3D]',
      unreadCount: 0,
      unreadTestId: undefined,
      unreadAriaNoun: '',
    },
    {
      key: 'backstage' as const,
      id: `${tabIdPrefix}-tab-backstage`,
      label: '小剧场',
      testId: 'memoir-tab-backstage',
      icon: Theater,
      activeIconCls: 'text-[#C86D4E]',
      badgeCount: totalBackstageTabCount,
      activeBadgeCls: 'bg-[#FCEEE8] text-[#B35B3D]',
      unreadCount: unreadBackstageCount,
      unreadTestId: 'memoir-tab-backstage-unread',
      unreadAriaNoun: '条未读小剧场',
    },
    {
      key: 'diary' as const,
      id: `${tabIdPrefix}-tab-diary`,
      label: '日记',
      testId: 'memoir-tab-diary',
      icon: BookOpen,
      activeIconCls: 'text-[#5E836D]',
      badgeCount: currentDiaries.length,
      activeBadgeCls: 'bg-[#ECF4EE] text-[#355A44]',
      unreadCount: unreadDiaryCount,
      unreadTestId: 'memoir-tab-diary-unread',
      unreadAriaNoun: '篇未读日记',
    },
  ];
  const panelId = `${tabIdPrefix}-panel`;
  const activeTabLabelId = memoirTabs.find((t) => t.key === activeTab)?.id ?? `${tabIdPrefix}-tab-timeline`;

  return (
    <div data-testid="memoir-page" className="max-w-5xl mx-auto w-full px-3.5 sm:px-6 py-4 sm:py-6 space-y-4 sm:space-y-5">
      <header className="rounded-3xl border border-[#E8DFD2] bg-gradient-to-br from-[#FFFDFA] via-[#FDF7EE] to-[#FAF0E4] p-4 sm:p-5 shadow-[0_3px_18px_rgba(44,37,32,0.04)] space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 space-y-1">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-[#2C2520] flex items-center gap-2">
              <BookHeart className="w-5 h-5 text-[#C86D4E] shrink-0" aria-hidden="true" /><span>{memoirTitle}</span>
            </h1>
            <p className="text-xs text-[#7D7066]">汇聚{worldShortName}的时光手账、幕后小剧场与角色私密日记</p>
          </div>
          {activeTab === 'timeline' && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                data-testid="memoir-export-md"
                disabled={exportingFmt !== null}
                onClick={() => void handleDownloadExport('md')}
                className={`inline-flex items-center gap-1.5 rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] disabled:opacity-55 px-3 py-1.5 text-xs font-medium text-[#5A4F47] transition-colors cursor-pointer ${RING}`}
              >
                {exportingFmt === 'md' ? <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" /> : <Download className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />}<span>导出 Markdown</span>
              </button>
              <button
                type="button"
                data-testid="memoir-export-html"
                disabled={exportingFmt !== null}
                onClick={() => void handleDownloadExport('html')}
                className={`inline-flex items-center gap-1.5 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] disabled:opacity-55 px-3 py-1.5 text-xs font-medium text-[#B35B3D] transition-colors cursor-pointer ${RING}`}
              >
                {exportingFmt === 'html' ? <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" /> : <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />}<span>导出手账 HTML</span>
              </button>
              <label
                htmlFor={embedImagesId}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#EAE0D0] bg-white/85 px-2.5 py-1.5 text-[11px] font-medium text-[#6E594B] cursor-pointer select-none"
              >
                <input
                  id={embedImagesId}
                  type="checkbox"
                  data-testid="memoir-embed-images-checkbox"
                  checked={embedImages}
                  onChange={(e) => setEmbedImages(e.target.checked)}
                  className={`w-3.5 h-3.5 accent-[#C86D4E] cursor-pointer ${RING}`}
                />
                <span>离线内嵌照片</span>
              </label>
            </div>
          )}
        </div>

        {/* 3-Tab Segmented Bar (时光手账 · 小剧场 · 日记) */}
        <div className="pt-2 border-t border-[#EFE5D7] min-w-0">
          <div
            role="tablist"
            aria-label={`${memoirTitle}视图切换`}
            onKeyDown={handleTabListKeyDown}
            {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
            className="inline-flex flex-nowrap overflow-x-auto no-scrollbar tide-tab-scroll max-w-full items-center gap-1"
          >
            {memoirTabs.map((tab) => {
              const Icon = tab.icon;
              const selected = activeTab === tab.key;
              const unreadText = tab.unreadCount > 99 ? '99+' : `+${tab.unreadCount}`;
              return (
                <button
                  key={tab.key}
                  id={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  aria-controls={panelId}
                  tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : selected ? 0 : -1}
                  data-testid={tab.testId}
                  onClick={() => handleTabChange(tab.key)}
                  onFocus={(e) => scrollTabIntoView(e.currentTarget)}
                  {...(selected ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
                  className={`tide-tab shrink-0 whitespace-nowrap min-h-9 inline-flex items-center gap-1 sm:gap-1.5 px-2.5 sm:px-3.5 py-1.5 rounded-xl text-xs sm:text-[13px] font-semibold motion-safe:transition-colors cursor-pointer ${RING} ${
                    selected
                      ? 'bg-white/85 text-[#2C2520] shadow-[0_1px_3px_rgba(44,37,32,0.05)]'
                      : 'text-[#73665C] hover:text-[#2C2520] hover:bg-[#EFE9DF]/65'
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 shrink-0 ${selected ? tab.activeIconCls : 'opacity-75'}`} aria-hidden="true" />
                  <span>{tab.label}</span>
                  {tab.badgeCount > 0 && (
                    <span
                      aria-hidden="true"
                      className={`inline-flex items-center justify-center min-w-4 h-4 px-1.5 rounded-full text-[10px] font-semibold tabular-nums leading-none ${
                        selected ? tab.activeBadgeCls : 'bg-[#EFE9DF] text-[#7A6C61]'
                      }`}
                    >
                      {tab.badgeCount}
                    </span>
                  )}
                  {tab.unreadCount > 0 && (
                    <>
                      <span
                        data-testid={tab.unreadTestId}
                        aria-hidden="true"
                        title={`${tab.unreadCount} ${tab.unreadAriaNoun}`}
                        className="inline-flex items-center justify-center min-w-[18px] h-[18px] px-1.5 rounded-full border border-transparent bg-[#D93829] text-white text-[10px] font-bold tabular-nums leading-none shadow-xs"
                      >
                        {unreadText}
                      </span>
                      <span className="visually-hidden">
                        ，{tab.unreadCount} {tab.unreadAriaNoun}
                      </span>
                    </>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Timeline-only Filter & Summary Strip */}
        {activeTab === 'timeline' && (
          <div className="flex flex-wrap items-center justify-between gap-2.5 pt-2.5 border-t border-[#EFE5D7]">
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor={monthInputId} className="inline-flex items-center gap-1 text-xs font-medium text-[#6E594B]"><Calendar className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" /><span>月份</span></label>
              <input id={monthInputId} name="month" type="month" data-testid="memoir-month-input" value={selectedMonth} onChange={(e) => { const v = e.target.value.trim(); if (!v) return; setSelectedMonth(v); setRangeMode('month'); }} className={`rounded-xl border border-[#DDD3C5] bg-white px-2.5 py-1.5 text-base sm:text-xs font-medium text-[#2C2520] focus:border-[#C86D4E] ${RING}`} />
              <button type="button" data-testid="memoir-recent30-btn" aria-pressed={rangeMode === 'recent30'} onClick={() => setRangeMode((m) => (m === 'recent30' ? 'month' : 'recent30'))} className={`${PILL} ${rangeMode === 'recent30' ? 'border-[#C86D4E] bg-[#C86D4E] text-white shadow-xs' : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'}`}><Sparkles className="w-3.5 h-3.5" aria-hidden="true" /><span>最近 30 天</span></button>
              <div
                role="group"
                aria-label="世界范围筛选"
                className="inline-flex items-center rounded-full border border-[#DDD3C5] bg-white p-0.5 text-[11px]"
              >
                <button
                  type="button"
                  data-testid="memoir-world-scope-active"
                  aria-pressed={worldScope === 'active'}
                  onClick={() => setWorldScope('active')}
                  className={`px-2.5 py-1 rounded-full font-medium cursor-pointer transition-colors ${RING} ${
                    worldScope === 'active'
                      ? 'bg-[#FCEEE8] text-[#B35B3D]'
                      : 'text-[#6E594B] hover:text-[#2C2520]'
                  }`}
                >
                  当前世界
                </button>
                <button
                  type="button"
                  data-testid="memoir-world-scope-all"
                  aria-pressed={worldScope === 'all'}
                  onClick={() => setWorldScope('all')}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full font-medium cursor-pointer transition-colors ${RING} ${
                    worldScope === 'all'
                      ? 'bg-[#FCEEE8] text-[#B35B3D]'
                      : 'text-[#6E594B] hover:text-[#2C2520]'
                  }`}
                >
                  <Globe className="w-3 h-3" aria-hidden="true" />
                  <span>全部世界</span>
                </button>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#7D7066]">
              {summary && days.length > 0 && (
                <span data-testid="memoir-summary" className="inline-flex flex-wrap items-center gap-x-2 gap-y-0.5 rounded-full border border-[#E8D5C4] bg-white/80 px-3 py-1 font-medium text-[#6E594B]">
                  <span>共 {days.length} 天</span>
                  {summary.diaries > 0 && <span>日记 {summary.diaries}</span>}
                  {summary.bookmarks > 0 && <span>金句 {summary.bookmarks}</span>}
                  {summary.outfits > 0 && <span>穿搭 {summary.outfits}</span>}
                  {summary.images > 0 && <span>拍立得 {summary.images}</span>}
                  {summary.backstage > 0 && <span>小剧场 {summary.backstage}</span>}
                </span>
              )}
              <button type="button" disabled={loading} onClick={() => void loadMemoir(false)} aria-label="刷新回忆录" className={`inline-flex items-center gap-1 rounded-xl border border-[#E8E0D5] bg-white hover:bg-[#FAF7F2] disabled:opacity-50 px-2.5 py-1.5 text-xs font-medium text-[#5A4F47] cursor-pointer ${RING}`}><RefreshCw className={`w-3.5 h-3.5 ${loading ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" /><span>刷新</span></button>
            </div>
          </div>
        )}

        {/* Bookmarks Tab Filter Strip */}
        {activeTab === 'bookmarks' && (
          <div className="flex flex-wrap items-center justify-between gap-2.5 pt-2.5 border-t border-[#EFE5D7]">
            <div className="flex flex-wrap items-center gap-2 flex-1 min-w-0">
              <div className="relative flex-1 min-w-[180px] max-w-xs">
                <label htmlFor={bookmarksSearchId} className="visually-hidden">搜索金句内容或批注</label>
                <Search className="w-3.5 h-3.5 text-[#9C8F84] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
                <input
                  id={bookmarksSearchId}
                  type="search"
                  data-testid="memoir-bookmarks-search-input"
                  value={bookmarksSearch}
                  onChange={(e) => setBookmarksSearch(e.target.value)}
                  placeholder="搜索金句或手账批注…"
                  className={`w-full rounded-xl border border-[#DDD3C5] bg-white pl-8 pr-3 py-1.5 text-base sm:text-xs text-[#2C2520] placeholder:text-[#A3968A] ${RING}`}
                />
              </div>
              <select
                aria-label="按角色筛选金句"
                value={bookmarksCharFilter}
                onChange={(e) => setBookmarksCharFilter(e.target.value)}
                className={`rounded-xl border border-[#DDD3C5] bg-white px-2.5 py-1.5 text-base sm:text-xs text-[#2C2520] ${RING}`}
              >
                <option value="">全部居民</option>
                {characters.map((c) => (
                  <option key={c.id} value={c.id}>{c.name}</option>
                ))}
              </select>
              <div
                role="group"
                aria-label="金句世界范围筛选"
                className="inline-flex items-center rounded-full border border-[#DDD3C5] bg-white p-0.5 text-[11px]"
              >
                <button
                  type="button"
                  aria-pressed={worldScope === 'active'}
                  onClick={() => setWorldScope('active')}
                  className={`px-2.5 py-1 rounded-full font-medium cursor-pointer transition-colors ${RING} ${
                    worldScope === 'active'
                      ? 'bg-[#FCEEE8] text-[#B35B3D]'
                      : 'text-[#6E594B] hover:text-[#2C2520]'
                  }`}
                >
                  当前世界
                </button>
                <button
                  type="button"
                  aria-pressed={worldScope === 'all'}
                  onClick={() => setWorldScope('all')}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full font-medium cursor-pointer transition-colors ${RING} ${
                    worldScope === 'all'
                      ? 'bg-[#FCEEE8] text-[#B35B3D]'
                      : 'text-[#6E594B] hover:text-[#2C2520]'
                  }`}
                >
                  <Globe className="w-3 h-3" aria-hidden="true" />
                  <span>全部世界</span>
                </button>
              </div>
            </div>
            <button
              type="button"
              disabled={bookmarksLoading}
              onClick={() => void loadBookmarksTab(false)}
              className={`inline-flex items-center gap-1 rounded-xl border border-[#E8E0D5] bg-white hover:bg-[#FAF7F2] disabled:opacity-50 px-2.5 py-1.5 text-xs font-medium text-[#5A4F47] cursor-pointer ${RING}`}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${bookmarksLoading ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
              <span>刷新</span>
            </button>
          </div>
        )}
      </header>

      <div id={panelId} role="tabpanel" aria-labelledby={activeTabLabelId} className="min-w-0">
        {activeTab === 'timeline' && (
          <MemoirTimelinePanel
            memoirTitle={memoirTitle}
            worldName={worldName}
            worldShortName={worldShortName}
            rangeMode={rangeMode}
            selectedMonth={selectedMonth}
            memoir={memoir}
            days={days}
            charMap={charMap}
            loading={loading}
            memoirSettled={memoirSettled}
            loadError={loadError}
            unbookmarkBusy={unbookmarkBusy}
            editingNoteIds={editingNoteIds}
            noteDraftsByMsgId={noteDraftsByMsgId}
            savingNoteByMsg={savingNoteByMsg}
            postcardBusyKey={postcardBusyKey}
            expandedBackstage={expandedBackstage}
            brokenImgs={brokenImgs}
            onRetry={() => void loadMemoir(false)}
            onUnbookmark={(bm) => void handleUnbookmark(bm.message_id)}
            onStartEditNote={handleStartEditNote}
            onChangeNoteDraft={handleChangeNoteDraft}
            onCancelEditNote={handleCancelEditNote}
            onSaveNote={(msgId) => void handleSaveNote(msgId)}
            onExportPostcard={(key, input) => void handleExportPostcard(key, input)}
            onToggleBackstage={(localDate) => setExpandedBackstage((p) => ({ ...p, [localDate]: !p[localDate] }))}
            onOpenDiaryFromTimeline={handleOpenDiaryFromTimeline}
            onOpenBackstageTab={() => { handleTabChange('backstage'); scrollPageToTop(); }}
            onImageBroken={(fullUrl) => setBrokenImgs((p) => ({ ...p, [fullUrl]: true }))}
            onOpenLightboxBySrc={handleOpenLightboxBySrc}
          />
        )}

        {activeTab === 'bookmarks' && (
          <section data-testid="memoir-bookmarks-panel" className="space-y-3 min-w-0">
            {bookmarksError && (
              <div
                role="alert"
                data-testid="memoir-bookmarks-error"
                className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#F3C4C1] bg-[#FDF0EF] px-4 py-3 text-xs text-[#9E2F2A]"
              >
                <span className="min-w-0 break-words">加载金句书签失败：{bookmarksError}</span>
                <button
                  type="button"
                  data-testid="memoir-bookmarks-retry"
                  disabled={bookmarksLoading}
                  onClick={() => void loadBookmarksTab(false)}
                  className={`rounded-lg border border-[#EBC4B5] bg-white px-3 py-1 font-medium hover:bg-[#FDF5F4] disabled:opacity-50 cursor-pointer ${RING}`}
                >
                  重试
                </button>
              </div>
            )}

            {bookmarksLoading && !bookmarksSettled ? (
              <div className="rounded-3xl border border-[#E8E0D5] bg-[#FFFDFA] py-14 flex items-center justify-center text-sm text-[#7D7066]">
                <Loader2 className="w-4 h-4 mr-2 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                <span>正在翻阅珍藏金句…</span>
              </div>
            ) : bookmarksList.length === 0 ? (
              !bookmarksError && (
                <div className="rounded-3xl border border-dashed border-[#DFD3C3] bg-[#FFFDFA] py-14 px-6 text-center space-y-2.5">
                  <Quote className="w-7 h-7 text-[#C86D4E] mx-auto" aria-hidden="true" />
                  <p className="text-sm font-semibold text-[#2C2520]">还没有符合条件的金句书签</p>
                  <p className="text-xs text-[#7D7066]">在任意聊天消息上点击「收藏」，即可收录并写下你的手账批注。</p>
                </div>
              )
            ) : (
              <>
                <ul role="list" className="space-y-3">
                  {bookmarksList.map((bm) => {
                    const originRoute = roomKeyToHighlightRoute(bm.room_key, bm.message_id);
                    const busy = Boolean(unbookmarkBusy[bm.message_id]);
                    const isEditingNote = Boolean(editingNoteIds[bm.message_id]);
                    const currentDraft = noteDraftsByMsgId[bm.message_id] ?? bm.note ?? '';
                    const savingNote = Boolean(savingNoteByMsg[bm.message_id]);
                    const pKey = `bm-tab-${bm.message_id}`;
                    const senderChar = charMap.get(bm.sender_id);
                    const roomLabel =
                      [bm.place_name, bm.room_name].filter(Boolean).join(' · ') ||
                      bm.room_name ||
                      bm.room_key;
                    const dateShort = (bm.message_created_at || bm.created_at || '').slice(0, 10);

                    return (
                      <li
                        key={bm.id}
                        data-testid={`memoir-bookmark-card-${bm.message_id}`}
                        className="rounded-2xl border border-[#EFE4D8] border-l-4 border-l-[#D48264] bg-[#FFFDFA] px-4 py-3.5 shadow-[0_2px_10px_rgba(44,37,32,0.03)] space-y-2.5 min-w-0"
                      >
                        <blockquote className="text-xs sm:text-sm text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">
                          “{bm.content}”
                        </blockquote>

                        {isEditingNote ? (
                          <BookmarkNoteEditor
                            messageId={bm.message_id}
                            inputId={`memoir-tab-note-input-${bm.message_id}`}
                            draft={currentDraft}
                            saving={savingNote}
                            placeholder="写下这段对话背后的故事与心情…"
                            surface="tab"
                            onChange={(val) => handleChangeNoteDraft(bm.message_id, val)}
                            onCancel={() => handleCancelEditNote(bm.message_id)}
                            onSave={() => void handleSaveNote(bm.message_id)}
                          />
                        ) : bm.note ? (
                          <p className="text-[11px] text-[#8A5A3B] bg-[#FAF0E4]/75 rounded-lg px-2.5 py-1.5 whitespace-pre-wrap break-words">
                            手账批注：{bm.note}
                          </p>
                        ) : null}

                        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#7D7066]">
                          <span className="truncate min-w-0">
                            —— {bm.sender_name} · {roomLabel} {dateShort}
                          </span>
                          <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                            <button
                              type="button"
                              data-testid={`memoir-bookmark-edit-note-${bm.message_id}`}
                              onClick={() => handleStartEditNote(bm.message_id, bm.note || '')}
                              className={`inline-flex items-center gap-1 rounded-lg border border-[#E6DAC8] bg-white hover:bg-[#FAF7F2] px-2 py-1 text-[11px] font-medium text-[#6E594B] cursor-pointer ${RING}`}
                            >
                              <Pencil className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                              <span>{bm.note ? '编辑批注' : '写批注'}</span>
                            </button>
                            <button
                              type="button"
                              data-testid={`memoir-bookmark-postcard-${bm.message_id}`}
                              disabled={postcardBusyKey === pKey}
                              onClick={() =>
                                void handleExportPostcard(pKey, {
                                  kind: 'quote',
                                  title: bm.sender_name,
                                  subtitle: roomLabel,
                                  content: bm.content,
                                  note: bm.note,
                                  imageUrl: senderChar?.avatar_url || null,
                                  dateStr: dateShort,
                                  worldName,
                                })
                              }
                              className={`inline-flex items-center gap-1 rounded-lg border border-[#E8D5C4] bg-white hover:bg-[#FCEEE8] px-2 py-1 text-[11px] font-medium text-[#B35B3D] disabled:opacity-50 cursor-pointer ${RING}`}
                            >
                              {postcardBusyKey === pKey ? (
                                <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                              ) : (
                                <Stamp className="w-3 h-3" aria-hidden="true" />
                              )}
                              <span>明信片</span>
                            </button>
                            {originRoute && (
                              <Link
                                to={originRoute}
                                className={`inline-flex items-center gap-1 rounded-lg border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] px-2 py-1 text-[11px] font-medium text-[#5A4F47] ${RING}`}
                              >
                                <ExternalLink className="w-3 h-3" aria-hidden="true" />
                                <span>原对话</span>
                              </Link>
                            )}
                            <button
                              type="button"
                              data-testid={`memoir-unbookmark-${bm.message_id}`}
                              disabled={busy}
                              onClick={() => void handleUnbookmark(bm.message_id)}
                              className={`inline-flex items-center gap-1 rounded-lg border border-[#E8E0D5] bg-white hover:border-[#F3C4C1] hover:bg-[#FDF0EF] hover:text-[#A63530] disabled:opacity-50 px-2 py-1 text-[11px] font-medium text-[#7D7066] cursor-pointer ${RING}`}
                            >
                              {busy ? (
                                <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                              ) : (
                                <X className="w-3 h-3" aria-hidden="true" />
                              )}
                              <span>取消收藏</span>
                            </button>
                          </div>
                        </div>
                      </li>
                    );
                  })}
                </ul>

                {bookmarksLoadMoreError && (
                  <div
                    role="alert"
                    data-testid="memoir-bookmarks-load-more-error"
                    className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#F3C4C1] bg-[#FDF0EF] px-4 py-2.5 text-xs text-[#9E2F2A]"
                  >
                    <span className="min-w-0 break-words">
                      加载更多金句失败：{bookmarksLoadMoreError}
                    </span>
                    <button
                      type="button"
                      disabled={bookmarksLoadingMore}
                      onClick={() => void handleLoadMoreBookmarks()}
                      className={`rounded-lg border border-[#EBC4B5] bg-white px-3 py-1 font-medium hover:bg-[#FDF5F4] disabled:opacity-50 cursor-pointer ${RING}`}
                    >
                      重试加载
                    </button>
                  </div>
                )}

                {bookmarksHasMore && bookmarksList.length < bookmarksTotal && (
                  <div className="flex justify-center pt-1">
                    <button
                      type="button"
                      data-testid="memoir-bookmarks-load-more"
                      disabled={bookmarksLoadingMore || bookmarksLoading}
                      onClick={() => void handleLoadMoreBookmarks()}
                      className={`inline-flex items-center gap-1.5 rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] disabled:opacity-55 px-4 py-2 text-xs font-medium text-[#5A4F47] transition-colors cursor-pointer ${RING}`}
                    >
                      {bookmarksLoadingMore ? (
                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                      ) : (
                        <ChevronDown className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                      )}
                      <span>
                        {bookmarksLoadingMore
                          ? '正在加载更多…'
                          : `加载更多（已显示 ${bookmarksList.length} / ${bookmarksTotal}）`}
                      </span>
                    </button>
                  </div>
                )}
              </>
            )}
          </section>
        )}

        {activeTab === 'backstage' && (
          <BackstageTabView
            messages={backstageMessages}
            loading={loadingBackstage || !backstageSettled}
            ticking={ticking}
            selectedCharId={selectedCharId}
            charMap={charMap}
            charNameMap={charNameMap}
            resolveLocationLabel={resolveLocationLabel}
            onTriggerTick={handleTriggerTick}
            onRefresh={() => fetchBackstageData(false)}
            onDirectedScenesCountChange={setDirectedSceneCount}
          />
        )}

        {activeTab === 'diary' && (
          enabledChars.length === 0 ? (
            <section className="rounded-3xl border border-[#E8E0D5] bg-[#FFFDFA] p-8 text-center space-y-2.5">
              <p className="text-sm font-semibold text-[#2C2520]">还没有启用的{worldShortName}角色</p>
              <p className="text-xs text-[#6E6259]">请先前往「角色管理」创建或启用角色后再阅读角色日记。</p>
              <div className="pt-1">
                <Link to="/characters" className={`inline-flex items-center gap-1 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3.5 py-1.5 text-xs font-medium text-[#B35B3D] ${RING}`}>
                  <span>前往角色管理</span>
                  <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                </Link>
              </div>
            </section>
          ) : (
            <div className="space-y-3.5 min-w-0">
              <DiaryCharacterSwitcher
                characters={enabledChars}
                selectedCharId={selectedCharId}
                onSelectChar={handleSelectChar}
              />
              <DiaryTabView
                characterName={selectedChar?.name ?? ''}
                selectedDate={diarySelectedDate}
                todayStr={todayStr}
                diaries={currentDiaries}
                loading={isDiaryLoading}
                filterMode={diaryFilterMode}
                dateLinkedExplicitly={diaryDateLinkedExplicitly}
                onChangeFilterMode={handleChangeDiaryFilterMode}
                onRefresh={() => { if (selectedCharId) return fetchDiaryData(selectedCharId, false); }}
                onOpenDiarySource={handleOpenDiarySource}
              />
            </div>
          )
        )}
      </div>

      <DiarySourceDialog
        source={sourceModal}
        selectedCharId={selectedCharId}
        userBadgeName={userBadgeName}
        charNameMap={charNameMap}
        places={places}
        onClose={closeSourceModal}
      />

      <ImageLightbox
        src={activeLightboxItem?.src ?? null}
        alt={activeLightboxItem?.alt ?? '大图预览'}
        caption={activeLightboxItem?.caption}
        items={memoirLightboxItems}
        initialIndex={lightboxIndex ?? 0}
        onIndexChange={setLightboxIndex}
        onClose={() => setLightboxIndex(null)}
      />
    </div>
  );
}

export default MemoirPage;
