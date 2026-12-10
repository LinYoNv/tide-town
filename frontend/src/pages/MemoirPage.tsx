import { useCallback, useEffect, useId, useMemo, useRef, useState, type MouseEvent } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowUpRight, BookHeart, BookOpen, Calendar, ChevronDown, ChevronUp,
  CloudSun, Download, ExternalLink, ImageOff, Images, Loader2, Quote,
  RefreshCw, Shirt, Sparkles, Theater, X,
} from 'lucide-react';
import { ImageLightbox } from '../components/ImageLightbox';
import { api, buildApiUrl, getStoredToken } from '../lib/api';
import type {
  MemoirBookmarkItem, MemoirDayGroup, MemoirImageItem, MemoirResponse, MemoirSummary,
} from '../lib/types';
import { useAppStore } from '../stores/appStore';

type RangeMode = 'month' | 'recent30';
type MemoirImageWithOrigin = MemoirImageItem & { message_id?: number | null; room_key?: string | null };

const RING = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const PILL = `inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${RING}`;
const IMG_KIND: Record<string, string> = {
  chat_selfie: '自拍', chat_scene: '场景画', wardrobe_ref: '服饰参考',
  character_ref: '角色参考', daily_outfit: '今日穿搭', test: '测试',
};

function getTodayInTz(tz: string): string {
  try {
    const s = new Intl.DateTimeFormat('en-CA', { timeZone: tz, year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date());
    if (/^\d{4}-\d{2}-\d{2}$/.test(s)) return s;
  } catch { /* fallback */ }
  return new Date().toISOString().slice(0, 10);
}

function shiftDateStr(dateStr: string, deltaDays: number): string {
  const [y, m, d] = dateStr.split('-').map((n) => Number.parseInt(n, 10));
  return y && m && d ? new Date(Date.UTC(y, m - 1, d + deltaDays)).toISOString().slice(0, 10) : dateStr;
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

function PolaroidTile({
  src, title, subtitle, originRoute, originTestId, broken, onBroken, onOpen,
}: {
  src: string; title: string; subtitle?: string; originRoute?: string | null;
  originTestId?: string; broken: boolean; onBroken: () => void; onOpen: () => void;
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
        {originRoute ? (
          <Link to={originRoute} data-testid={originTestId} aria-label={`原对话（${title}）`} className={`shrink-0 text-[10px] font-medium text-[#B35B3D] hover:underline rounded ${RING}`}>原对话</Link>
        ) : subtitle ? (
          <span className="shrink-0 text-[10px] text-[#8C7F74] truncate max-w-[45%]">{subtitle}</span>
        ) : null}
      </figcaption>
    </figure>
  );
}

export function MemoirPage() {
  const systemTz = useAppStore((s) => s.systemConfig?.system_timezone) || 'Asia/Shanghai';
  const activeWorld = useAppStore((s) => s.activeWorld);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const worldName = activeWorld?.name || '潮汐小镇';
  const worldShortName = activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';
  const memoirTitle = activeWorld && !activeWorld.is_builtin ? `${worldName}回忆录` : '潮汐回忆录';

  const monthInputId = useId();
  const reqSeqRef = useRef(0);
  const currentMonth = useMemo(() => getTodayInTz(systemTz).slice(0, 7), [systemTz]);

  const [rangeMode, setRangeMode] = useState<RangeMode>('month');
  const [selectedMonth, setSelectedMonth] = useState<string>(currentMonth);
  const [memoir, setMemoir] = useState<MemoirResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [unbookmarkBusy, setUnbookmarkBusy] = useState<Record<number, boolean>>({});
  const [expandedBackstage, setExpandedBackstage] = useState<Record<string, boolean>>({});
  const [brokenImgs, setBrokenImgs] = useState<Record<string, boolean>>({});
  const [exportingFmt, setExportingFmt] = useState<'md' | 'html' | null>(null);
  const [lightbox, setLightbox] = useState<{ src: string; alt: string; caption?: string } | null>(null);

  const loadMemoir = useCallback(async () => {
    const seq = ++reqSeqRef.current;
    setLoading(true);
    setLoadError(null);
    try {
      let data: MemoirResponse;
      if (rangeMode === 'recent30') {
        const todayStr = getTodayInTz(systemTz);
        const cutoffStr = shiftDateStr(todayStr, -29);
        const [curMon, prevMon] = [todayStr.slice(0, 7), cutoffStr.slice(0, 7)];
        const reqs = prevMon !== curMon
          ? [api.getMemoir({ month: curMon, limit_days: 31 }), api.getMemoir({ month: prevMon, limit_days: 31 })]
          : [api.getMemoir({ month: curMon, limit_days: 31 })];
        const responses = await Promise.all(reqs);
        const dayMap = new Map<string, MemoirDayGroup>();
        for (const res of responses) {
          for (const d of res.days) {
            if (d.local_date >= cutoffStr && d.local_date <= todayStr && !dayMap.has(d.local_date)) dayMap.set(d.local_date, d);
          }
        }
        const merged = Array.from(dayMap.values()).toSorted((a, b) => b.local_date.localeCompare(a.local_date));
        data = { month: curMon, timezone: responses[0]?.timezone || systemTz, total_days: merged.length, summary: sumMemoirDays(merged), days: merged };
      } else {
        const res = await api.getMemoir({ month: selectedMonth });
        data = { ...res, days: res.days.toSorted((a, b) => b.local_date.localeCompare(a.local_date)) };
      }
      if (seq === reqSeqRef.current) setMemoir(data);
    } catch (err) {
      if (seq === reqSeqRef.current) { setLoadError(err instanceof Error ? err.message : `加载${memoirTitle}失败`); pushApiError(err, `加载${memoirTitle}失败`); }
    } finally { if (seq === reqSeqRef.current) setLoading(false); }
  }, [rangeMode, selectedMonth, systemTz, pushApiError]);

  useEffect(() => { void loadMemoir(); }, [loadMemoir]);

  const exportMonth = rangeMode === 'recent30' ? currentMonth : selectedMonth;
  const mdExportUrl = api.buildMemoirExportUrl(exportMonth, 'md');
  const htmlExportUrl = api.buildMemoirExportUrl(exportMonth, 'html');

  const handleExportClick = async (e: MouseEvent<HTMLAnchorElement>, fmt: 'md' | 'html', url: string) => {
    const token = getStoredToken();
    if (!token) return; // Cookie session downloads natively via anchor download
    e.preventDefault();
    if (exportingFmt) return;
    setExportingFmt(fmt);
    try {
      const res = await fetch(url, { credentials: 'include', headers: { Authorization: `Bearer ${token}` } });
      if (!res.ok) throw new Error(`导出失败 (${res.status})`);
      const objUrl = URL.createObjectURL(await res.blob());
      const a = Object.assign(document.createElement('a'), { href: objUrl, download: `tide-town-memoir-${exportMonth}.${fmt}` });
      document.body.appendChild(a); a.click(); a.remove();
      window.setTimeout(() => URL.revokeObjectURL(objUrl), 1500);
      pushToast({ type: 'success', message: `已导出 ${exportMonth} 回忆录（${fmt.toUpperCase()}）` });
    } catch (err) { pushApiError(err, '导出回忆录失败'); } finally { setExportingFmt(null); }
  };

  const handleUnbookmark = async (bm: MemoirBookmarkItem) => {
    if (unbookmarkBusy[bm.message_id]) return;
    setUnbookmarkBusy((p) => ({ ...p, [bm.message_id]: true }));
    try {
      await api.unbookmarkMessage(bm.message_id);
      setMemoir((prev) => {
        if (!prev) return prev;
        const nextDays = prev.days
          .map((d) => ({ ...d, bookmarks: d.bookmarks.filter((b) => b.message_id !== bm.message_id) }))
          .filter((d) => d.diaries.length + d.bookmarks.length + d.outfits.length + d.images.length + d.backstage.length > 0);
        return { ...prev, days: nextDays, total_days: nextDays.length, summary: sumMemoirDays(nextDays) };
      });
      pushToast({ type: 'success', message: '已取消收藏该金句' });
    } catch (err) { pushApiError(err, '取消收藏失败'); } finally {
      setUnbookmarkBusy((p) => { const next = { ...p }; delete next[bm.message_id]; return next; });
    }
  };

  const days = memoir?.days ?? [];
  const summary = memoir?.summary;

  return (
    <div data-testid="memoir-page" className="max-w-5xl mx-auto w-full px-3.5 sm:px-6 py-5 sm:py-7 space-y-5">
      <header className="rounded-3xl border border-[#E8DFD2] bg-gradient-to-br from-[#FFFDFA] via-[#FDF7EE] to-[#FAF0E4] p-4 sm:p-5 shadow-[0_3px_18px_rgba(44,37,32,0.04)] space-y-3.5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 space-y-1">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-[#2C2520] flex items-center gap-2">
              <BookHeart className="w-5 h-5 text-[#C86D4E] shrink-0" aria-hidden="true" /><span>{memoirTitle}</span>
            </h1>
            <p className="text-xs text-[#7D7066]">按日装订{worldShortName}的日记、收藏金句、穿搭拍立得与幕后小剧场</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <a data-testid="memoir-export-md" href={mdExportUrl} download={`tide-town-memoir-${exportMonth}.md`} onClick={(e) => void handleExportClick(e, 'md', mdExportUrl)} className={`inline-flex items-center gap-1.5 rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] px-3 py-1.5 text-xs font-medium text-[#5A4F47] transition-colors ${RING}`}>
              {exportingFmt === 'md' ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : <Download className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />}<span>导出 Markdown</span>
            </a>
            <a data-testid="memoir-export-html" href={htmlExportUrl} download={`tide-town-memoir-${exportMonth}.html`} onClick={(e) => void handleExportClick(e, 'html', htmlExportUrl)} className={`inline-flex items-center gap-1.5 rounded-xl border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-3 py-1.5 text-xs font-medium text-[#B35B3D] transition-colors ${RING}`}>
              {exportingFmt === 'html' ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />}<span>导出手账 HTML</span>
            </a>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2.5 pt-2.5 border-t border-[#EFE5D7]">
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor={monthInputId} className="inline-flex items-center gap-1 text-xs font-medium text-[#6E594B]"><Calendar className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" /><span>月份</span></label>
            <input id={monthInputId} name="month" type="month" data-testid="memoir-month-input" value={selectedMonth} onChange={(e) => { const v = e.target.value.trim(); if (!v) return; setSelectedMonth(v); setRangeMode('month'); }} className={`rounded-xl border border-[#DDD3C5] bg-white px-2.5 py-1.5 text-base sm:text-xs font-medium text-[#2C2520] focus:border-[#C86D4E] ${RING}`} />
            <button type="button" data-testid="memoir-recent30-btn" aria-pressed={rangeMode === 'recent30'} onClick={() => setRangeMode((m) => (m === 'recent30' ? 'month' : 'recent30'))} className={`${PILL} ${rangeMode === 'recent30' ? 'border-[#C86D4E] bg-[#C86D4E] text-white shadow-xs' : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'}`}><Sparkles className="w-3.5 h-3.5" aria-hidden="true" /><span>最近 30 天</span></button>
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
            <button type="button" disabled={loading} onClick={() => void loadMemoir()} aria-label="刷新回忆录" className={`inline-flex items-center gap-1 rounded-xl border border-[#E8E0D5] bg-white hover:bg-[#FAF7F2] disabled:opacity-50 px-2.5 py-1.5 text-xs font-medium text-[#5A4F47] cursor-pointer ${RING}`}><RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" /><span>刷新</span></button>
          </div>
        </div>
      </header>

      {loadError && (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#F3C4C1] bg-[#FDF0EF] px-4 py-3 text-xs text-[#9E2F2A]">
          <span>加载{memoirTitle}失败：{loadError}</span>
          <button type="button" onClick={() => void loadMemoir()} className={`rounded-lg border border-[#EBC4B5] bg-white px-3 py-1 font-medium hover:bg-[#FDF5F4] cursor-pointer ${RING}`}>重试</button>
        </div>
      )}

      {loading && !memoir ? (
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
                  <Link to="/schedule" className={`inline-flex items-center gap-1 rounded-xl border border-[#E6DAC8] bg-white/90 hover:bg-[#FAF3E8] px-2.5 py-1 text-[11px] font-medium text-[#6E594B] ${RING}`}><span>日程与日记</span><ArrowUpRight className="w-3 h-3" aria-hidden="true" /></Link>
                </div>

                <div className="p-4 sm:p-5 space-y-4">
                  {day.diaries.length > 0 && (
                    <section className="space-y-2.5">
                      <h3 className="text-xs font-semibold text-[#8A5A3B] flex items-center gap-1.5"><BookOpen className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" /><span>当日角色日记</span></h3>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        {day.diaries.map((diary) => (
                          <article key={diary.id} className="rounded-2xl border border-[#EFE2CD] bg-[#FDF9F1] p-3.5 space-y-2 shadow-[inset_0_1px_0_rgba(255,255,255,0.8)]">
                            <div className="flex items-center justify-between gap-2 text-xs">
                              <span className="font-semibold text-[#2C2520]">{diary.character_name} 的日记</span>
                              <Link to="/schedule" aria-label={`日记溯源（${diary.character_name} ${day.local_date}）`} className={`inline-flex items-center gap-0.5 text-[11px] font-medium text-[#B35B3D] hover:underline rounded ${RING}`}><span>日记溯源</span><ArrowUpRight className="w-3 h-3" aria-hidden="true" /></Link>
                            </div>
                            <p className="text-xs sm:text-[13px] text-[#433932] leading-relaxed whitespace-pre-wrap break-words">{diary.content}</p>
                          </article>
                        ))}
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
                          return (
                            <li key={bm.id} className="rounded-2xl border border-[#EFE4D8] border-l-4 border-l-[#D48264] bg-[#FFFAF5] px-3.5 py-3 space-y-2">
                              <blockquote className="text-xs sm:text-[13px] text-[#2C2520] leading-relaxed whitespace-pre-wrap break-words">“{bm.content}”</blockquote>
                              {bm.note && <p className="text-[11px] text-[#8A5A3B] bg-[#FAF0E4]/70 rounded-lg px-2.5 py-1">手账批注：{bm.note}</p>}
                              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#7D7066]">
                                <span className="truncate">—— {bm.sender_name} · {bm.room_label || bm.room_key} {bm.local_time}</span>
                                <div className="flex items-center gap-1.5 shrink-0">
                                  {originRoute && (
                                    <Link to={originRoute} aria-label={`原对话（${bm.sender_name} ${bm.local_time}）`} className={`inline-flex items-center gap-1 rounded-lg border border-[#DDD3C5] bg-white hover:bg-[#FAF7F2] px-2 py-1 text-[11px] font-medium text-[#5A4F47] ${RING}`}><ExternalLink className="w-3 h-3" aria-hidden="true" /><span>原对话</span></Link>
                                  )}
                                  <button type="button" data-testid={`memoir-unbookmark-${bm.message_id}`} disabled={busy} aria-label={`取消收藏（${bm.sender_name} ${bm.local_time}）`} onClick={() => void handleUnbookmark(bm)} className={`inline-flex items-center gap-1 rounded-lg border border-[#E8E0D5] bg-white hover:border-[#F3C4C1] hover:bg-[#FDF0EF] hover:text-[#A63530] disabled:opacity-50 px-2 py-1 text-[11px] font-medium text-[#7D7066] cursor-pointer ${RING}`}>
                                    {busy ? <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" /> : <X className="w-3 h-3" aria-hidden="true" />}<span>取消收藏</span>
                                  </button>
                                </div>
                              </div>
                            </li>
                          );
                        })}
                      </ul>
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
                            return <PolaroidTile key={`outfit-${o.id}`} src={fullUrl} title={title} subtitle={o.state_note || '穿搭'} broken={Boolean(brokenImgs[fullUrl])} onBroken={() => setBrokenImgs((p) => ({ ...p, [fullUrl]: true }))} onOpen={() => setLightbox({ src: fullUrl, alt: title, caption: o.outfit_description || title })} />;
                          })}
                          {day.images.map((rawImg) => {
                            const img = rawImg as MemoirImageWithOrigin;
                            const fullUrl = buildApiUrl(img.asset_url);
                            const title = `${img.character_name ? `${img.character_name} · ` : ''}${IMG_KIND[img.kind] || '拍立得'}`;
                            return <PolaroidTile key={`img-${img.id}`} src={fullUrl} title={title} subtitle={img.local_time} originRoute={roomKeyToHighlightRoute(img.room_key, img.message_id)} originTestId={`memoir-img-origin-${img.id}`} broken={Boolean(brokenImgs[fullUrl])} onBroken={() => setBrokenImgs((p) => ({ ...p, [fullUrl]: true }))} onOpen={() => setLightbox({ src: fullUrl, alt: title, caption: img.prompt || title })} />;
                          })}
                        </div>
                      )}
                    </section>
                  )}

                  {day.backstage.length > 0 && (
                    <section className="rounded-2xl border border-[#EAE2D7] bg-[#FAF7F2] px-3.5 py-2.5 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-xs font-semibold text-[#6E594B] flex items-center gap-1.5"><Theater className="w-3.5 h-3.5 text-[#8B5FA0]" aria-hidden="true" /><span>幕后小剧场片段（{day.backstage.length} 条）</span></h3>
                        <button type="button" aria-expanded={backstageOpen} aria-controls={backstageId} onClick={() => setExpandedBackstage((p) => ({ ...p, [day.local_date]: !p[day.local_date] }))} className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium text-[#6E594B] hover:bg-[#EFE8DC] cursor-pointer ${RING}`}>
                          <span>{backstageOpen ? '收起' : '展开全部'}</span>{backstageOpen ? <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" /> : <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />}
                        </button>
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

      <ImageLightbox src={lightbox?.src ?? null} alt={lightbox?.alt ?? '大图预览'} caption={lightbox?.caption} onClose={() => setLightbox(null)} />
    </div>
  );
}

export default MemoirPage;
