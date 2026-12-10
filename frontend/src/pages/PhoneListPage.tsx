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
import { Link, useNavigate } from 'react-router-dom';
import {
  ArrowRight,
  Bookmark,
  ChevronRight,
  Loader2,
  MapPin,
  MessageSquare,
  RefreshCw,
  Search,
  Smartphone,
  Sparkles,
  Users,
  X,
} from 'lucide-react';
import { StorybookAvatar } from '../components/StorybookAvatar';
import { api } from '../lib/api';
import type { ChatSearchResultItem, PhoneChannelSummary } from '../lib/types';
import { townWs } from '../lib/ws';
import {
  findRoomMeta,
  isSameRoomAsUser,
  normalizePhoneRoomKey,
  useAppStore,
} from '../stores/appStore';

function formatUnreadCount(count: number): string {
  return count > 99 ? '99+' : String(count);
}

function isPhoneChannelWsEvent(msg: Record<string, unknown>): boolean {
  const inner =
    msg.payload && typeof msg.payload === 'object' && !Array.isArray(msg.payload)
      ? (msg.payload as Record<string, unknown>)
      : msg;
  const nestedMsg =
    msg.message && typeof msg.message === 'object' && !Array.isArray(msg.message)
      ? (msg.message as Record<string, unknown>)
      : inner.message && typeof inner.message === 'object' && !Array.isArray(inner.message)
        ? (inner.message as Record<string, unknown>)
        : null;
  const channel = String(msg.channel ?? inner.channel ?? nestedMsg?.channel ?? '').trim();
  const rk = String(msg.room_key ?? inner.room_key ?? nestedMsg?.room_key ?? '').trim();
  return channel === 'phone' || rk === 'phone:group' || rk.startsWith('phone:dm:');
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';
const CARD_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#C86D4E]';

function formatSummaryTime(iso: string | null | undefined, tz: string): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return '';
  const now = new Date();
  try {
    const dayFmt = new Intl.DateTimeFormat('en-CA', {
      timeZone: tz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    });
    const msgDay = dayFmt.format(dt);
    const todayDay = dayFmt.format(now);
    const timePart = new Intl.DateTimeFormat('zh-CN', {
      timeZone: tz,
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }).format(dt);
    if (msgDay === todayDay) {
      return timePart;
    }
    const yesterday = new Date(now.getTime() - 24 * 60 * 60 * 1000);
    if (msgDay === dayFmt.format(yesterday)) {
      return `昨天 ${timePart}`;
    }
    const mdPart = new Intl.DateTimeFormat('zh-CN', {
      timeZone: tz,
      month: '2-digit',
      day: '2-digit',
    }).format(dt);
    return `${mdPart} ${timePart}`;
  } catch {
    return dt.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false });
  }
}

function buildSearchResultLink(item: ChatSearchResultItem): string {
  const rk = item.room_key || '';
  const query = `?highlight_msg=${encodeURIComponent(String(item.id))}`;
  if (rk === 'phone:group') {
    return `/phone/group${query}`;
  }
  if (rk.startsWith('phone:dm:')) {
    const charId = rk.slice('phone:dm:'.length);
    return `/phone/${encodeURIComponent(charId)}${query}`;
  }
  if (rk.startsWith('room:')) {
    const roomId = item.room_id || rk.slice('room:'.length);
    return `/room/${encodeURIComponent(roomId)}${query}`;
  }
  if (item.room_id) {
    return `/room/${encodeURIComponent(item.room_id)}${query}`;
  }
  if (rk.startsWith('backstage:') || item.channel === 'backstage') {
    return '/schedule?tab=backstage';
  }
  return '/phone';
}

function buildSearchChannelLabel(
  item: ChatSearchResultItem,
  charNameMap: Map<string, string>,
  worldShortName = '小镇',
): string {
  const rk = item.room_key || '';
  if (rk === 'phone:group') return `${worldShortName}群聊`;
  if (rk.startsWith('phone:dm:')) {
    const charId = rk.slice('phone:dm:'.length);
    const name = charNameMap.get(charId) || charId;
    return `私聊 · ${name}`;
  }
  if (item.place_name && item.room_name) {
    return `${item.place_name} · ${item.room_name}`;
  }
  if (item.room_name) return item.room_name;
  if (rk.startsWith('backstage:') || item.channel === 'backstage') return '幕后小剧场';
  return item.channel === 'phone' ? '手机消息' : `${worldShortName}房间`;
}

function renderHighlightedSnippet(text: string, query: string) {
  const cleanText = text.replace(/\s+/g, ' ').trim();
  const q = query.trim();
  if (!q) return cleanText;
  const lowerText = cleanText.toLowerCase();
  const lowerQ = q.toLowerCase();
  const idx = lowerText.indexOf(lowerQ);
  if (idx < 0) return cleanText.slice(0, 140);

  const start = Math.max(0, idx - 32);
  const end = Math.min(cleanText.length, idx + q.length + 72);
  const prefix = start > 0 ? '…' : '';
  const suffix = end < cleanText.length ? '…' : '';
  const before = cleanText.slice(start, idx);
  const match = cleanText.slice(idx, idx + q.length);
  const after = cleanText.slice(idx + q.length, end);

  return (
    <>
      {prefix}
      {before}
      <mark className="bg-[#FCE3D6] text-[#8E3C21] rounded px-0.5 font-semibold">
        {match}
      </mark>
      {after}
      {suffix}
    </>
  );
}

export function PhoneListPage() {
  const navigate = useNavigate();
  const characters = useAppStore((s) => s.characters);
  const places = useAppStore((s) => s.places);
  const userRoomId = useAppStore((s) => s.userRoomId);
  const systemConfig = useAppStore((s) => s.systemConfig);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const worldName = activeWorld?.name || '潮汐小镇';
  const worldShortName = activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';
  const unreadPhoneByRoom = useAppStore((s) => s.unreadPhoneByRoom);
  const phoneUnreadLoaded = useAppStore((s) => s.phoneUnreadLoaded);
  const refreshPhoneUnread = useAppStore((s) => s.refreshPhoneUnread);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const tz = systemConfig?.system_timezone || 'Asia/Shanghai';
  const searchInputId = useId();

  const [refreshing, setRefreshing] = useState(false);
  const [summariesByRoomKey, setSummariesByRoomKey] = useState<Record<string, PhoneChannelSummary>>({});
  const [loadingSummaries, setLoadingSummaries] = useState(false);
  const [recentProactiveByChar, setRecentProactiveByChar] = useState<
    Record<string, { preview: string; receivedAt: string }>
  >({});

  // Global cross-room & phone chat search state
  const [searchQuery, setSearchQuery] = useState('');
  const [submittedQuery, setSubmittedQuery] = useState('');
  const [searchResults, setSearchResults] = useState<ChatSearchResultItem[]>([]);
  const [searching, setSearching] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const searchSeqRef = useRef(0);
  const mountedRef = useRef(true);
  const summaryReqSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const fetchPhoneSummaries = useCallback(
    async (silent = false) => {
      const reqSeq = ++summaryReqSeqRef.current;
      if (!silent) setLoadingSummaries(true);
      const beforeState = useAppStore.getState();
      const beforeRoomMap = beforeState.unreadPhoneByRoom;
      const beforeCount = beforeState.unreadPhoneCount;
      try {
        const res = await api.getPhoneSummaries();
        if (!mountedRef.current || reqSeq !== summaryReqSeqRef.current) return;

        const normalizedByRoom: Record<string, PhoneChannelSummary> = {};
        const nextUnreadByRoom: Record<string, number> = {};
        for (const item of res.summaries) {
          const key = normalizePhoneRoomKey(item.room_key);
          if (!key) continue;
          normalizedByRoom[key] = item;
          if (item.unread_count > 0) {
            nextUnreadByRoom[key] = item.unread_count;
          }
        }
        for (const [rawKey, item] of Object.entries(res.by_room_key ?? {})) {
          const key = normalizePhoneRoomKey(rawKey);
          if (!key || key in normalizedByRoom) continue;
          normalizedByRoom[key] = item;
          if (item.unread_count > 0) {
            nextUnreadByRoom[key] = item.unread_count;
          }
        }
        setSummariesByRoomKey(normalizedByRoom);

        const curState = useAppStore.getState();
        if (curState.authStatus === 'authenticated') {
          const storeUnchanged =
            curState.unreadPhoneByRoom === beforeRoomMap &&
            curState.unreadPhoneCount === beforeCount;
          if (storeUnchanged) {
            useAppStore.setState({
              unreadPhoneByRoom: nextUnreadByRoom,
              unreadPhoneByChar: nextUnreadByRoom,
              unreadPhoneCount: Math.max(0, res.total_unread),
              phoneUnreadLoaded: true,
            });
          } else if (!curState.phoneUnreadLoaded) {
            void refreshPhoneUnread({ force: true });
          }
        }
      } catch {
        // Degrade gracefully to character activity/bio fallback
      } finally {
        if (!silent && mountedRef.current && reqSeq === summaryReqSeqRef.current) {
          setLoadingSummaries(false);
        }
      }
    },
    [refreshPhoneUnread],
  );

  // Fetch latest summaries on mount (never clear unread on inbox visit)
  useEffect(() => {
    void fetchPhoneSummaries(false);
  }, [fetchPhoneSummaries]);

  // Subscribe to WS proactive pushes, phone message arrivals & chat completions for live preview + count sync
  useEffect(() => {
    let summaryTimer: number | null = null;
    const scheduleSummaryRefresh = () => {
      if (summaryTimer !== null) window.clearTimeout(summaryTimer);
      summaryTimer = window.setTimeout(() => {
        summaryTimer = null;
        void fetchPhoneSummaries(true);
      }, 300);
    };

    const unsub = townWs.subscribeTypes(['proactive.push', 'message.new', 'chat.done'], (msg) => {
      if (msg.type === 'proactive.push') {
        const inner =
          msg.payload && typeof msg.payload === 'object' && !Array.isArray(msg.payload)
            ? (msg.payload as Record<string, unknown>)
            : msg;
        const intent = String(msg.intent ?? inner.intent ?? '').trim();
        const msgId = msg.message_id ?? inner.message_id;
        if (intent === 'test_push' && (msgId === null || msgId === undefined)) return;
        const charId = String(msg.character_id ?? inner.character_id ?? '').trim();
        const rawRoomKey = String(msg.room_key ?? inner.room_key ?? '').trim();
        if (charId && rawRoomKey !== 'phone:group') {
          const rawBody = msg.body ?? inner.body ?? msg.content ?? inner.content;
          const preview = typeof rawBody === 'string' ? rawBody.trim() : '';
          setRecentProactiveByChar((prev) => ({
            ...prev,
            [charId]: { preview, receivedAt: new Date().toISOString() },
          }));
        }
        scheduleSummaryRefresh();
        return;
      }

      if (!isPhoneChannelWsEvent(msg)) return;
      scheduleSummaryRefresh();
    });

    return () => {
      unsub();
      if (summaryTimer !== null) window.clearTimeout(summaryTimer);
    };
  }, [fetchPhoneSummaries]);

  const enabledChars = useMemo(() => characters.filter((c) => c.enabled), [characters]);
  const charNameMap = useMemo(
    () => new Map(characters.map((c) => [c.id, c.name])),
    [characters],
  );
  const currentLoc = useMemo(() => findRoomMeta(places, userRoomId), [places, userRoomId]);

  const allSameRoom =
    enabledChars.length >= 2 &&
    enabledChars.every((ch) => isSameRoomAsUser(ch, userRoomId));

  const resolveChannelUnread = (roomKey: string): number => {
    const storeUnread = unreadPhoneByRoom[roomKey] ?? 0;
    if (phoneUnreadLoaded) return storeUnread;
    return Math.max(summariesByRoomKey[roomKey]?.unread_count ?? 0, storeUnread);
  };

  const groupSummary = summariesByRoomKey['phone:group'];
  const groupUnreadCount = resolveChannelUnread('phone:group');
  const groupTimeText = formatSummaryTime(groupSummary?.created_at, tz);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await Promise.all([refreshWorld({ immediate: true }), fetchPhoneSummaries(true)]);
    } finally {
      setRefreshing(false);
    }
  };

  const runSearch = useCallback(
    async (rawQuery: string) => {
      const q = rawQuery.trim();
      if (!q) {
        setHasSearched(false);
        setSubmittedQuery('');
        setSearchResults([]);
        return;
      }
      const seq = ++searchSeqRef.current;
      setSearching(true);
      setHasSearched(true);
      setSubmittedQuery(q);
      try {
        const res = await api.searchChatMessages({ q, limit: 30 });
        if (seq !== searchSeqRef.current) return;
        setSearchResults(res.items ?? []);
      } catch (err) {
        if (seq !== searchSeqRef.current) return;
        pushApiError(err, '搜索聊天记录失败');
      } finally {
        if (seq === searchSeqRef.current) {
          setSearching(false);
        }
      }
    },
    [pushApiError],
  );

  const handleSearchSubmit = (e: FormEvent) => {
    e.preventDefault();
    void runSearch(searchQuery);
  };

  const handleSearchKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      if (e.nativeEvent.isComposing || e.keyCode === 229) return;
      e.preventDefault();
      void runSearch(searchQuery);
    } else if (e.key === 'Escape' && (searchQuery || hasSearched)) {
      e.preventDefault();
      setSearchQuery('');
      setSubmittedQuery('');
      setSearchResults([]);
      setHasSearched(false);
    }
  };

  const clearSearch = () => {
    searchSeqRef.current += 1;
    setSearchQuery('');
    setSubmittedQuery('');
    setSearchResults([]);
    setHasSearched(false);
    setSearching(false);
  };

  return (
    <div className="max-w-3xl mx-auto w-full px-4 sm:px-6 py-5 sm:py-7 space-y-5">
      {/* Header */}
      <div className="flex items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-[#2C2520] flex items-center gap-2">
            <Smartphone className="w-5 h-5 text-[#C86D4E]" aria-hidden="true" />
            <span>手机消息</span>
          </h1>
          <p className="text-xs sm:text-sm text-[#6E6259] mt-1">
            给不在身边的她发消息；同处一室时请直接面对面聊
          </p>
        </div>

        <button
          type="button"
          onClick={() => void handleRefresh()}
          disabled={refreshing}
          className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-[#E8E0D5] hover:bg-[#FAF7F2] text-xs font-medium text-[#6E6259] cursor-pointer ${FOCUS_RING}`}
        >
          <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
          <span>刷新</span>
        </button>
      </div>

      {/* Global Cross-Room & Phone Chat Search */}
      <search aria-label="全局聊天搜索" className="space-y-2.5">
        <form
          onSubmit={handleSearchSubmit}
          className="bg-white border border-[#E8E0D5] rounded-2xl p-2 flex items-center gap-2 shadow-[0_2px_10px_rgba(44,37,32,0.03)]"
        >
          <label htmlFor={searchInputId} className="visually-hidden">
            搜索跨房间与手机聊天记录
          </label>
          <Search className="w-4 h-4 text-[#8C7F74] ml-2 shrink-0" aria-hidden="true" />
          <input
            id={searchInputId}
            name="q"
            type="search"
            data-testid="phone-global-search-input"
            value={searchQuery}
            onChange={(e) => {
              const val = e.target.value;
              setSearchQuery(val);
              if (!val.trim() && hasSearched) {
                clearSearch();
              }
            }}
            onKeyDown={handleSearchKeyDown}
            enterKeyHint="search"
            autoCorrect="off"
            autoCapitalize="none"
            spellCheck={false}
            placeholder="全局搜索房间与手机聊天记录（回车直达原消息）…"
            className={`flex-1 min-w-0 bg-transparent text-base sm:text-sm text-[#2C2520] placeholder:text-[#9C8F84] py-1 px-1 rounded-lg ${FOCUS_RING}`}
          />
          {(searchQuery || hasSearched) && (
            <button
              type="button"
              onClick={clearSearch}
              aria-label="清空搜索"
              className={`p-1.5 rounded-lg text-[#8C7F74] hover:text-[#2C2520] hover:bg-[#FAF7F2] cursor-pointer shrink-0 ${FOCUS_RING}`}
            >
              <X className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          )}
          <button
            type="submit"
            data-testid="phone-global-search-submit"
            disabled={searching}
            className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-60 text-white text-xs font-semibold shrink-0 cursor-pointer ${FOCUS_RING}`}
          >
            {searching ? (
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <span>搜索</span>
            )}
          </button>
        </form>

        {/* Search Results Panel */}
        {hasSearched && (
          <section
            data-testid="phone-global-search-results"
            aria-label="聊天搜索结果"
            className="bg-white border border-[#E8E0D5] rounded-2xl overflow-hidden shadow-[0_4px_16px_rgba(44,37,32,0.06)]"
          >
            <div className="px-4 py-2.5 bg-[#FAF7F2] border-b border-[#EFE8DC] flex items-center justify-between gap-2 text-xs">
              <span aria-live="polite" className="text-[#6E6259]">
                {searching
                  ? `正在搜索「${submittedQuery}」…`
                  : `找到 ${searchResults.length} 条包含「${submittedQuery}」的对话记录`}
              </span>
              <button
                type="button"
                onClick={clearSearch}
                className={`text-[#B35B3D] hover:underline font-medium cursor-pointer rounded ${FOCUS_RING}`}
              >
                收起结果
              </button>
            </div>

            {searching ? (
              <div className="p-5 flex items-center justify-center gap-2 text-xs text-[#8C7F74]">
                <Loader2 className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                <span>检索跨房间与手机消息中…</span>
              </div>
            ) : searchResults.length === 0 ? (
              <div className="p-5 text-center text-xs text-[#8C7F74]">
                没有找到与「{submittedQuery}」匹配的聊天记录，换个关键词试试吧。
              </div>
            ) : (
              <ul className="divide-y divide-[#F2ECE3] max-h-80 overflow-y-auto tide-thin-scrollbar">
                {searchResults.map((item) => {
                  const targetHref = buildSearchResultLink(item);
                  const channelLabel = buildSearchChannelLabel(item, charNameMap, worldShortName);
                  const timeLabel = formatSummaryTime(item.created_at, tz);
                  return (
                    <li key={item.id}>
                      <Link
                        to={targetHref}
                        data-testid={`phone-search-result-${item.id}`}
                        className={`block px-4 py-3 hover:bg-[#FAF7F2] transition-colors space-y-1 ${CARD_FOCUS_RING}`}
                      >
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <span className="font-semibold text-[#2C2520] truncate">
                              {item.sender_name || item.sender_id}
                            </span>
                            <span className="px-2 py-0.5 rounded-full bg-[#F4EFE6] text-[#6E6259] shrink-0">
                              {channelLabel}
                            </span>
                            {item.bookmarked && (
                              <Bookmark
                                className="w-3 h-3 text-[#C78D30] fill-[#C78D30] shrink-0"
                                aria-label="已收藏金句"
                              />
                            )}
                          </div>
                          <span className="text-[#9C8F84] tabular-nums shrink-0">{timeLabel}</span>
                        </div>
                        <p className="text-xs text-[#433A33] leading-relaxed line-clamp-2 break-words">
                          {renderHighlightedSnippet(item.content, submittedQuery)}
                        </p>
                      </Link>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        )}
      </search>

      {/* User current location bar */}
      <div className="bg-white border border-[#E8E0D5] rounded-2xl px-4 py-3 flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2 text-xs text-[#6E6259] min-w-0">
          <MapPin className="w-4 h-4 text-[#5E836D] shrink-0" aria-hidden="true" />
          <span className="truncate">
            你当前位于：
            <strong className="font-medium text-[#2C2520]">
              {currentLoc ? `${currentLoc.place.name} · ${currentLoc.room.name}` : '未在具体房间'}
            </strong>
          </span>
        </div>
        <button
          type="button"
          onClick={() => navigate('/town')}
          className={`text-xs font-medium text-[#C86D4E] hover:underline inline-flex items-center gap-1 shrink-0 cursor-pointer rounded ${FOCUS_RING}`}
        >
          去{worldShortName}换房间 <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
        </button>
      </div>

      {/* Contact list (semantic <ul> + <Link>, zero nested interactive elements) */}
      <div className="bg-white border border-[#E8E0D5] rounded-3xl overflow-hidden shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
        {enabledChars.length === 0 ? (
          <div className="p-8 text-center space-y-3">
            <p className="text-sm text-[#6E6259]">还没有角色，先去「角色管理」创建第一位居民吧。</p>
            <button
              type="button"
              onClick={() => navigate('/characters')}
              className={`px-4 py-2 rounded-xl bg-[#C86D4E] text-white text-xs font-medium cursor-pointer ${FOCUS_RING}`}
            >
              前往角色管理
            </button>
          </div>
        ) : (
          <ul className="divide-y divide-[#F2ECE3]">
            {enabledChars.map((ch) => {
              const sameRoom = isSameRoomAsUser(ch, userRoomId);
              const roomLabel = ch.room_name || currentLoc?.room.name || '当前房间';
              const proactiveHit = !sameRoom ? recentProactiveByChar[ch.id] : undefined;
              const dmRoomKey = normalizePhoneRoomKey(`phone:dm:${ch.id}`);
              const summary = summariesByRoomKey[dmRoomKey];
              const unreadCount = resolveChannelUnread(dmRoomKey);
              const moodWhisper = ch.mood_whisper?.trim() || null;

              const lastTimeText = formatSummaryTime(
                proactiveHit?.receivedAt ?? summary?.created_at,
                tz,
              );
              const summaryExcerpt = summary?.has_message
                ? summary.sender_type === 'user'
                  ? `你：${summary.excerpt || '[图片]'}`
                  : summary.excerpt || '[图片]'
                : '';
              const previewText = sameRoom
                ? summaryExcerpt
                  ? `同处一室 · 最近私聊：${summaryExcerpt}`
                  : '同处一室时不发手机私聊，直接面对面说话吧'
                : proactiveHit?.preview ||
                  summaryExcerpt ||
                  (loadingSummaries ? '加载最近消息…' : '') ||
                  ch.activity_text ||
                  ch.short_bio ||
                  '点击开启手机私聊';

              const showGotoInPerson = Boolean(sameRoom && ch.room_id);
              const showRightMeta = Boolean(lastTimeText || unreadCount > 0 || !showGotoInPerson);

              return (
                <li
                  key={ch.id}
                  className={`flex items-center gap-2 transition-colors ${
                    sameRoom
                      ? 'bg-[#FAF7F2]/80 text-[#8C7F74]'
                      : 'hover:bg-[#FAF7F2]/60'
                  }`}
                >
                  <Link
                    to={`/phone/${encodeURIComponent(ch.id)}`}
                    data-testid={`phone-item-${ch.id}`}
                    className={`flex-1 min-w-0 ${
                      showGotoInPerson
                        ? 'py-4 pl-4 pr-1 sm:py-5 sm:pl-5 sm:pr-2'
                        : 'p-4 sm:p-5'
                    } flex items-center justify-between gap-3 text-left ${CARD_FOCUS_RING}`}
                  >
                    <div className="flex items-center gap-3.5 min-w-0 flex-1">
                      <div
                        className={`shrink-0 flex items-center justify-center ${
                          sameRoom ? 'grayscale opacity-75' : ''
                        }`}
                      >
                        <StorybookAvatar char={ch} size={48} moodWhisper={moodWhisper} />
                      </div>

                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-1.5 flex-wrap min-w-0">
                          <span
                            className={`font-semibold text-sm sm:text-base truncate max-w-full ${
                              sameRoom ? 'text-[#7C7066]' : 'text-[#2C2520]'
                            }`}
                          >
                            {ch.name}
                          </span>
                          {sameRoom ? (
                            <span
                              data-testid={`phone-same-room-badge-${ch.id}`}
                              className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-[#EFE9DF] border border-[#DFD6C8] text-[#7A6C60] text-[11px] font-medium max-w-full"
                            >
                              <span className="truncate">就在你身边 · {roomLabel}</span>
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#ECF4EE] text-[#456B54] text-[11px] max-w-full">
                              <span className="truncate">
                                {ch.place_name || worldName}
                                {ch.room_name ? ` · ${ch.room_name}` : ''}
                              </span>
                            </span>
                          )}
                          {proactiveHit && (
                            <span
                              data-testid={`phone-proactive-badge-${ch.id}`}
                              className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F3D8CC] text-[#B35B3D] text-[10px] font-medium shrink-0"
                            >
                              主动发来
                            </span>
                          )}
                          {moodWhisper && (
                            <span
                              data-testid={`phone-mood-${ch.id}`}
                              className="inline-flex items-center gap-0.5 px-2 py-0.5 rounded-full bg-[#FDF3EE] border border-[#F2D9CC] text-[#A45035] text-[10.5px] max-w-[140px] sm:max-w-[160px]"
                              title={moodWhisper}
                            >
                              <Sparkles className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                              <span className="truncate">{moodWhisper}</span>
                            </span>
                          )}
                        </div>

                        <p
                          className={`text-xs mt-1 truncate ${
                            proactiveHit || unreadCount > 0
                              ? 'text-[#3D332B] font-medium'
                              : summary?.has_message && !sameRoom
                                ? 'text-[#6E6259]'
                                : 'text-[#8C7F74]'
                          }`}
                        >
                          {previewText}
                        </p>
                      </div>
                    </div>

                    {showRightMeta && (
                      <div className="flex flex-col items-end justify-center gap-1.5 shrink-0">
                        {lastTimeText && (
                          <time
                            dateTime={proactiveHit?.receivedAt ?? summary?.created_at ?? undefined}
                            className="text-[11px] leading-none text-[#9C8F84] tabular-nums whitespace-nowrap"
                          >
                            {lastTimeText}
                          </time>
                        )}
                        {unreadCount > 0 ? (
                          <span
                            data-testid={`phone-unread-badge-${ch.id}`}
                            aria-label={`${unreadCount} 条未读消息`}
                            className="bg-[#dc2626] text-white font-semibold text-[11px] leading-none min-w-[20px] h-5 px-1.5 rounded-full inline-flex items-center justify-center shadow-xs tabular-nums"
                          >
                            {formatUnreadCount(unreadCount)}
                          </span>
                        ) : (
                          !showGotoInPerson && (
                            <span
                              className="h-5 inline-flex items-center gap-1 text-xs text-[#9C8F84]"
                              aria-hidden="true"
                            >
                              <MessageSquare className="w-3.5 h-3.5 text-[#C86D4E]" />
                              <ChevronRight className="w-4 h-4" />
                            </span>
                          )
                        )}
                      </div>
                    )}
                  </Link>

                  {showGotoInPerson && ch.room_id && (
                    <Link
                      to={`/room/${encodeURIComponent(ch.room_id)}`}
                      data-testid={`phone-goto-inperson-${ch.id}`}
                      className={`mr-3.5 sm:mr-5 shrink-0 inline-flex items-center gap-1 px-2.5 sm:px-3 py-1.5 sm:py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium whitespace-nowrap transition-colors ${FOCUS_RING}`}
                    >
                      <span>去当面聊</span>
                      <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    </Link>
                  )}
                </li>
              );
            })}

            {/* Multi-character group chat */}
            {enabledChars.length >= 2 && (() => {
              const showGroupGotoInPerson = Boolean(allSameRoom && userRoomId);
              const showGroupRightMeta = Boolean(
                groupTimeText || groupUnreadCount > 0 || !showGroupGotoInPerson,
              );
              return (
                <li
                  className={`flex items-center gap-2 transition-colors ${
                    allSameRoom
                      ? 'bg-[#FAF7F2]/80 text-[#8C7F74]'
                      : 'hover:bg-[#FAF7F2]/60'
                  }`}
                >
                  <Link
                    to="/phone/group"
                    data-testid="phone-item-group"
                    className={`flex-1 min-w-0 ${
                      showGroupGotoInPerson
                        ? 'py-4 pl-4 pr-1 sm:py-5 sm:pl-5 sm:pr-2'
                        : 'p-4 sm:p-5'
                    } flex items-center justify-between gap-3 text-left ${CARD_FOCUS_RING}`}
                  >
                    <div className="flex items-center gap-3.5 min-w-0 flex-1">
                      <div
                        className={`w-12 h-12 rounded-2xl flex items-center justify-center shrink-0 border ${
                          allSameRoom
                            ? 'bg-[#EFEAE2] border-[#E3DBD0] text-[#9C8F84]'
                            : 'bg-[#ECF4EE] border-[#D0E3D5] text-[#456B54]'
                        }`}
                      >
                        <Users className="w-5 h-5" aria-hidden="true" />
                      </div>

                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-1.5 flex-wrap min-w-0">
                          <span
                            className={`font-semibold text-sm sm:text-base truncate max-w-full ${
                              allSameRoom ? 'text-[#7C7066]' : 'text-[#2C2520]'
                            }`}
                          >
                            {worldShortName}群聊
                          </span>
                          {allSameRoom ? (
                            <span
                              data-testid="phone-group-same-room-badge"
                              className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-[#EFE9DF] border border-[#DFD6C8] text-[#7A6C60] text-[11px] font-medium max-w-full"
                            >
                              <span className="truncate">
                                就在你身边 · {currentLoc?.room.name || '同一房间'}
                              </span>
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#F4EFE6] text-[#6E6259] text-[11px] max-w-full">
                              <span className="truncate">
                                {enabledChars.map((c) => c.name).join('、')}
                              </span>
                            </span>
                          )}
                        </div>

                        <p
                          className={`text-xs mt-1 truncate ${
                            groupUnreadCount > 0
                              ? 'text-[#3D332B] font-medium'
                              : groupSummary?.has_message && !allSameRoom
                                ? 'text-[#6E6259]'
                                : 'text-[#8C7F74]'
                          }`}
                        >
                          {allSameRoom
                            ? '大家此刻都在同一个房间里，直接面对面聊吧'
                            : groupSummary?.has_message
                              ? `${groupSummary.sender_name ? `${groupSummary.sender_name}：` : ''}${groupSummary.excerpt || '[图片]'}`
                              : '至少有一位不在你当前房间，可以在群聊里一起聊'}
                        </p>
                      </div>
                    </div>

                    {showGroupRightMeta && (
                      <div className="flex flex-col items-end justify-center gap-1.5 shrink-0">
                        {groupTimeText && (
                          <time
                            dateTime={groupSummary?.created_at ?? undefined}
                            className="text-[11px] leading-none text-[#9C8F84] tabular-nums whitespace-nowrap"
                          >
                            {groupTimeText}
                          </time>
                        )}
                        {groupUnreadCount > 0 ? (
                          <span
                            data-testid="phone-unread-badge-group"
                            aria-label={`${groupUnreadCount} 条未读消息`}
                            className="bg-[#dc2626] text-white font-semibold text-[11px] leading-none min-w-[20px] h-5 px-1.5 rounded-full inline-flex items-center justify-center shadow-xs tabular-nums"
                          >
                            {formatUnreadCount(groupUnreadCount)}
                          </span>
                        ) : (
                          !showGroupGotoInPerson && (
                            <span
                              className="h-5 inline-flex items-center text-[#9C8F84]"
                              aria-hidden="true"
                            >
                              <ChevronRight className="w-4 h-4" />
                            </span>
                          )
                        )}
                      </div>
                    )}
                  </Link>

                  {showGroupGotoInPerson && userRoomId && (
                    <Link
                      to={`/room/${encodeURIComponent(userRoomId)}`}
                      data-testid="phone-group-goto-inperson"
                      className={`mr-3.5 sm:mr-5 shrink-0 inline-flex items-center gap-1 px-2.5 sm:px-3 py-1.5 sm:py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium whitespace-nowrap transition-colors ${FOCUS_RING}`}
                    >
                      <span>去当面聊</span>
                      <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    </Link>
                  )}
                </li>
              );
            })()}
          </ul>
        )}
      </div>
    </div>
  );
}
