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
  ArrowLeft,
  ArrowRight,
  Bookmark,
  ChevronRight,
  Loader2,
  MapPin,
  PauseCircle,
  RefreshCw,
  Search,
  Smartphone,
  Sparkles,
  Users,
  X,
} from 'lucide-react';
import { StorybookAvatar } from '../components/StorybookAvatar';
import { api } from '../lib/api';
import {
  CHARACTER_ARCHIVE_COPY,
  formatPhoneArchivedSummary,
  partitionCharactersByEnabled,
} from '../lib/characterArchive';
import { buildHighlightedSnippetParts } from '../lib/chatSearchHighlight';
import {
  buildContactPreview,
  formatContactLocation,
  hasContactAttention,
  normalizeUnreadCount,
  parsePhoneTimestampMs,
  pickLatestPhoneTimestamp,
  resolveGroupSectionPlacement,
  sortPhoneContacts,
} from '../lib/phoneListHelpers';
import type { Character, ChatSearchResultItem, PhoneChannelSummary } from '../lib/types';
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
  const ms = parsePhoneTimestampMs(iso);
  if (ms === null) return '';
  const dt = new Date(ms);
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
  if (item.channel === 'backstage' || rk.startsWith('backstage:')) {
    return '/memoir?tab=backstage';
  }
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
  return '/phone';
}

function buildSearchChannelLabel(
  item: ChatSearchResultItem,
  charNameMap: Map<string, string>,
  worldShortName = '小镇',
): string {
  const rk = item.room_key || '';
  if (item.channel === 'backstage' || rk.startsWith('backstage:')) {
    const loc =
      item.place_name && item.room_name
        ? `${item.place_name} · ${item.room_name}`
        : item.room_name || '';
    return loc ? `幕后小剧场 · ${loc}` : '幕后小剧场';
  }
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
  return item.channel === 'phone' ? '手机消息' : `${worldShortName}房间`;
}

function renderHighlightedSnippet(text: string, query: string) {
  const { prefix, before, match, after, suffix } = buildHighlightedSnippetParts(text, query, {
    beforeChars: 32,
    afterChars: 72,
    fallbackMaxChars: 140,
  });
  if (!match) {
    return `${prefix}${before}${suffix}`;
  }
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

interface ResolvedContactRow {
  character: Character;
  sameRoom: boolean;
  summary: PhoneChannelSummary | undefined;
  proactiveHit: { preview: string; receivedAt: string } | undefined;
  unreadCount: number;
  lastMessageAt: string | null;
  hasAttention: boolean;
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
  const contactsHeadingId = useId();
  const groupHeadingId = useId();

  const [refreshing, setRefreshing] = useState(false);
  const [summariesByRoomKey, setSummariesByRoomKey] = useState<Record<string, PhoneChannelSummary>>({});
  const [loadingSummaries, setLoadingSummaries] = useState(false);
  const [recentProactiveByChar, setRecentProactiveByChar] = useState<
    Record<string, { preview: string; receivedAt: string }>
  >({});
  const [expandedMoodByChar, setExpandedMoodByChar] = useState<Record<string, boolean>>({});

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

  const { active: enabledChars, archived: archivedChars } = useMemo(
    () => partitionCharactersByEnabled(characters),
    [characters],
  );
  const charNameMap = useMemo(
    () => new Map(characters.map((c) => [c.id, c.name])),
    [characters],
  );
  const currentLoc = useMemo(() => findRoomMeta(places, userRoomId), [places, userRoomId]);

  const allSameRoom =
    enabledChars.length >= 2 &&
    enabledChars.every((ch) => isSameRoomAsUser(ch, userRoomId));

  const resolveChannelUnread = useCallback(
    (roomKey: string): number => {
      const storeUnread = normalizeUnreadCount(unreadPhoneByRoom[roomKey]);
      if (phoneUnreadLoaded) return storeUnread;
      return Math.max(normalizeUnreadCount(summariesByRoomKey[roomKey]?.unread_count), storeUnread);
    },
    [phoneUnreadLoaded, summariesByRoomKey, unreadPhoneByRoom],
  );

  const sortedContactRows = useMemo<ResolvedContactRow[]>(() => {
    const entries = enabledChars.map((character) => {
      const sameRoom = isSameRoomAsUser(character, userRoomId);
      const dmRoomKey = normalizePhoneRoomKey(`phone:dm:${character.id}`);
      const summary = summariesByRoomKey[dmRoomKey];
      const proactiveHit = !sameRoom ? recentProactiveByChar[character.id] : undefined;
      const unreadCount = resolveChannelUnread(dmRoomKey);
      const lastMessageAt = pickLatestPhoneTimestamp(
        proactiveHit?.receivedAt,
        summary?.has_message ? summary.created_at : null,
      );
      const attention = hasContactAttention({
        unreadCount,
        hasProactiveHint: Boolean(proactiveHit),
        sameRoom,
      });

      return {
        item: {
          character,
          sameRoom,
          summary,
          proactiveHit,
          unreadCount,
          lastMessageAt,
          hasAttention: attention,
        },
        unreadCount,
        hasProactiveHint: Boolean(proactiveHit),
        sameRoom,
        lastMessageAt,
      };
    });

    return sortPhoneContacts(entries).map((entry) => entry.item);
  }, [enabledChars, recentProactiveByChar, resolveChannelUnread, summariesByRoomKey, userRoomId]);

  const totalPrivateUnread = useMemo(
    () => sortedContactRows.reduce((sum, row) => sum + row.unreadCount, 0),
    [sortedContactRows],
  );

  const groupSummary = summariesByRoomKey['phone:group'];
  const groupUnreadCount = resolveChannelUnread('phone:group');
  const groupLastMessageAt = groupSummary?.has_message ? groupSummary.created_at : null;
  const groupTimeText = formatSummaryTime(groupLastMessageAt, tz);
  const groupPlacement = resolveGroupSectionPlacement({
    enabledCharacterCount: enabledChars.length,
    groupUnreadCount,
  });

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await Promise.all([refreshWorld({ immediate: true }), fetchPhoneSummaries(true)]);
    } finally {
      setRefreshing(false);
    }
  };

  const clearSearch = useCallback(() => {
    searchSeqRef.current += 1;
    setSearchQuery('');
    setSubmittedQuery('');
    setSearchResults([]);
    setHasSearched(false);
    setSearching(false);
  }, []);

  const runSearch = useCallback(
    async (rawQuery: string) => {
      const q = rawQuery.trim();
      if (!q) {
        clearSearch();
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
    [clearSearch, pushApiError],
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
      clearSearch();
    }
  };

  const renderGroupSection = () => {
    if (groupPlacement === 'hidden') return null;

    const showGroupGotoInPerson = Boolean(allSameRoom && userRoomId);
    const groupSenderPrefix = groupSummary?.sender_name ? `${groupSummary.sender_name}：` : '';
    const groupExcerpt = groupSummary?.has_message
      ? `${groupSenderPrefix}${groupSummary.excerpt || '[图片]'}`
      : '';
    const memberNames = enabledChars.map((c) => c.name).join('、');

    return (
      <section
        aria-labelledby={groupHeadingId}
        data-testid="phone-group-section"
        className="space-y-1.5"
      >
        <div className="flex items-center justify-between px-1">
          <h2
            id={groupHeadingId}
            className="text-[11px] font-semibold tracking-wide text-[#8C7F74] flex items-center gap-1.5"
          >
            <span>群聊</span>
            {groupPlacement === 'pinned_top' && (
              <span className="text-[10.5px] font-medium text-[#B35B3D]">· 有未读消息</span>
            )}
          </h2>
          {!allSameRoom && (
            <span className="text-[11px] text-[#9C8F84] tabular-nums">
              {enabledChars.length} 位居民
            </span>
          )}
        </div>

        <div
          className={`bg-white border rounded-2xl overflow-hidden shadow-[0_2px_10px_rgba(44,37,32,0.04)] ${
            groupUnreadCount > 0 ? 'border-[#E8C5B4]' : 'border-[#E8E0D5]'
          }`}
        >
          <div
            className={`flex items-center gap-2 transition-colors ${
              allSameRoom
                ? 'bg-[#FAF7F2]/75 hover:bg-[#F5EFE6]/70 text-[#8C7F74]'
                : groupUnreadCount > 0
                  ? 'bg-[#FFFCF9] hover:bg-[#FAF7F2]/80'
                  : 'hover:bg-[#FAF7F2]/70'
            }`}
          >
            <Link
              to="/phone/group"
              data-testid="phone-item-group"
              aria-label={
                allSameRoom
                  ? `查看${worldShortName}群聊记录（大家当前同处一室）`
                  : `进入${worldShortName}群聊`
              }
              className={`flex-1 min-w-0 ${
                showGroupGotoInPerson
                  ? 'py-3 pl-3.5 pr-1 sm:py-3.5 sm:pl-4 sm:pr-2'
                  : 'px-3.5 py-3 sm:px-4 sm:py-3.5'
              } flex items-center gap-3 text-left ${CARD_FOCUS_RING}`}
            >
              <div
                className={`w-11 h-11 rounded-2xl flex items-center justify-center shrink-0 border ${
                  allSameRoom
                    ? 'bg-[#EFEAE2] border-[#E3DBD0] text-[#9C8F84]'
                    : groupUnreadCount > 0
                      ? 'bg-[#FCEEE8] border-[#F0C8B8] text-[#B35B3D]'
                      : 'bg-[#ECF4EE] border-[#D0E3D5] text-[#456B54]'
                }`}
              >
                <Users className="w-[18px] h-[18px]" aria-hidden="true" />
              </div>

              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2 min-w-0">
                  <div className="flex items-center gap-1.5 min-w-0 flex-1">
                    <span
                      className={`font-semibold text-[15px] leading-snug truncate shrink-0 max-w-[56%] ${
                        allSameRoom ? 'text-[#5F544B]' : 'text-[#2C2520]'
                      }`}
                    >
                      {worldShortName}群聊
                    </span>
                    {allSameRoom ? (
                      <span
                        data-testid="phone-group-same-room-badge"
                        title={`就在你身边 · ${currentLoc?.room.name || '同一房间'}`}
                        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#EFE8DC] text-[#6E5F52] text-[11px] font-medium min-w-0"
                      >
                        <MapPin className="w-2.5 h-2.5 text-[#5E836D] shrink-0" aria-hidden="true" />
                        <span className="truncate">
                          同在 · {currentLoc?.room.name || '同一房间'}
                        </span>
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[11px] text-[#7B6F65] min-w-0">
                        <span aria-hidden="true" className="text-[#D4C9BC] shrink-0">
                          ·
                        </span>
                        <span className="truncate">{memberNames}</span>
                      </span>
                    )}
                  </div>

                  {groupTimeText && (
                    <time
                      dateTime={groupLastMessageAt ?? undefined}
                      className="text-[11px] leading-none text-[#9C8F84] tabular-nums whitespace-nowrap shrink-0"
                    >
                      {groupTimeText}
                    </time>
                  )}
                </div>

                <div className="mt-1 flex items-center justify-between gap-2 min-w-0">
                  <p
                    className={`text-xs leading-snug truncate min-w-0 flex-1 ${
                      groupUnreadCount > 0
                        ? 'text-[#3D332B] font-medium'
                        : groupExcerpt
                          ? 'text-[#6E6259]'
                          : 'text-[#9C8F84]'
                    }`}
                  >
                    {allSameRoom ? (
                      groupExcerpt ? (
                        <>
                          <span className="text-[#8F6B54] font-medium">群聊记录</span>
                          <span className="text-[#C7BBAE] mx-1" aria-hidden="true">
                            ·
                          </span>
                          <span>{groupExcerpt}</span>
                        </>
                      ) : (
                        '查看群聊记录 · 大家此刻同处一室'
                      )
                    ) : (
                      groupExcerpt || '和不在身边的她们一起聊'
                    )}
                  </p>

                  {groupUnreadCount > 0 ? (
                    <span
                      data-testid="phone-unread-badge-group"
                      aria-label={`${groupUnreadCount} 条未读消息`}
                      className="bg-[#dc2626] text-white font-semibold text-[11px] leading-none min-w-[20px] h-5 px-1.5 rounded-full inline-flex items-center justify-center shadow-xs tabular-nums shrink-0"
                    >
                      {formatUnreadCount(groupUnreadCount)}
                    </span>
                  ) : (
                    !showGroupGotoInPerson && (
                      <ChevronRight
                        className="w-4 h-4 text-[#C5B9AC] shrink-0"
                        aria-hidden="true"
                      />
                    )
                  )}
                </div>
              </div>
            </Link>

            {showGroupGotoInPerson && userRoomId && (
              <Link
                to={`/room/${encodeURIComponent(userRoomId)}`}
                data-testid="phone-group-goto-inperson"
                className={`mr-3 sm:mr-4 shrink-0 inline-flex items-center gap-1 px-2.5 sm:px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium whitespace-nowrap transition-colors ${FOCUS_RING}`}
              >
                <span>去当面聊</span>
                <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              </Link>
            )}
          </div>
        </div>
      </section>
    );
  };

  return (
    <div className="max-w-3xl mx-auto w-full px-3.5 sm:px-6 py-3 sm:py-5 space-y-3 sm:space-y-4">
      {/* Slim Single-Row Header */}
      <div className="flex items-center justify-between gap-2.5">
        <div className="min-w-0 flex-1">
          <h1 className="text-lg sm:text-xl font-semibold tracking-tight text-[#2C2520] flex items-center gap-2 min-w-0">
            <Smartphone
              className="w-[18px] h-[18px] sm:w-5 sm:h-5 text-[#C86D4E] shrink-0"
              aria-hidden="true"
            />
            <span className="truncate">手机消息</span>
          </h1>
          <p className="hidden sm:block text-xs text-[#7B6F65] mt-0.5 truncate">
            给不在身边的她发消息；同处一室可直接去当面聊
          </p>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => navigate('/town')}
            data-testid="phone-change-room-btn"
            title={
              currentLoc
                ? `当前位于 ${currentLoc.place.name} · ${currentLoc.room.name}，去${worldShortName}换房间`
                : `去${worldShortName}换房间`
            }
            className={`inline-flex items-center gap-1 h-9 px-2.5 rounded-xl text-xs font-medium text-[#B35B3D] hover:bg-[#FCEEE8]/80 shrink-0 whitespace-nowrap cursor-pointer transition-colors ${FOCUS_RING}`}
          >
            <MapPin className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
            <span>换房间</span>
          </button>

          <button
            type="button"
            onClick={() => void handleRefresh()}
            disabled={refreshing}
            aria-label="刷新手机消息"
            title="刷新"
            data-testid="phone-refresh-btn"
            className={`inline-flex items-center justify-center gap-1.5 h-9 w-9 sm:w-auto sm:px-3 rounded-xl bg-white border border-[#E8E0D5] hover:bg-[#FAF7F2] disabled:opacity-60 text-xs font-medium text-[#6E6259] shrink-0 whitespace-nowrap cursor-pointer transition-colors ${FOCUS_RING}`}
          >
            <RefreshCw
              className={`w-3.5 h-3.5 shrink-0 ${refreshing ? 'motion-safe:animate-spin' : ''}`}
              aria-hidden="true"
            />
            <span className="hidden sm:inline">刷新</span>
          </button>
        </div>
      </div>

      {/* Compact Single-Line Global Chat Search */}
      <search aria-label="全局聊天搜索" className="space-y-2.5">
        <form
          onSubmit={handleSearchSubmit}
          className="bg-white border border-[#E8E0D5] rounded-2xl px-2 py-1 flex items-center gap-1.5 shadow-[0_1px_6px_rgba(44,37,32,0.03)]"
        >
          <label htmlFor={searchInputId} className="visually-hidden">
            搜索跨房间与手机聊天记录
          </label>
          <Search className="w-4 h-4 text-[#9C8F84] ml-1.5 shrink-0" aria-hidden="true" />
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
            placeholder="搜索聊天记录…"
            className={`flex-1 min-w-0 bg-transparent text-base sm:text-sm leading-snug text-[#2C2520] placeholder:text-[#9C8F84] py-0.5 px-1 rounded-lg ${FOCUS_RING}`}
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
            className={`inline-flex items-center justify-center gap-1 h-8 px-3 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-60 text-white text-xs font-semibold shrink-0 whitespace-nowrap cursor-pointer transition-colors ${FOCUS_RING}`}
          >
            {searching ? (
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <span>搜索</span>
            )}
          </button>
        </form>

        {/* Focused Search Results Panel (replaces contact list while active) */}
        {hasSearched && (
          <section
            data-testid="phone-global-search-results"
            aria-label="聊天搜索结果"
            className="bg-white border border-[#E8E0D5] rounded-2xl overflow-hidden shadow-[0_4px_16px_rgba(44,37,32,0.06)]"
          >
            <div className="px-3.5 py-2.5 bg-[#FAF7F2] border-b border-[#EFE8DC] flex items-center justify-between gap-2 text-xs">
              <span aria-live="polite" className="text-[#6E6259] min-w-0 truncate">
                {searching
                  ? `正在搜索「${submittedQuery}」…`
                  : `找到 ${searchResults.length} 条包含「${submittedQuery}」的记录`}
              </span>
              <button
                type="button"
                onClick={clearSearch}
                data-testid="phone-search-clear-btn"
                className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[#B35B3D] hover:bg-[#FCEEE8]/80 font-medium shrink-0 whitespace-nowrap cursor-pointer transition-colors ${FOCUS_RING}`}
              >
                <ArrowLeft className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>返回联系人列表</span>
              </button>
            </div>

            {searching ? (
              <div className="p-6 flex items-center justify-center gap-2 text-xs text-[#8C7F74]">
                <Loader2 className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                <span>检索跨房间与手机消息中…</span>
              </div>
            ) : searchResults.length === 0 ? (
              <div className="p-6 text-center space-y-3">
                <p className="text-xs text-[#8C7F74]">
                  没有找到与「{submittedQuery}」匹配的聊天记录，换个关键词试试吧。
                </p>
                <button
                  type="button"
                  onClick={clearSearch}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E8E0D5] text-xs font-medium text-[#6E6259] cursor-pointer transition-colors ${FOCUS_RING}`}
                >
                  <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>清空搜索并返回</span>
                </button>
              </div>
            ) : (
              <ul className="divide-y divide-[#F2ECE3] max-h-[65dvh] overflow-y-auto tide-thin-scrollbar">
                {searchResults.map((item) => {
                  const targetHref = buildSearchResultLink(item);
                  const channelLabel = buildSearchChannelLabel(item, charNameMap, worldShortName);
                  const timeLabel = formatSummaryTime(item.created_at, tz);
                  return (
                    <li key={item.id}>
                      <Link
                        to={targetHref}
                        data-testid={`phone-search-result-${item.id}`}
                        className={`block px-3.5 sm:px-4 py-3 hover:bg-[#FAF7F2] transition-colors space-y-1 ${CARD_FOCUS_RING}`}
                      >
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <span className="font-semibold text-[#2C2520] truncate">
                              {item.sender_name || item.sender_id}
                            </span>
                            <span className="px-2 py-0.5 rounded-md bg-[#F4EFE6] text-[#6E6259] shrink-0">
                              {channelLabel}
                            </span>
                            {item.bookmarked && (
                              <Bookmark
                                className="w-3 h-3 text-[#C78D30] fill-[#C78D30] shrink-0"
                                aria-label="已收藏金句"
                              />
                            )}
                          </div>
                          <span className="text-[#9C8F84] tabular-nums shrink-0 whitespace-nowrap">
                            {timeLabel}
                          </span>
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

      {/* Default Inbox View (hidden while browsing search results) */}
      {!hasSearched && (
        <div className="space-y-3 sm:space-y-4">
          {/* Pinned Group Chat (when group chat has unread messages) */}
          {groupPlacement === 'pinned_top' && renderGroupSection()}

          {/* Private Contacts Section */}
          <section
            aria-labelledby={enabledChars.length > 0 ? contactsHeadingId : undefined}
            aria-label={enabledChars.length === 0 ? '私聊联系人' : undefined}
            data-testid="phone-contacts-section"
            className="space-y-1.5"
          >
            {enabledChars.length > 0 && (
              <div className="flex items-center justify-between px-1">
                <h2
                  id={contactsHeadingId}
                  className="text-[11px] font-semibold tracking-wide text-[#8C7F74]"
                >
                  私聊 · {sortedContactRows.length}
                </h2>
                {totalPrivateUnread > 0 && (
                  <span className="text-[11px] font-medium text-[#B35B3D] tabular-nums">
                    {totalPrivateUnread} 条未读
                  </span>
                )}
              </div>
            )}

            <div className="bg-white border border-[#E8E0D5] rounded-2xl overflow-hidden shadow-[0_2px_10px_rgba(44,37,32,0.04)]">
              {enabledChars.length === 0 ? (
                <div className="p-8 text-center space-y-3">
                  <p className="text-sm text-[#6E6259]">
                    {archivedChars.length > 0
                      ? '当前没有启用中的居民，可在下方「已停用封存」翻看历史聊天，或前往「角色管理」重新启用。'
                      : '还没有角色，先去「角色管理」创建第一位居民吧。'}
                  </p>
                  <button
                    type="button"
                    onClick={() => navigate('/characters')}
                    className={`px-4 py-2 rounded-xl bg-[#B35B3D] hover:bg-[#9E4B30] text-white text-xs font-semibold cursor-pointer transition-colors ${FOCUS_RING}`}
                  >
                    前往角色管理
                  </button>
                </div>
              ) : (
                <ul className="divide-y divide-[#F2ECE3]">
                  {sortedContactRows.map(
                    ({
                      character: ch,
                      sameRoom,
                      summary,
                      proactiveHit,
                      unreadCount,
                      lastMessageAt,
                      hasAttention,
                    }) => {
                      const roomLabel = ch.room_name || currentLoc?.room.name || '当前房间';
                      const locationText = formatContactLocation({
                        placeName: ch.place_name,
                        roomName: ch.room_name,
                        worldName,
                      });
                      const moodWhisper = ch.mood_whisper?.trim() || null;
                      const lastTimeText = formatSummaryTime(lastMessageAt, tz);
                      const preview = buildContactPreview({
                        sameRoom,
                        proactivePreview: proactiveHit?.preview,
                        summaryHasMessage: Boolean(summary?.has_message),
                        summarySenderType: summary?.sender_type,
                        summaryExcerpt: summary?.excerpt,
                        loadingSummaries,
                        activityText: ch.activity_text,
                        shortBio: ch.short_bio,
                      });

                      const showGotoInPerson = Boolean(sameRoom && ch.room_id);
                      const moodExpanded = Boolean(expandedMoodByChar[ch.id]);

                      return (
                        <li
                          key={ch.id}
                          className={`transition-colors ${
                            sameRoom
                              ? 'bg-[#FAF7F2]/70 hover:bg-[#F5EFE6]/70 text-[#8C7F74]'
                              : hasAttention
                                ? 'bg-[#FFFCF9] hover:bg-[#FAF7F2]/80'
                                : 'hover:bg-[#FAF7F2]/70'
                          }`}
                        >
                          <div className="flex items-center gap-2">
                            <Link
                              to={`/phone/${encodeURIComponent(ch.id)}`}
                              data-testid={`phone-item-${ch.id}`}
                              aria-label={
                                sameRoom
                                  ? `查看与 ${ch.name} 的私聊记录（当前同处一室）`
                                  : `与 ${ch.name} 手机私聊`
                              }
                              className={`flex-1 min-w-0 ${
                                showGotoInPerson
                                  ? 'py-3 pl-3.5 pr-1 sm:py-3.5 sm:pl-4 sm:pr-2'
                                  : 'px-3.5 py-3 sm:px-4 sm:py-3.5'
                              } flex items-center gap-3 text-left ${CARD_FOCUS_RING}`}
                            >
                              <div
                                className={`shrink-0 flex items-center justify-center ${
                                  sameRoom ? 'opacity-80 saturate-75' : ''
                                }`}
                              >
                                <StorybookAvatar char={ch} size={44} moodWhisper={moodWhisper} />
                              </div>

                              <div className="min-w-0 flex-1">
                                {/* Line 1: Name + Lightweight Status + Timestamp */}
                                <div className="flex items-center justify-between gap-2 min-w-0">
                                  <div className="flex items-center gap-1.5 min-w-0 flex-1">
                                    <span
                                      className={`font-semibold text-[15px] leading-snug truncate shrink-0 max-w-[48%] ${
                                        sameRoom ? 'text-[#5F544B]' : 'text-[#2C2520]'
                                      }`}
                                    >
                                      {ch.name}
                                    </span>

                                    {sameRoom ? (
                                      <span
                                        data-testid={`phone-same-room-badge-${ch.id}`}
                                        title={`就在你身边 · ${roomLabel}`}
                                        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#EFE8DC] text-[#6E5F52] text-[11px] font-medium min-w-0"
                                      >
                                        <MapPin
                                          className="w-2.5 h-2.5 text-[#5E836D] shrink-0"
                                          aria-hidden="true"
                                        />
                                        <span className="truncate">同在 · {roomLabel}</span>
                                      </span>
                                    ) : (
                                      <span className="inline-flex items-center gap-1 text-[11px] text-[#537360] min-w-0">
                                        <span aria-hidden="true" className="text-[#D4C9BC] shrink-0">
                                          ·
                                        </span>
                                        <span className="truncate">{locationText}</span>
                                      </span>
                                    )}

                                    {proactiveHit && (
                                      <span
                                        data-testid={`phone-proactive-badge-${ch.id}`}
                                        className="inline-flex items-center px-1.5 py-0.5 rounded bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-semibold leading-none shrink-0 whitespace-nowrap"
                                      >
                                        主动发来
                                      </span>
                                    )}

                                    {moodWhisper && (
                                      <span
                                        data-testid={`phone-mood-${ch.id}`}
                                        className="hidden sm:inline-flex items-center gap-0.5 text-[11px] text-[#A45035]/90 max-w-[130px] shrink-0"
                                        title={moodWhisper}
                                      >
                                        <Sparkles className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                                        <span className="truncate">{moodWhisper}</span>
                                      </span>
                                    )}
                                  </div>

                                  {lastTimeText && (
                                    <time
                                      dateTime={lastMessageAt ?? undefined}
                                      className="text-[11px] leading-none text-[#9C8F84] tabular-nums whitespace-nowrap shrink-0"
                                    >
                                      {lastTimeText}
                                    </time>
                                  )}
                                </div>

                                {/* Line 2: Clean Single-Line Preview + Unread Badge / Chevron */}
                                <div className="mt-1 flex items-center justify-between gap-2 min-w-0">
                                  <p
                                    className={`text-xs leading-snug truncate min-w-0 flex-1 ${
                                      hasAttention
                                        ? 'text-[#3D332B] font-medium'
                                        : preview.isMutedFallback
                                          ? 'text-[#9C8F84]'
                                          : 'text-[#6E6259]'
                                    }`}
                                  >
                                    {preview.prefix ? (
                                      <>
                                        <span className="text-[#8F6B54] font-medium">
                                          {preview.prefix}
                                        </span>
                                        <span className="text-[#C7BBAE] mx-1" aria-hidden="true">
                                          ·
                                        </span>
                                        <span>{preview.text}</span>
                                      </>
                                    ) : (
                                      preview.text
                                    )}
                                  </p>

                                  {unreadCount > 0 ? (
                                    <span
                                      data-testid={`phone-unread-badge-${ch.id}`}
                                      aria-label={`${unreadCount} 条未读消息`}
                                      className="bg-[#dc2626] text-white font-semibold text-[11px] leading-none min-w-[20px] h-5 px-1.5 rounded-full inline-flex items-center justify-center shadow-xs tabular-nums shrink-0"
                                    >
                                      {formatUnreadCount(unreadCount)}
                                    </span>
                                  ) : (
                                    !showGotoInPerson && (
                                      <ChevronRight
                                        className="w-4 h-4 text-[#C5B9AC] shrink-0"
                                        aria-hidden="true"
                                      />
                                    )
                                  )}
                                </div>
                              </div>
                            </Link>

                            {showGotoInPerson && ch.room_id && (
                              <Link
                                to={`/room/${encodeURIComponent(ch.room_id)}`}
                                data-testid={`phone-goto-inperson-${ch.id}`}
                                className={`mr-3 sm:mr-4 shrink-0 inline-flex items-center gap-1 px-2.5 sm:px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium whitespace-nowrap transition-colors ${FOCUS_RING}`}
                              >
                                <span>去当面聊</span>
                                <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              </Link>
                            )}
                          </div>

                          {/* Mobile-visible tappable mood_whisper badge (sibling outside <Link> for valid HTML) */}
                          {moodWhisper && (
                            <div className="sm:hidden px-3.5 pb-2.5 pl-[68px] min-w-0">
                              <button
                                type="button"
                                data-testid={`phone-mood-mobile-${ch.id}`}
                                aria-expanded={moodExpanded}
                                onClick={() =>
                                  setExpandedMoodByChar((prev) => ({
                                    ...prev,
                                    [ch.id]: !prev[ch.id],
                                  }))
                                }
                                className={`max-w-full inline-flex items-start gap-1.5 px-2.5 py-1 rounded-xl bg-[#FFF5EE] hover:bg-[#FCE9DD] border border-[#F3D8CC] text-[11px] text-[#9A4B32] text-left cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
                              >
                                <Sparkles
                                  className="w-3 h-3 text-[#C86D4E] mt-0.5 shrink-0"
                                  aria-hidden="true"
                                />
                                <span
                                  className={
                                    moodExpanded
                                      ? 'leading-relaxed break-words'
                                      : 'truncate max-w-[230px]'
                                  }
                                >
                                  {moodWhisper}
                                </span>
                              </button>
                            </div>
                          )}
                        </li>
                      );
                    },
                  )}
                </ul>
              )}
            </div>
          </section>

          {/* Standalone Group Chat Section (when no unread group messages) */}
          {groupPlacement === 'separate_section' && renderGroupSection()}

          {/* Collapsible Archived Characters Entry (Read-Only History Browse) */}
          {archivedChars.length > 0 && (
            <details
              data-testid="phone-archived-section"
              className="group bg-[#FAF8F4] border border-[#E3DBD0] rounded-2xl overflow-hidden shadow-[0_1px_6px_rgba(44,37,32,0.03)]"
            >
              <summary
                data-testid="phone-archived-summary"
                className={`list-none [&::-webkit-details-marker]:hidden flex items-center gap-2 min-h-11 px-3.5 sm:px-4 py-2.5 text-xs font-semibold text-[#594F46] hover:bg-[#F3EFE8] cursor-pointer select-none motion-safe:transition-colors ${CARD_FOCUS_RING}`}
              >
                <ChevronRight
                  className="w-4 h-4 text-[#7A6E63] shrink-0 motion-safe:transition-transform group-open:rotate-90"
                  aria-hidden="true"
                />
                <PauseCircle className="w-3.5 h-3.5 text-[#7A6E63] shrink-0" aria-hidden="true" />
                <span className="min-w-0 flex-1 truncate">
                  {formatPhoneArchivedSummary(archivedChars.length)}
                </span>
              </summary>

              <ul
                aria-label="已停用封存居民的历史聊天"
                className="divide-y divide-[#EDE6DC] border-t border-[#EAE2D6] bg-white"
              >
                {archivedChars.map((ch) => {
                  const dmRoomKey = normalizePhoneRoomKey(`phone:dm:${ch.id}`);
                  const summary = summariesByRoomKey[dmRoomKey];
                  const lastTimeText = formatSummaryTime(
                    summary?.has_message ? summary.created_at : null,
                    tz,
                  );
                  const excerpt = summary?.has_message
                    ? summary.sender_type === 'user'
                      ? `你：${summary.excerpt || '[图片]'}`
                      : summary.excerpt || '[图片]'
                    : CHARACTER_ARCHIVE_COPY.phoneArchivedSubtext;

                  return (
                    <li key={ch.id} className="hover:bg-[#FAF7F2]/80 transition-colors">
                      <Link
                        to={`/phone/${encodeURIComponent(ch.id)}`}
                        data-testid={`phone-archived-item-${ch.id}`}
                        aria-label={`翻看与 ${ch.name} 的历史聊天记录（已停用封存，只读）`}
                        className={`px-3.5 py-3 sm:px-4 sm:py-3.5 flex items-center gap-3 text-left ${CARD_FOCUS_RING}`}
                      >
                        <div className="shrink-0 opacity-80 grayscale-[20%]">
                          <StorybookAvatar char={ch} size={40} showMoodDot={false} />
                        </div>

                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-2 min-w-0">
                            <div className="flex items-center gap-1.5 min-w-0 flex-1">
                              <span className="font-semibold text-sm text-[#4A413A] truncate">
                                {ch.name}
                              </span>
                              <span className="inline-flex items-center px-1.5 py-0.5 rounded-md bg-[#EAE4DA] text-[#594F46] text-[10px] font-medium leading-none shrink-0">
                                {CHARACTER_ARCHIVE_COPY.archivedCompactBadge}
                              </span>
                            </div>
                            {lastTimeText && (
                              <time
                                dateTime={summary?.created_at ?? undefined}
                                className="text-[11px] leading-none text-[#6E6259] tabular-nums whitespace-nowrap shrink-0"
                              >
                                {lastTimeText}
                              </time>
                            )}
                          </div>
                          <p className="mt-1 text-xs text-[#6E6259] leading-snug truncate">
                            {excerpt}
                          </p>
                        </div>

                        <ChevronRight
                          className="w-4 h-4 text-[#B9AEA1] shrink-0"
                          aria-hidden="true"
                        />
                      </Link>
                    </li>
                  );
                })}
              </ul>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
