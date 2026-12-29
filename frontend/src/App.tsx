import { Suspense, lazy, useEffect } from 'react';
import {
  BrowserRouter,
  Navigate,
  Route,
  Routes,
  useNavigate,
  useSearchParams,
} from 'react-router-dom';
import { Layout } from './components/Layout';
import { LoginGate } from './components/LoginGate';
import { normalizeCharacterTransit } from './lib/api';
import { parseCharacterEnabledChangedEvent } from './lib/characterArchive';
import {
  isNativeCapacitor,
  registerDeepLinkListener,
  syncNativePushCredentials,
} from './lib/nativePush';
import { installGlobalProactivePushBridge } from './lib/proactiveBridge';
import { isStaleTownEventTs } from './lib/townEventHelpers';
import {
  parseWalkCancelledPayload,
  shouldClearMovedNoticeOnWalkCancelled,
} from './lib/transitNotice';
import { isWalkIdTombstoned } from './lib/transitPhase';
import {
  NIGHT_UI_FOLLOW_STORAGE_KEY,
  TOD_STORAGE_KEY,
  readNightUiFollowEnabled,
  readStoredTodChoice,
} from './lib/worldThemes';
import { townWs } from './lib/ws';
import { useAppStore } from './stores/appStore';

const TownMapPage = lazy(() =>
  import('./pages/TownMapPage').then((m) => ({ default: m.TownMapPage })),
);
const ChatRoomPage = lazy(() =>
  import('./pages/ChatRoomPage').then((m) => ({ default: m.ChatRoomPage })),
);
const PhoneListPage = lazy(() =>
  import('./pages/PhoneListPage').then((m) => ({ default: m.PhoneListPage })),
);
const CharactersPage = lazy(() =>
  import('./pages/CharactersPage').then((m) => ({ default: m.CharactersPage })),
);
const GalleryPage = lazy(() =>
  import('./pages/GalleryPage').then((m) => ({ default: m.GalleryPage })),
);
const MemoirPage = lazy(() => import('./pages/MemoirPage'));
const KnowledgePage = lazy(() =>
  import('./pages/KnowledgePage').then((m) => ({ default: m.KnowledgePage })),
);
const PromptInspectorPage = lazy(() =>
  import('./pages/PromptInspectorPage').then((m) => ({ default: m.PromptInspectorPage })),
);
const ProvidersSettingsPage = lazy(() =>
  import('./pages/ProvidersSettingsPage').then((m) => ({ default: m.ProvidersSettingsPage })),
);
const KeepAliveHealthPage = lazy(() =>
  import('./pages/KeepAliveHealthPage').then((m) => ({ default: m.KeepAliveHealthPage })),
);

function RouteSkeleton() {
  return (
    <div
      data-testid="route-loading-fallback"
      role="progressbar"
      aria-label="页面加载中"
      className="max-w-5xl mx-auto w-full px-4 sm:px-6 py-8 space-y-4"
    >
      <div className="h-7 w-40 rounded-xl bg-[#EFE8DC] motion-safe:animate-pulse" />
      <div className="rounded-3xl bg-white border border-[#E8E0D5] p-6 space-y-3 shadow-[0_2px_14px_rgba(44,37,32,0.03)]">
        <div className="h-4 w-1/3 rounded-lg bg-[#F2ECE3] motion-safe:animate-pulse" />
        <div className="h-32 w-full rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div className="h-20 rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
          <div className="h-20 rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
        </div>
      </div>
    </div>
  );
}

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function isValidIsoDate(val: string | null | undefined): val is string {
  if (!val || !ISO_DATE_RE.test(val)) return false;
  const [y, m, d] = val.split('-').map((n) => Number.parseInt(n, 10));
  if (m < 1 || m > 12 || d < 1 || d > 31) return false;
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
}

function WardrobeRedirect() {
  const [searchParams] = useSearchParams();
  const charId = searchParams.get('character_id')?.trim();
  const target = charId
    ? `/characters?character_id=${encodeURIComponent(charId)}&section=wardrobe`
    : '/characters?section=wardrobe';
  return <Navigate to={target} replace />;
}

function ScheduleRedirect() {
  const [searchParams] = useSearchParams();
  const rawTab = searchParams.get('tab')?.trim().toLowerCase() ?? '';
  const charParam = searchParams.get('char')?.trim() || '';
  const characterIdParam = searchParams.get('character_id')?.trim() || '';

  if (
    rawTab === 'backstage' ||
    rawTab === 'diary' ||
    rawTab === 'timeline' ||
    rawTab === 'bookmarks'
  ) {
    const nextParams = new URLSearchParams();
    nextParams.set('tab', rawTab);
    const charId = charParam || characterIdParam;
    if (charId) {
      nextParams.set('char', charId);
    }
    return <Navigate to={`/memoir?${nextParams.toString()}`} replace />;
  }

  const nextParams = new URLSearchParams();
  nextParams.set('section', 'schedule');
  const charId = characterIdParam || charParam;
  if (charId) {
    nextParams.set('character_id', charId);
  }
  const rawDate = searchParams.get('date')?.trim() ?? '';
  if (isValidIsoDate(rawDate)) {
    nextParams.set('date', rawDate);
  }
  return <Navigate to={`/characters?${nextParams.toString()}`} replace />;
}

function AppShell() {
  const navigate = useNavigate();
  const authStatus = useAppStore((s) => s.authStatus);
  const systemTimezone = useAppStore((s) => s.systemConfig?.system_timezone);
  const checkAuth = useAppStore((s) => s.checkAuth);
  const setTodChoice = useAppStore((s) => s.setTodChoice);
  const setNightUiFollowEnabled = useAppStore((s) => s.setNightUiFollowEnabled);
  const syncEffectiveTod = useAppStore((s) => s.syncEffectiveTod);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const resetTransitSeqWatermarksOnReconnect = useAppStore(
    (s) => s.resetTransitSeqWatermarksOnReconnect,
  );
  const setMovedNotice = useAppStore((s) => s.setMovedNotice);
  const setCharacterTransit = useAppStore((s) => s.setCharacterTransit);
  const clearCharacterTransit = useAppStore((s) => s.clearCharacterTransit);
  const pushToast = useAppStore((s) => s.pushToast);
  const incrementBackstageUnread = useAppStore((s) => s.incrementBackstageUnread);
  const incrementDiaryUnread = useAppStore((s) => s.incrementDiaryUnread);

  useEffect(() => {
    const cleanup = installGlobalProactivePushBridge();
    return () => {
      if (typeof cleanup === 'function') {
        cleanup();
      }
    };
  }, []);

  useEffect(() => {
    void checkAuth();
  }, [checkAuth]);

  // Global time-of-day & night-mode synchronization:
  // - 60s ticker so crossing 20:00 / 05:00 transitions UI automatically on any page
  // - visibilitychange so mobile/PWA resume after background sleep refreshes sky/theme immediately
  // - storage event so TOD choice & night-UI-follow toggle stay synced across tabs
  useEffect(() => {
    const timerId = window.setInterval(() => {
      syncEffectiveTod();
    }, 60_000);

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        syncEffectiveTod();
      }
    };

    const handleStorage = (event: StorageEvent) => {
      if (event.storageArea && event.storageArea !== window.localStorage) return;
      if (event.key === TOD_STORAGE_KEY || event.key === null) {
        const nextChoice = readStoredTodChoice();
        if (useAppStore.getState().todChoice !== nextChoice) {
          setTodChoice(nextChoice);
        } else {
          syncEffectiveTod();
        }
      }
      if (event.key === NIGHT_UI_FOLLOW_STORAGE_KEY || event.key === null) {
        const nextFollow = readNightUiFollowEnabled();
        if (useAppStore.getState().nightUiFollowEnabled !== nextFollow) {
          setNightUiFollowEnabled(nextFollow);
        } else {
          syncEffectiveTod();
        }
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    window.addEventListener('storage', handleStorage);
    return () => {
      window.clearInterval(timerId);
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      window.removeEventListener('storage', handleStorage);
    };
  }, [setTodChoice, setNightUiFollowEnabled, syncEffectiveTod]);

  useEffect(() => {
    if (systemTimezone) {
      syncEffectiveTod();
    }
  }, [systemTimezone, syncEffectiveTod]);

  useEffect(() => {
    if (authStatus !== 'authenticated') {
      townWs.disconnect();
      return;
    }

    townWs.connect();
    const unsubReconnect = townWs.onReconnect(() => {
      resetTransitSeqWatermarksOnReconnect();
      void refreshWorld();
    });
    const unsubscribe = townWs.subscribe((msg) => {
      switch (msg.type) {
        case 'character.walking': {
          const transit = normalizeCharacterTransit(msg);
          if (!transit) break;
          const preState = useAppStore.getState();
          const instanceChanged =
            Boolean(transit.transit_instance_id) &&
            transit.transit_instance_id !== preState.lastTransitInstanceId;
          if (!instanceChanged && isWalkIdTombstoned(preState.endedWalkTombstones, transit.walk_id)) {
            break;
          }
          setCharacterTransit(transit);
          const effectiveTransit =
            useAppStore.getState().transitsByChar[transit.character_id];
          // If the store rejected this packet as stale (older transit_seq / older walk_id),
          // do not overwrite movedNotice with the rejected stale walk.
          if (!effectiveTransit || (transit.walk_id && effectiveTransit.walk_id !== transit.walk_id)) {
            break;
          }
          const charName =
            effectiveTransit.character_name ||
            useAppStore.getState().characters.find((c) => c.id === effectiveTransit.character_id)?.name ||
            '她';
          setMovedNotice({
            character_id: effectiveTransit.character_id,
            character_name: charName,
            from_room_id: effectiveTransit.from_room_id,
            from_room_name: effectiveTransit.from_room_name || undefined,
            to_room_id: effectiveTransit.to_room_id,
            to_room_name: effectiveTransit.to_room_name || undefined,
            to_place_id: effectiveTransit.to_place_id || undefined,
            to_place_name: effectiveTransit.to_place_name || undefined,
            reason: typeof msg.reason === 'string' && msg.reason ? msg.reason : undefined,
            walk_id: effectiveTransit.walk_id || undefined,
            is_walking: true,
            arrive_at: effectiveTransit.arrive_at,
            duration_ms: effectiveTransit.duration_ms,
            phase: effectiveTransit.phase,
            dress_ends_at: effectiveTransit.dress_ends_at,
            dress_label: effectiveTransit.dress_label,
            timeline_revision: effectiveTransit.timeline_revision,
            transit_seq: effectiveTransit.transit_seq,
            owner_token: effectiveTransit.owner_token,
            transit_instance_id: effectiveTransit.transit_instance_id,
            hops: effectiveTransit.hops,
            timestamp: Date.now(),
          });
          break;
        }
        case 'character.walk_cancelled': {
          const parsed = parseWalkCancelledPayload(msg);
          if (!parsed) {
            console.warn('[transit] ignored invalid walk_cancelled payload:', {
              character_id: msg.character_id,
              walk_id: msg.walk_id,
            });
            break;
          }
          const transitSeq =
            typeof msg.transit_seq === 'number' &&
            Number.isFinite(msg.transit_seq) &&
            msg.transit_seq >= 1
              ? Math.round(msg.transit_seq)
              : undefined;
          const transitInstanceId =
            typeof msg.transit_instance_id === 'string' && msg.transit_instance_id.trim()
              ? msg.transit_instance_id.trim()
              : undefined;
          clearCharacterTransit(parsed.characterId, {
            walkId: parsed.walkId,
            transitSeq,
            transitInstanceId,
          });
          if (shouldClearMovedNoticeOnWalkCancelled(useAppStore.getState().movedNotice, parsed)) {
            setMovedNotice(null);
          }
          void refreshWorld();
          break;
        }
        case 'character.moved': {
          const charId = typeof msg.character_id === 'string' ? msg.character_id.trim() : '';
          const walkId =
            typeof msg.walk_id === 'string' && msg.walk_id.trim()
              ? msg.walk_id.trim()
              : undefined;
          const transitSeq =
            typeof msg.transit_seq === 'number' &&
            Number.isFinite(msg.transit_seq) &&
            msg.transit_seq >= 1
              ? Math.round(msg.transit_seq)
              : undefined;
          const transitInstanceId =
            typeof msg.transit_instance_id === 'string' && msg.transit_instance_id.trim()
              ? msg.transit_instance_id.trim()
              : undefined;
          if (charId) {
            clearCharacterTransit(charId, { walkId, transitSeq, transitInstanceId });
          }
          const rawName = typeof msg.character_name === 'string' ? msg.character_name.trim() : '';
          const charName =
            rawName ||
            (charId ? useAppStore.getState().characters.find((c) => c.id === charId)?.name : undefined) ||
            '她';
          const toRoomId =
            typeof msg.final_room_id === 'string' && msg.final_room_id.trim()
              ? msg.final_room_id.trim()
              : typeof msg.to_room_id === 'string'
                ? msg.to_room_id.trim()
                : '';
          if (charId && toRoomId) {
            const hopsVal =
              typeof msg.hops === 'number' && Number.isFinite(msg.hops)
                ? Math.round(msg.hops)
                : undefined;
            setMovedNotice({
              character_id: charId,
              character_name: charName,
              from_room_id: typeof msg.from_room_id === 'string' ? msg.from_room_id : null,
              from_room_name:
                typeof msg.from_room_name === 'string' && msg.from_room_name
                  ? msg.from_room_name
                  : undefined,
              to_room_id: toRoomId,
              to_place_id:
                typeof msg.to_place_id === 'string' && msg.to_place_id
                  ? msg.to_place_id
                  : undefined,
              to_place_name: typeof msg.to_place_name === 'string' ? msg.to_place_name : undefined,
              to_room_name: typeof msg.to_room_name === 'string' ? msg.to_room_name : undefined,
              reason: typeof msg.reason === 'string' ? msg.reason : undefined,
              walk_id: walkId,
              is_walking: false,
              via_walk: typeof msg.via_walk === 'boolean' ? msg.via_walk : undefined,
              hops: hopsVal,
              timestamp: Date.now(),
            });
          }
          void refreshWorld();
          break;
        }
        case 'character.enabled_changed': {
          const parsed = parseCharacterEnabledChangedEvent(msg);
          if (parsed && !parsed.enabled) {
            clearCharacterTransit(parsed.characterId);
            if (useAppStore.getState().movedNotice?.character_id === parsed.characterId) {
              setMovedNotice(null);
            }
          }
          void refreshWorld({ immediate: true });
          break;
        }
        case 'schedule.updated':
        case 'map.updated':
        case 'user.moved':
        case 'outfit.updated':
        case 'wardrobe.updated': {
          void refreshWorld();
          break;
        }
        case 'character.woke_up': {
          void refreshWorld();
          if (isStaleTownEventTs(msg.ts)) break;
          const charId = typeof msg.character_id === 'string' ? msg.character_id.trim() : '';
          const rawName = typeof msg.character_name === 'string' ? msg.character_name.trim() : '';
          const charName =
            rawName ||
            (charId
              ? useAppStore.getState().characters.find((c) => c.id === charId)?.name
              : undefined) ||
            '';
          if (charName) {
            const rawUnread =
              typeof msg.unread_count === 'number'
                ? msg.unread_count
                : typeof msg.unread_count === 'string' && msg.unread_count.trim() !== ''
                  ? Number(msg.unread_count)
                  : 0;
            const unreadCount = Number.isFinite(rawUnread)
              ? Math.max(0, Math.floor(rawUnread))
              : 0;
            const catchingUp = msg.catching_up === true;
            const unreadRooms = Array.isArray(msg.unread_rooms)
              ? msg.unread_rooms
                  .map((r) => (typeof r === 'string' ? r.trim() : ''))
                  .filter(Boolean)
              : [];
            const onlyGroupUnread =
              unreadCount > 0 && unreadRooms.length === 1 && unreadRooms[0] === 'phone:group';
            const message =
              unreadCount > 0 && catchingUp
                ? `${charName} 刚刚醒来，正在查看你留下的 ${unreadCount} 条手机消息…`
                : unreadCount > 0
                  ? `${charName} 刚刚醒来，看到了你留下的 ${unreadCount} 条手机消息`
                  : `${charName}刚刚醒来了`;
            const actionTo = onlyGroupUnread
              ? '/phone/group'
              : charId
                ? `/phone/${encodeURIComponent(charId)}`
                : undefined;
            const actionLabel = actionTo ? (unreadCount > 0 ? '去看看' : '去发消息') : undefined;
            pushToast({
              type: 'info',
              message,
              actionLabel,
              actionTo,
            });
          }
          break;
        }
        case 'backstage.created': {
          incrementBackstageUnread();
          if (isStaleTownEventTs(msg.ts)) break;
          const placeName = typeof msg.place_name === 'string' ? msg.place_name.trim() : '';
          const roomName = typeof msg.room_name === 'string' ? msg.room_name.trim() : '';
          const where =
            placeName && roomName ? `${placeName}·${roomName}` : roomName || placeName;
          pushToast({
            type: 'info',
            message: where
              ? `小镇在「${where}」发生了一场新的幕后小剧场`
              : '小镇里发生了一场新的幕后小剧场',
            actionLabel: '去看看',
            actionTo: '/memoir?tab=backstage',
          });
          break;
        }
        case 'diary.created': {
          incrementDiaryUnread();
          if (isStaleTownEventTs(msg.ts)) break;
          const charId = typeof msg.character_id === 'string' ? msg.character_id.trim() : '';
          const rawName = typeof msg.character_name === 'string' ? msg.character_name.trim() : '';
          const charName =
            rawName ||
            useAppStore.getState().characters.find((c) => c.id === charId)?.name ||
            '她';
          pushToast({
            type: 'info',
            message: `${charName}写下了一篇新的今日日记`,
            actionLabel: '去阅读',
            actionTo: charId
              ? `/memoir?tab=diary&char=${encodeURIComponent(charId)}`
              : '/memoir?tab=diary',
          });
          break;
        }
        default:
          break;
      }
    });

    return () => {
      unsubReconnect();
      unsubscribe();
      townWs.disconnect();
    };
  }, [
    authStatus,
    refreshWorld,
    resetTransitSeqWatermarksOnReconnect,
    setMovedNotice,
    setCharacterTransit,
    clearCharacterTransit,
    pushToast,
    incrementBackstageUnread,
    incrementDiaryUnread,
  ]);

  useEffect(() => {
    if (authStatus !== 'authenticated') {
      return;
    }
    return registerDeepLinkListener(({ path }) => {
      navigate(path);
    });
  }, [authStatus, navigate]);

  useEffect(() => {
    if (authStatus !== 'authenticated' || !isNativeCapacitor()) {
      return;
    }
    void syncNativePushCredentials({ onlyIfRunningOrError: true });
  }, [authStatus]);

  // Fail-closed gate: never mount protected routes until authenticated
  if (authStatus !== 'authenticated') {
    return <LoginGate />;
  }

  return (
    <Layout>
      <Suspense fallback={<RouteSkeleton />}>
        <Routes>
          <Route path="/" element={<TownMapPage />} />
          <Route path="/town" element={<TownMapPage />} />
          <Route path="/town/:placeId" element={<TownMapPage />} />
          <Route path="/room/:roomId" element={<ChatRoomPage mode="in_person" />} />
          <Route path="/phone" element={<PhoneListPage />} />
          <Route path="/phone/:target" element={<ChatRoomPage mode="phone" />} />
          <Route path="/schedule" element={<ScheduleRedirect />} />
          <Route path="/characters" element={<CharactersPage />} />
          <Route path="/wardrobe" element={<WardrobeRedirect />} />
          <Route path="/gallery" element={<GalleryPage />} />
          <Route path="/memoir" element={<MemoirPage />} />
          <Route path="/knowledge" element={<KnowledgePage />} />
          <Route path="/prompt" element={<PromptInspectorPage />} />
          <Route path="/settings" element={<ProvidersSettingsPage />} />
          <Route path="/keepalive" element={<KeepAliveHealthPage />} />
          <Route path="/keep-alive" element={<Navigate to="/keepalive" replace />} />
          <Route path="*" element={<Navigate to="/town" replace />} />
        </Routes>
      </Suspense>
    </Layout>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <AppShell />
    </BrowserRouter>
  );
}

export default App;
