import { create } from 'zustand';
import {
  ApiError,
  api,
  getApiBase,
  isCapacitorNative,
  isCharacterTransitExpired,
  normalizeWorldSummary,
  setUnauthorizedHandler,
} from '../lib/api';
import type {
  Character,
  CharacterMovedNotice,
  CharacterTransit,
  SystemConfig,
  ToastItem,
  TownPlace,
  WorldSummary,
} from '../lib/types';
import { listWorlds } from '../lib/worldApi';
import { applyWorldThemeToDocument } from '../lib/worldThemes';
import { townWs } from '../lib/ws';

export type AuthStatus = 'checking' | 'unauthenticated' | 'authenticated';
export type ToastTone = ToastItem['type'];

export interface PushToastOptions {
  code?: string;
  actionLabel?: string;
  actionTo?: string;
  durationMs?: number;
}

export type PushToastInput = Omit<ToastItem, 'id'>;

export interface PushToastFn {
  (toast: PushToastInput): void;
  (text: string, tone?: ToastTone, opts?: PushToastOptions): void;
}

export interface CharacterTransitSyncItem {
  id?: string;
  character_id?: string;
  transit?: CharacterTransit | null;
}

interface AppState {
  authStatus: AuthStatus;
  authCheckedOnce: boolean;
  bootstrapLoaded: boolean;
  bootstrapLoading: boolean;
  bootstrapError: string | null;

  systemConfig: SystemConfig | null;
  activeWorld: WorldSummary | null;
  worlds: WorldSummary[];
  places: TownPlace[];
  userRoomId: string | null;
  characters: Character[];
  transitsByChar: Record<string, CharacterTransit>;

  unreadPhoneCount: number;
  /** Per-channel unread counts keyed by canonical room_key (`phone:dm:<charId>` / `phone:group`). */
  unreadPhoneByRoom: Record<string, number>;
  /** Alias kept synchronized with `unreadPhoneByRoom` (keyed by canonical `room_key`). */
  unreadPhoneByChar: Record<string, number>;
  phoneUnreadLoaded: boolean;
  unreadBackstageCount: number;
  unreadDiaryCount: number;
  unreadJournalCount: number;

  toasts: ToastItem[];
  movedNotice: CharacterMovedNotice | null;

  checkAuth: () => Promise<void>;
  setAuthenticated: () => Promise<void>;
  logout: () => Promise<void>;
  loadBootstrap: (force?: boolean) => Promise<void>;
  loadWorlds: () => Promise<void>;
  setActiveWorld: (world: WorldSummary | null) => void;
  refreshWorld: (opts?: { immediate?: boolean }) => Promise<void>;
  moveUserToRoom: (roomId: string) => Promise<void>;

  refreshPhoneUnread: (opts?: { force?: boolean }) => Promise<void>;
  markPhoneChannelRead: (roomKey: string, upToSeq?: number) => Promise<void>;
  incrementPhoneUnread: (roomKey: string, delta?: number) => void;
  clearPhoneUnread: (roomKey?: string) => void;
  incrementBackstageUnread: () => void;
  incrementDiaryUnread: () => void;
  clearBackstageUnread: () => void;
  clearDiaryUnread: () => void;
  incrementJournalUnread: () => void;
  clearJournalUnread: () => void;

  pushToast: PushToastFn;
  pushApiError: (err: unknown, fallbackMessage?: string) => void;
  pauseToast: (id: string) => void;
  resumeToast: (id: string) => void;
  dismissToast: (id: string) => void;
  setMovedNotice: (notice: CharacterMovedNotice | null) => void;
  setCharacterTransit: (transit: CharacterTransit) => void;
  clearCharacterTransit: (characterId: string) => void;
  syncTransitsFromCharacters: (chars: CharacterTransitSyncItem[]) => void;
}

const REFRESH_WORLD_DEBOUNCE_MS = 250;
const PHONE_UNREAD_MIN_INTERVAL_MS = 1500;

interface ToastTimerEntry {
  initialDurationMs: number;
  remainingMs: number;
  startedAt: number | null;
  timerId: ReturnType<typeof setTimeout> | null;
  paused: boolean;
}

let toastSeq = 0;
const toastTimers = new Map<string, ToastTimerEntry>();

function clearToastTimer(id: string): void {
  const entry = toastTimers.get(id);
  if (!entry) return;
  if (entry.timerId !== null) {
    clearTimeout(entry.timerId);
    entry.timerId = null;
  }
  toastTimers.delete(id);
}

let refreshDebounceTimer: ReturnType<typeof setTimeout> | null = null;
let refreshWaiters: Array<() => void> = [];
let inflightWorldRefresh: Promise<void> | null = null;
let rerunWorldRefreshQueued = false;

let inflightPhoneUnreadRefresh: Promise<void> | null = null;
let lastPhoneUnreadRefreshAt = 0;
let phoneUnreadMutationEpoch = 0;
let inflightPhoneReadCount = 0;
let rerunPhoneUnreadQueued = false;
const phoneRoomMutationEpoch = new Map<string, number>();

function bumpPhoneRoomEpoch(roomKey: string): number {
  phoneUnreadMutationEpoch += 1;
  phoneRoomMutationEpoch.set(roomKey, phoneUnreadMutationEpoch);
  return phoneUnreadMutationEpoch;
}

/** Normalize phone channel key to canonical room_key (`phone:dm:<charId>` or `phone:group`). */
export function normalizePhoneRoomKey(rawKey: string): string {
  const cleaned = rawKey.trim();
  if (!cleaned) return '';
  if (cleaned === 'phone:group' || cleaned === 'group') return 'phone:group';
  if (cleaned.startsWith('phone:dm:')) {
    const suffix = cleaned.slice('phone:dm:'.length).trim();
    return suffix ? `phone:dm:${suffix}` : '';
  }
  return `phone:dm:${cleaned}`;
}

function sumUnreadMap(map: Record<string, number>): number {
  let total = 0;
  for (const val of Object.values(map)) {
    if (typeof val === 'number' && val > 0) total += val;
  }
  return total;
}

function resolveRefreshWaiters(waiters: Array<() => void>): void {
  for (const resolve of waiters) {
    try {
      resolve();
    } catch {
      // ignore
    }
  }
}

function cancelPendingWorldRefresh(): void {
  if (refreshDebounceTimer !== null) {
    clearTimeout(refreshDebounceTimer);
    refreshDebounceTimer = null;
  }
  rerunWorldRefreshQueued = false;
  if (refreshWaiters.length > 0) {
    resolveRefreshWaiters(refreshWaiters.splice(0));
  }
}

function isSameTransit(a: CharacterTransit | undefined, b: CharacterTransit): boolean {
  if (!a) return false;
  return (
    a.walk_id === b.walk_id &&
    a.character_id === b.character_id &&
    a.from_room_id === b.from_room_id &&
    a.to_room_id === b.to_room_id &&
    a.started_at === b.started_at &&
    a.arrive_at === b.arrive_at &&
    a.duration_ms === b.duration_ms &&
    a.hops === b.hops &&
    a.waypoints.length === b.waypoints.length
  );
}

function stabilizeTransitAnchor(
  existing: CharacterTransit | undefined,
  incoming: CharacterTransit,
  nowMs: number,
): CharacterTransit {
  if (
    existing &&
    existing.walk_id &&
    existing.walk_id === incoming.walk_id &&
    !isCharacterTransitExpired(existing, undefined, nowMs)
  ) {
    return {
      ...incoming,
      started_at: existing.started_at,
      arrive_at: existing.arrive_at,
    };
  }
  return incoming;
}

function mergeTransitsFromCharacters(
  prev: Record<string, CharacterTransit>,
  chars: CharacterTransitSyncItem[],
  nowMs = Date.now(),
): Record<string, CharacterTransit> {
  const next: Record<string, CharacterTransit> = {};
  let changed = false;

  for (const [charId, transit] of Object.entries(prev)) {
    if (isCharacterTransitExpired(transit, undefined, nowMs)) {
      changed = true;
      continue;
    }
    next[charId] = transit;
  }

  for (const item of chars) {
    if (!item || typeof item !== 'object') continue;
    const charId =
      typeof item.character_id === 'string' && item.character_id.trim()
        ? item.character_id.trim()
        : typeof item.id === 'string' && item.id.trim()
          ? item.id.trim()
          : '';
    if (!charId) continue;

    const incoming = item.transit;
    if (incoming && !isCharacterTransitExpired(incoming, undefined, nowMs)) {
      const stabilized = stabilizeTransitAnchor(next[charId], incoming, nowMs);
      if (!isSameTransit(next[charId], stabilized)) {
        next[charId] = stabilized;
        changed = true;
      }
    } else {
      if (incoming) {
        console.warn('[transit] dropped expired transit', {
          source: 'syncTransitsFromCharacters',
          character_id: charId,
          walk_id: incoming.walk_id,
          arrive_at: incoming.arrive_at,
        });
      }
      if (charId in next) {
        delete next[charId];
        changed = true;
      }
    }
  }

  return changed ? next : prev;
}

export const useAppStore = create<AppState>((set, get) => {
  const handleAuthLost = () => {
    cancelPendingWorldRefresh();
    phoneUnreadMutationEpoch += 1;
    phoneRoomMutationEpoch.clear();
    lastPhoneUnreadRefreshAt = 0;
    rerunPhoneUnreadQueued = false;
    set({
      authStatus: 'unauthenticated',
      bootstrapLoaded: false,
      bootstrapError: null,
      activeWorld: null,
      worlds: [],
      transitsByChar: {},
      movedNotice: null,
      unreadPhoneCount: 0,
      unreadPhoneByRoom: {},
      unreadPhoneByChar: {},
      phoneUnreadLoaded: false,
      unreadBackstageCount: 0,
      unreadDiaryCount: 0,
      unreadJournalCount: 0,
    });
    applyWorldThemeToDocument(null);
  };

  // Fail-closed: any 401 on protected HTTP endpoint or 4401 WS close returns user to LoginGate
  setUnauthorizedHandler(handleAuthLost);
  townWs.onAuthError(handleAuthLost);

  // Sync active world, theme, and map state on world.switched / world.updated WS events
  townWs.subscribeTypes(['world.switched', 'world.updated'], (msg) => {
    if (get().authStatus !== 'authenticated') return;
    if (msg.type === 'world.switched') {
      const worldRaw =
        msg.world && typeof msg.world === 'object' && !Array.isArray(msg.world)
          ? normalizeWorldSummary(msg.world as Record<string, unknown>)
          : null;
      if (worldRaw) {
        get().setActiveWorld({ ...worldRaw, is_active: true });
      }
      const nextUserRoomId =
        typeof msg.user_room_id === 'string' && msg.user_room_id ? msg.user_room_id : undefined;
      set((prev) => ({
        transitsByChar: {},
        movedNotice: null,
        userRoomId: nextUserRoomId !== undefined ? nextUserRoomId : prev.userRoomId,
      }));
      void get().loadWorlds();
      void get().refreshWorld({ immediate: true });
      void api
        .getSystemConfig()
        .then((cfg) => {
          if (get().authStatus === 'authenticated') {
            set({ systemConfig: cfg });
          }
        })
        .catch(() => {
          // ignore transient sync error
        });
      return;
    }

    if (msg.type === 'world.updated') {
      const worldRaw =
        msg.world && typeof msg.world === 'object' && !Array.isArray(msg.world)
          ? normalizeWorldSummary(msg.world as Record<string, unknown>)
          : null;
      const curActive = get().activeWorld;
      if (worldRaw && curActive && worldRaw.id === curActive.id) {
        get().setActiveWorld({ ...curActive, ...worldRaw, is_active: true });
      }
      void get().loadWorlds();
    }
  });
  townWs.onReconnect(() => {
    if (get().authStatus === 'authenticated') {
      void get().loadWorlds();
    }
  });

  const runWorldRefreshNow = (): Promise<void> => {
    if (inflightWorldRefresh) {
      rerunWorldRefreshQueued = true;
      return inflightWorldRefresh;
    }
    const run = (async () => {
      if (get().authStatus !== 'authenticated') return;
      try {
        const [placesRes, characters] = await Promise.all([
          api.getPlaces(),
          api.getCharacters(),
        ]);
        if (get().authStatus !== 'authenticated') return;
        set((prev) => ({
          places: placesRes.places,
          userRoomId: placesRes.user_room_id ?? prev.userRoomId,
          characters,
          transitsByChar: mergeTransitsFromCharacters(prev.transitsByChar, characters),
        }));
      } catch (err) {
        if (!(err instanceof ApiError && err.status === 401)) {
          get().pushApiError(err, '刷新小镇状态失败');
        }
      }
    })().finally(() => {
      inflightWorldRefresh = null;
      if (rerunWorldRefreshQueued && get().authStatus === 'authenticated') {
        rerunWorldRefreshQueued = false;
        void get().refreshWorld();
      }
    });
    inflightWorldRefresh = run;
    return run;
  };

  return {
    authStatus: 'checking',
    authCheckedOnce: false,
    bootstrapLoaded: false,
    bootstrapLoading: false,
    bootstrapError: null,

    systemConfig: null,
    activeWorld: null,
    worlds: [],
    places: [],
    userRoomId: null,
    characters: [],
    transitsByChar: {},

    unreadPhoneCount: 0,
    unreadPhoneByRoom: {},
    unreadPhoneByChar: {},
    phoneUnreadLoaded: false,
    unreadBackstageCount: 0,
    unreadDiaryCount: 0,
    unreadJournalCount: 0,

    toasts: [],
    movedNotice: null,

    checkAuth: async () => {
      if (isCapacitorNative() && !getApiBase()) {
        set({
          authStatus: 'unauthenticated',
          authCheckedOnce: true,
          bootstrapError: null,
          transitsByChar: {},
          movedNotice: null,
        });
        return;
      }
      set({ authStatus: 'checking', bootstrapError: null });
      try {
        await api.authMe();
        set({ authStatus: 'authenticated', authCheckedOnce: true, bootstrapError: null });
        await get().loadBootstrap(true);
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          set({
            authStatus: 'unauthenticated',
            authCheckedOnce: true,
            bootstrapError: null,
            transitsByChar: {},
            movedNotice: null,
          });
        } else {
          const message =
            err instanceof ApiError
              ? err.message
              : err instanceof Error
                ? err.message
                : '无法连接到服务器，请检查网络后重试';
          set({
            authStatus: 'unauthenticated',
            authCheckedOnce: true,
            bootstrapError: message,
            transitsByChar: {},
            movedNotice: null,
          });
        }
      }
    },

    setAuthenticated: async () => {
      set({ authStatus: 'authenticated', authCheckedOnce: true, bootstrapError: null });
      await get().loadBootstrap(true);
    },

    logout: async () => {
      cancelPendingWorldRefresh();
      phoneUnreadMutationEpoch += 1;
      phoneRoomMutationEpoch.clear();
      lastPhoneUnreadRefreshAt = 0;
      rerunPhoneUnreadQueued = false;
      try {
        await api.logout();
      } catch {
        // still clear local state
      }
      set({
        authStatus: 'unauthenticated',
        bootstrapLoaded: false,
        bootstrapError: null,
        systemConfig: null,
        activeWorld: null,
        worlds: [],
        places: [],
        characters: [],
        transitsByChar: {},
        movedNotice: null,
        userRoomId: null,
        unreadPhoneCount: 0,
        unreadPhoneByRoom: {},
        unreadPhoneByChar: {},
        phoneUnreadLoaded: false,
        unreadBackstageCount: 0,
        unreadDiaryCount: 0,
        unreadJournalCount: 0,
      });
      applyWorldThemeToDocument(null);
    },

    loadWorlds: async () => {
      if (get().authStatus !== 'authenticated') return;
      try {
        const res = await listWorlds();
        if (get().authStatus !== 'authenticated') return;
        const active =
          res.worlds.find((w) => w.id === res.active_world_id) ??
          res.worlds.find((w) => w.is_active) ??
          res.worlds[0] ??
          null;
        set({
          worlds: res.worlds,
          activeWorld: active,
        });
        applyWorldThemeToDocument(active);
      } catch (err) {
        if (!(err instanceof ApiError && err.status === 401)) {
          console.warn('[worlds] loadWorlds failed:', err);
        }
      }
    },

    setActiveWorld: (world) => {
      set((prev) => {
        if (!world) {
          return { activeWorld: null };
        }
        const exists = prev.worlds.some((w) => w.id === world.id);
        const nextWorlds = exists
          ? prev.worlds.map((w) =>
              w.id === world.id
                ? { ...w, ...world, is_active: true }
                : { ...w, is_active: false },
            )
          : [...prev.worlds.map((w) => ({ ...w, is_active: false })), { ...world, is_active: true }];
        return {
          activeWorld: { ...world, is_active: true },
          worlds: nextWorlds,
        };
      });
      applyWorldThemeToDocument(world);
    },

    loadBootstrap: async (force = false) => {
      const state = get();
      if (state.bootstrapLoading) return;
      if (state.bootstrapLoaded && !force) return;
      set({ bootstrapLoading: true, bootstrapError: null });
      try {
        const [config, placesRes, characters, worldsRes] = await Promise.all([
          api.getSystemConfig(),
          api.getPlaces(),
          api.getCharacters(),
          listWorlds().catch(() => null),
        ]);
        const userRoomId = placesRes.user_room_id ?? config.user_room_id ?? null;
        const nextWorlds = worldsRes?.worlds ?? get().worlds;
        const nextActiveWorld = worldsRes
          ? (worldsRes.worlds.find((w) => w.id === worldsRes.active_world_id) ??
              worldsRes.worlds.find((w) => w.is_active) ??
              worldsRes.worlds[0] ??
              null)
          : get().activeWorld;
        set((prev) => ({
          systemConfig: config,
          activeWorld: nextActiveWorld,
          worlds: nextWorlds,
          places: placesRes.places,
          userRoomId,
          characters,
          transitsByChar: mergeTransitsFromCharacters(prev.transitsByChar, characters),
          bootstrapLoaded: true,
          bootstrapLoading: false,
          bootstrapError: null,
        }));
        applyWorldThemeToDocument(nextActiveWorld);
        // Non-blocking: fetch authoritative server unread counts right after bootstrap
        void get().refreshPhoneUnread({ force: true });
      } catch (err) {
        const message =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : '加载小镇基础数据失败';
        set((prev) => ({
          bootstrapLoading: false,
          bootstrapError:
            err instanceof ApiError && err.status === 401
              ? null
              : prev.bootstrapLoaded
                ? prev.bootstrapError
                : message,
        }));
        if (!(err instanceof ApiError && err.status === 401)) {
          get().pushApiError(err, '加载小镇基础数据失败');
        }
      }
    },

    refreshWorld: (opts) => {
      if (get().authStatus !== 'authenticated') {
        return Promise.resolve();
      }
      if (opts?.immediate) {
        if (refreshDebounceTimer !== null) {
          clearTimeout(refreshDebounceTimer);
          refreshDebounceTimer = null;
        }
        const batchWaiters = refreshWaiters.splice(0);
        return runWorldRefreshNow().finally(() => {
          resolveRefreshWaiters(batchWaiters);
        });
      }
      return new Promise<void>((resolve) => {
        refreshWaiters.push(resolve);
        if (refreshDebounceTimer !== null) {
          clearTimeout(refreshDebounceTimer);
        }
        refreshDebounceTimer = setTimeout(() => {
          refreshDebounceTimer = null;
          const batchWaiters = refreshWaiters.splice(0);
          void runWorldRefreshNow().finally(() => {
            resolveRefreshWaiters(batchWaiters);
          });
        }, REFRESH_WORLD_DEBOUNCE_MS);
      });
    },

    moveUserToRoom: async (roomId: string) => {
      const res = await api.moveUser(roomId);
      const nextRoomId = res?.user_room_id ?? roomId;
      const characters = await api.getCharacters();
      set((prev) => ({
        userRoomId: nextRoomId,
        characters,
        transitsByChar: mergeTransitsFromCharacters(prev.transitsByChar, characters),
        systemConfig: prev.systemConfig
          ? { ...prev.systemConfig, user_room_id: nextRoomId }
          : null,
        movedNotice: null,
      }));
    },

    refreshPhoneUnread: (opts) => {
      if (get().authStatus !== 'authenticated') {
        return Promise.resolve();
      }
      if (inflightPhoneUnreadRefresh) {
        return inflightPhoneUnreadRefresh;
      }
      const now = Date.now();
      if (
        !opts?.force &&
        lastPhoneUnreadRefreshAt > 0 &&
        now - lastPhoneUnreadRefreshAt < PHONE_UNREAD_MIN_INTERVAL_MS
      ) {
        return Promise.resolve();
      }

      const startEpoch = phoneUnreadMutationEpoch;
      const run = (async () => {
        try {
          const res = await api.getPhoneSummaries();
          if (get().authStatus !== 'authenticated') return;
          if (phoneUnreadMutationEpoch !== startEpoch) {
            rerunPhoneUnreadQueued = true;
            return;
          }
          const nextByRoom: Record<string, number> = {};
          for (const item of res.summaries) {
            const key = normalizePhoneRoomKey(item.room_key);
            if (key && item.unread_count > 0) {
              nextByRoom[key] = item.unread_count;
            }
          }
          lastPhoneUnreadRefreshAt = Date.now();
          set({
            unreadPhoneByRoom: nextByRoom,
            unreadPhoneByChar: nextByRoom,
            unreadPhoneCount: Math.max(0, res.total_unread),
            phoneUnreadLoaded: true,
          });
        } catch (err) {
          if (!(err instanceof ApiError && err.status === 401)) {
            console.warn('[phone-unread] refreshPhoneUnread failed:', err);
          }
        }
      })().finally(() => {
        inflightPhoneUnreadRefresh = null;
        if (
          rerunPhoneUnreadQueued &&
          inflightPhoneReadCount === 0 &&
          get().authStatus === 'authenticated'
        ) {
          rerunPhoneUnreadQueued = false;
          void get().refreshPhoneUnread({ force: true });
        }
      });

      inflightPhoneUnreadRefresh = run;
      return run;
    },

    markPhoneChannelRead: async (roomKey: string, upToSeq?: number) => {
      const key = normalizePhoneRoomKey(roomKey);
      if (!key) {
        console.warn('[phone-unread] markPhoneChannelRead ignored invalid roomKey:', roomKey);
        return;
      }

      const postEpoch = bumpPhoneRoomEpoch(key);
      // 1. Optimistically zero this channel and deduct its previous unread count immediately
      set((prev) => {
        const prevRoomUnread = prev.unreadPhoneByRoom[key] ?? 0;
        if (prevRoomUnread === 0 && !(key in prev.unreadPhoneByRoom)) {
          return prev;
        }
        const nextByRoom = { ...prev.unreadPhoneByRoom };
        delete nextByRoom[key];
        const nextCount =
          prevRoomUnread > 0
            ? Math.max(0, prev.unreadPhoneCount - prevRoomUnread)
            : sumUnreadMap(nextByRoom);
        return {
          unreadPhoneByRoom: nextByRoom,
          unreadPhoneByChar: nextByRoom,
          unreadPhoneCount: nextCount,
        };
      });

      if (get().authStatus !== 'authenticated') return;

      inflightPhoneReadCount += 1;
      try {
        // 2. Persist read cursor to server and reconcile authoritative unread counts
        const res = await api.markPhoneRead(key, upToSeq);
        if (get().authStatus !== 'authenticated') return;

        const roomStillCurrent = phoneRoomMutationEpoch.get(key) === postEpoch;
        if (!roomStillCurrent) {
          // A newer WS message arrived for this same room while POST was in flight; re-sync from server
          void get().refreshPhoneUnread({ force: true });
          return;
        }

        set((prev) => {
          const nextByRoom = { ...prev.unreadPhoneByRoom };
          if (res.unread_count > 0) {
            nextByRoom[key] = res.unread_count;
          } else {
            delete nextByRoom[key];
          }
          const nextTotal =
            phoneUnreadMutationEpoch === postEpoch
              ? Math.max(0, res.total_unread)
              : prev.phoneUnreadLoaded
                ? sumUnreadMap(nextByRoom)
                : Math.max(sumUnreadMap(nextByRoom), res.total_unread);
          return {
            unreadPhoneByRoom: nextByRoom,
            unreadPhoneByChar: nextByRoom,
            unreadPhoneCount: nextTotal,
          };
        });
      } catch (err) {
        if (!(err instanceof ApiError && err.status === 401)) {
          console.warn('[phone-unread] markPhoneChannelRead failed:', key, err);
        }
      } finally {
        inflightPhoneReadCount = Math.max(0, inflightPhoneReadCount - 1);
        if (
          inflightPhoneReadCount === 0 &&
          rerunPhoneUnreadQueued &&
          get().authStatus === 'authenticated'
        ) {
          rerunPhoneUnreadQueued = false;
          void get().refreshPhoneUnread({ force: true });
        }
      }
    },

    incrementPhoneUnread: (roomKey: string, delta = 1) => {
      const key = normalizePhoneRoomKey(roomKey);
      const step = typeof delta === 'number' && Number.isFinite(delta) ? Math.floor(delta) : 1;
      if (!key || step <= 0) return;
      bumpPhoneRoomEpoch(key);
      set((prev) => {
        const nextByRoom = {
          ...prev.unreadPhoneByRoom,
          [key]: (prev.unreadPhoneByRoom[key] ?? 0) + step,
        };
        const mapSum = sumUnreadMap(nextByRoom);
        return {
          unreadPhoneByRoom: nextByRoom,
          unreadPhoneByChar: nextByRoom,
          unreadPhoneCount: prev.phoneUnreadLoaded
            ? mapSum
            : Math.max(mapSum, prev.unreadPhoneCount + step),
        };
      });
    },

    clearPhoneUnread: (roomKey?: string) => {
      if (!roomKey || !roomKey.trim()) {
        phoneUnreadMutationEpoch += 1;
        phoneRoomMutationEpoch.clear();
        set({ unreadPhoneByRoom: {}, unreadPhoneByChar: {}, unreadPhoneCount: 0 });
        return;
      }
      const key = normalizePhoneRoomKey(roomKey);
      if (!key) return;
      bumpPhoneRoomEpoch(key);
      set((prev) => {
        if (!(key in prev.unreadPhoneByRoom)) return prev;
        const prevRoomUnread = prev.unreadPhoneByRoom[key] ?? 0;
        const nextByRoom = { ...prev.unreadPhoneByRoom };
        delete nextByRoom[key];
        return {
          unreadPhoneByRoom: nextByRoom,
          unreadPhoneByChar: nextByRoom,
          unreadPhoneCount: prev.phoneUnreadLoaded
            ? sumUnreadMap(nextByRoom)
            : Math.max(0, prev.unreadPhoneCount - prevRoomUnread),
        };
      });
    },

    incrementBackstageUnread: () => {
      set((prev) => {
        const unreadBackstageCount = prev.unreadBackstageCount + 1;
        return {
          unreadBackstageCount,
          unreadJournalCount: unreadBackstageCount + prev.unreadDiaryCount,
        };
      });
    },

    incrementDiaryUnread: () => {
      set((prev) => {
        const unreadDiaryCount = prev.unreadDiaryCount + 1;
        return {
          unreadDiaryCount,
          unreadJournalCount: prev.unreadBackstageCount + unreadDiaryCount,
        };
      });
    },

    clearBackstageUnread: () => {
      set((prev) =>
        prev.unreadBackstageCount === 0 && prev.unreadJournalCount === prev.unreadDiaryCount
          ? prev
          : {
              unreadBackstageCount: 0,
              unreadJournalCount: prev.unreadDiaryCount,
            },
      );
    },

    clearDiaryUnread: () => {
      set((prev) =>
        prev.unreadDiaryCount === 0 && prev.unreadJournalCount === prev.unreadBackstageCount
          ? prev
          : {
              unreadDiaryCount: 0,
              unreadJournalCount: prev.unreadBackstageCount,
            },
      );
    },

    incrementJournalUnread: () => {
      get().incrementBackstageUnread();
    },

    clearJournalUnread: () => {
      set((prev) =>
        prev.unreadBackstageCount === 0 &&
        prev.unreadDiaryCount === 0 &&
        prev.unreadJournalCount === 0
          ? prev
          : {
              unreadBackstageCount: 0,
              unreadDiaryCount: 0,
              unreadJournalCount: 0,
            },
      );
    },

    pushToast: ((
      toastOrText: PushToastInput | string,
      tone: ToastTone = 'info',
      opts?: PushToastOptions,
    ) => {
      const normalized: PushToastInput =
        typeof toastOrText === 'string'
          ? {
              type: tone,
              message: toastOrText,
              code: opts?.code,
              actionLabel: opts?.actionLabel,
              actionTo: opts?.actionTo,
              durationMs: opts?.durationMs,
            }
          : toastOrText;
      const { durationMs, ...toastFields } = normalized;
      const id = `t_${++toastSeq}`;
      const evictedIds: string[] = [];
      set((prev) => {
        if (prev.toasts.length >= 4) {
          for (const old of prev.toasts.slice(0, prev.toasts.length - 3)) {
            evictedIds.push(old.id);
          }
        }
        return { toasts: [...prev.toasts.slice(-3), { ...toastFields, id }] };
      });
      for (const oldId of evictedIds) {
        clearToastTimer(oldId);
      }
      if (typeof window !== 'undefined') {
        const defaultDuration =
          toastFields.type === 'error'
            ? 6000
            : toastFields.actionTo
              ? 5500
              : 3200;
        const duration =
          typeof durationMs === 'number' && Number.isFinite(durationMs) && durationMs > 0
            ? durationMs
            : defaultDuration;
        const timerId = setTimeout(() => {
          clearToastTimer(id);
          set((prev) => ({ toasts: prev.toasts.filter((t) => t.id !== id) }));
        }, duration);
        toastTimers.set(id, {
          initialDurationMs: duration,
          remainingMs: duration,
          startedAt: Date.now(),
          timerId,
          paused: false,
        });
      }
    }) as PushToastFn,

    pushApiError: (err, fallbackMessage = '操作失败') => {
      if (err instanceof ApiError) {
        get().pushToast({
          type: 'error',
          code: err.code,
          message: err.message || fallbackMessage,
        });
      } else if (err instanceof Error) {
        get().pushToast({
          type: 'error',
          code: 'CLIENT_ERROR',
          message: err.message || fallbackMessage,
        });
      } else {
        get().pushToast({
          type: 'error',
          code: 'UNKNOWN_ERROR',
          message: fallbackMessage,
        });
      }
    },

    pauseToast: (id) => {
      const entry = toastTimers.get(id);
      if (!entry || entry.paused) return;
      if (entry.timerId !== null) {
        clearTimeout(entry.timerId);
        entry.timerId = null;
      }
      const elapsed = entry.startedAt !== null ? Math.max(0, Date.now() - entry.startedAt) : 0;
      const rawRemaining = Math.max(0, entry.remainingMs - elapsed);
      const graceFloor = Math.min(entry.initialDurationMs, 600);
      entry.remainingMs = Math.max(graceFloor, rawRemaining);
      entry.startedAt = null;
      entry.paused = true;
    },

    resumeToast: (id) => {
      if (typeof window === 'undefined') return;
      const entry = toastTimers.get(id);
      if (!entry || !entry.paused) return;
      if (!get().toasts.some((t) => t.id === id)) {
        clearToastTimer(id);
        return;
      }
      const delay = Math.max(50, entry.remainingMs);
      entry.paused = false;
      entry.startedAt = Date.now();
      entry.timerId = setTimeout(() => {
        clearToastTimer(id);
        set((prev) => ({ toasts: prev.toasts.filter((t) => t.id !== id) }));
      }, delay);
    },

    dismissToast: (id) => {
      clearToastTimer(id);
      set((prev) => ({ toasts: prev.toasts.filter((t) => t.id !== id) }));
    },

    setMovedNotice: (notice) => set({ movedNotice: notice }),

    setCharacterTransit: (transit) => {
      const charId = transit?.character_id?.trim();
      if (!charId) return;
      const nowMs = Date.now();
      if (isCharacterTransitExpired(transit, undefined, nowMs)) {
        console.warn('[transit] dropped expired transit', {
          source: 'setCharacterTransit',
          character_id: charId,
          walk_id: transit.walk_id,
          arrive_at: transit.arrive_at,
        });
        get().clearCharacterTransit(charId);
        return;
      }
      set((prev) => {
        const stabilized = stabilizeTransitAnchor(prev.transitsByChar[charId], transit, nowMs);
        if (isSameTransit(prev.transitsByChar[charId], stabilized)) {
          return prev;
        }
        return {
          transitsByChar: {
            ...prev.transitsByChar,
            [charId]: stabilized,
          },
        };
      });
    },

    clearCharacterTransit: (characterId) => {
      const charId = characterId.trim();
      if (!charId) return;
      set((prev) => {
        if (!(charId in prev.transitsByChar)) return prev;
        const next = { ...prev.transitsByChar };
        delete next[charId];
        return { transitsByChar: next };
      });
    },

    syncTransitsFromCharacters: (chars) => {
      if (!Array.isArray(chars)) return;
      set((prev) => {
        const next = mergeTransitsFromCharacters(prev.transitsByChar, chars);
        return next === prev.transitsByChar ? prev : { transitsByChar: next };
      });
    },
  };
});

export function findRoomMeta(
  places: TownPlace[],
  roomId: string | null | undefined,
): { place: TownPlace; room: TownPlace['rooms'][number] } | null {
  if (!roomId) return null;
  for (const place of places) {
    for (const room of place.rooms) {
      if (room.id === roomId) return { place, room };
    }
  }
  return null;
}

export function isSameRoomAsUser(
  char: Character,
  userRoomId: string | null | undefined,
): boolean {
  if (char.same_room_as_user) return true;
  if (userRoomId && char.room_id && char.room_id === userRoomId) return true;
  return false;
}
