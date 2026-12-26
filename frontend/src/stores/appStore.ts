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
import {
  isSameCharacterTransit,
  isTransitDressing,
  isTransitInstanceRetired,
  isWalkIdTombstoned,
  mergeCharacterTransits,
  pruneEndedWalkTombstones,
  purgeTransitsFromOtherInstances,
  recordEndedWalkTombstone,
  retireTransitInstanceIdSet,
  stabilizeCharacterTransitAnchor,
  type EndedWalkTombstones,
} from '../lib/transitPhase';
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
  endedWalkTombstones: EndedWalkTombstones;
  worldStateEpoch: number;
  transitMutationEpoch: number;
  transitInstanceEpoch: number;
  lastWsTransitEpochByChar: Record<string, number>;
  lastTransitSeqByChar: Record<string, number>;
  lastTransitInstanceId: string | null;
  retiredTransitInstanceIds: Set<string>;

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
  handleWorldSwitched: (opts?: { world?: WorldSummary | null; userRoomId?: string | null }) => void;
  resetTransitSeqWatermarksOnReconnect: () => void;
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
  clearCharacterTransit: (
    characterId: string,
    opts?: { walkId?: string | null; transitSeq?: number | null; transitInstanceId?: string | null },
  ) => void;
  syncTransitsFromCharacters: (
    chars: CharacterTransitSyncItem[],
    opts?: { pollStartEpoch?: number; pollInstanceEpoch?: number },
  ) => void;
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
  return isSameCharacterTransit(a, b);
}

function stabilizeTransitAnchor(
  existing: CharacterTransit | undefined,
  incoming: CharacterTransit,
  nowMs: number,
): CharacterTransit {
  return stabilizeCharacterTransitAnchor(existing, incoming, nowMs, (transit, ts) =>
    isCharacterTransitExpired(transit, undefined, ts),
  );
}

function purgeCharactersTransitsFromOtherInstances(
  characters: Character[],
  newInstanceId: string,
): Character[] {
  const cleanedNew = newInstanceId.trim();
  if (!cleanedNew) return characters;
  let changed = false;
  const next = characters.map((ch) => {
    if (!ch.transit) return ch;
    const inst =
      typeof ch.transit.transit_instance_id === 'string'
        ? ch.transit.transit_instance_id.trim()
        : '';
    if (inst === cleanedNew) return ch;
    changed = true;
    return { ...ch, transit: null };
  });
  return changed ? next : characters;
}

function reconcilePolledCharactersTransits(
  characters: Character[],
  authoritativeTransits: Record<string, CharacterTransit>,
  tombstones: EndedWalkTombstones,
  retiredInstanceIds: ReadonlySet<string>,
  lastWsEpochByChar: Readonly<Record<string, number>>,
  lastTransitSeqByChar: Readonly<Record<string, number>>,
  pollStartEpoch?: number,
  nowMs = Date.now(),
  forceAuthoritativeFromStore = false,
): Character[] {
  let changed = false;
  const next = characters.map((ch) => {
    const hasNewerWs =
      forceAuthoritativeFromStore ||
      (pollStartEpoch !== undefined && (lastWsEpochByChar[ch.id] ?? 0) > pollStartEpoch);
    if (hasNewerWs) {
      const authoritative = authoritativeTransits[ch.id] ?? null;
      if (ch.transit !== authoritative) {
        changed = true;
        return { ...ch, transit: authoritative };
      }
      return ch;
    }
    if (ch.transit) {
      const retiredInst = isTransitInstanceRetired(
        retiredInstanceIds,
        ch.transit.transit_instance_id,
      );
      const tombstoned = isWalkIdTombstoned(tombstones, ch.transit.walk_id, nowMs);
      const maxSeq = lastTransitSeqByChar[ch.id];
      const staleSeq =
        typeof ch.transit.transit_seq === 'number' &&
        Number.isFinite(ch.transit.transit_seq) &&
        maxSeq !== undefined &&
        ch.transit.transit_seq < maxSeq;
      if (retiredInst || tombstoned || staleSeq) {
        const authoritative = authoritativeTransits[ch.id] ?? null;
        if (ch.transit !== authoritative) {
          changed = true;
          return { ...ch, transit: authoritative };
        }
      }
    }
    return ch;
  });
  return changed ? next : characters;
}

function mergeTransitsFromCharacters(
  prev: Record<string, CharacterTransit>,
  chars: CharacterTransitSyncItem[],
  opts?: {
    tombstones?: EndedWalkTombstones;
    retiredInstanceIds?: ReadonlySet<string>;
    lastWsEpochByChar?: Readonly<Record<string, number>>;
    lastTransitSeqByChar?: Readonly<Record<string, number>>;
    pollStartEpoch?: number;
    nowMs?: number;
  },
): Record<string, CharacterTransit> {
  return mergeCharacterTransits(prev, chars, {
    tombstones: opts?.tombstones,
    retiredInstanceIds: opts?.retiredInstanceIds,
    lastWsEpochByChar: opts?.lastWsEpochByChar,
    lastTransitSeqByChar: opts?.lastTransitSeqByChar,
    pollStartEpoch: opts?.pollStartEpoch,
    nowMs: opts?.nowMs,
    isExpired: (transit, ts) => isCharacterTransitExpired(transit, undefined, ts),
    onDroppedExpired: (charId, incoming) => {
      console.warn('[transit] dropped expired transit', {
        source: 'syncTransitsFromCharacters',
        character_id: charId,
        walk_id: incoming.walk_id,
        arrive_at: incoming.arrive_at,
      });
    },
  });
}

function findIncomingTransitInstanceId(
  chars: ReadonlyArray<CharacterTransitSyncItem>,
  lastWsEpochByChar: Readonly<Record<string, number>>,
  retiredInstanceIds: ReadonlySet<string>,
  pollStartEpoch?: number,
): string | null {
  for (const item of chars) {
    if (!item || typeof item !== 'object') continue;
    const charId =
      typeof item.character_id === 'string' && item.character_id.trim()
        ? item.character_id.trim()
        : typeof item.id === 'string' && item.id.trim()
          ? item.id.trim()
          : '';
    if (charId && pollStartEpoch !== undefined && (lastWsEpochByChar[charId] ?? 0) > pollStartEpoch) {
      continue;
    }
    const inst =
      typeof item.transit?.transit_instance_id === 'string'
        ? item.transit.transit_instance_id.trim()
        : '';
    if (inst && !isTransitInstanceRetired(retiredInstanceIds, inst)) return inst;
  }
  return null;
}

function updateMaxTransitSeqMap(
  prevMap: Record<string, number>,
  chars: ReadonlyArray<CharacterTransitSyncItem>,
  lastWsEpochByChar: Readonly<Record<string, number>>,
  retiredInstanceIds: ReadonlySet<string>,
  pollStartEpoch?: number,
): Record<string, number> {
  let next: Record<string, number> | null = null;
  for (const item of chars) {
    if (!item || typeof item !== 'object') continue;
    const charId =
      typeof item.character_id === 'string' && item.character_id.trim()
        ? item.character_id.trim()
        : typeof item.id === 'string' && item.id.trim()
          ? item.id.trim()
          : '';
    if (!charId) continue;
    if (pollStartEpoch !== undefined && (lastWsEpochByChar[charId] ?? 0) > pollStartEpoch) {
      continue;
    }
    if (isTransitInstanceRetired(retiredInstanceIds, item.transit?.transit_instance_id)) {
      continue;
    }
    const seq = item.transit?.transit_seq;
    if (typeof seq !== 'number' || !Number.isFinite(seq) || seq < 1) continue;
    const rounded = Math.round(seq);
    const cur = (next ?? prevMap)[charId];
    if (cur === undefined || rounded > cur) {
      if (!next) next = { ...prevMap };
      next[charId] = rounded;
    }
  }
  return next ?? prevMap;
}

export const useAppStore = create<AppState>((set, get) => {
  const handleAuthLost = () => {
    cancelPendingWorldRefresh();
    phoneUnreadMutationEpoch += 1;
    phoneRoomMutationEpoch.clear();
    lastPhoneUnreadRefreshAt = 0;
    rerunPhoneUnreadQueued = false;
    set((prev) => ({
      authStatus: 'unauthenticated',
      bootstrapLoaded: false,
      bootstrapError: null,
      activeWorld: null,
      worlds: [],
      transitsByChar: {},
      endedWalkTombstones: {},
      worldStateEpoch: prev.worldStateEpoch + 1,
      transitMutationEpoch: prev.transitMutationEpoch + 1,
      transitInstanceEpoch: prev.transitInstanceEpoch + 1,
      lastWsTransitEpochByChar: {},
      lastTransitSeqByChar: {},
      lastTransitInstanceId: null,
      retiredTransitInstanceIds: new Set<string>(),
      movedNotice: null,
      unreadPhoneCount: 0,
      unreadPhoneByRoom: {},
      unreadPhoneByChar: {},
      phoneUnreadLoaded: false,
      unreadBackstageCount: 0,
      unreadDiaryCount: 0,
      unreadJournalCount: 0,
    }));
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
      const nextUserRoomId =
        typeof msg.user_room_id === 'string' && msg.user_room_id ? msg.user_room_id : undefined;
      get().handleWorldSwitched({
        world: worldRaw ? { ...worldRaw, is_active: true } : undefined,
        userRoomId: nextUserRoomId,
      });
      const switchedWorldEpoch = get().worldStateEpoch;
      void get().loadWorlds();
      void get().refreshWorld({ immediate: true });
      void api
        .getSystemConfig()
        .then((cfg) => {
          if (
            get().authStatus === 'authenticated' &&
            get().worldStateEpoch === switchedWorldEpoch
          ) {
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
      const reqWorldEpoch = get().worldStateEpoch;
      const pollStartEpoch = get().transitMutationEpoch;
      const pollInstanceEpoch = get().transitInstanceEpoch;
      try {
        const [placesRes, characters] = await Promise.all([
          api.getPlaces(),
          api.getCharacters(),
        ]);
        if (get().authStatus !== 'authenticated' || get().worldStateEpoch !== reqWorldEpoch) {
          return;
        }
        set((prev) => {
          if (prev.worldStateEpoch !== reqWorldEpoch) {
            return prev;
          }
          const nowMs = Date.now();
          if (prev.transitInstanceEpoch !== pollInstanceEpoch) {
            // T56: Reconnect or backend restart switched transit instance while this HTTP poll was in flight.
            // Skip transit merge and instance voting entirely; keep authoritative store transits & watermarks.
            const sanitizedCharacters = reconcilePolledCharactersTransits(
              characters,
              prev.transitsByChar,
              prev.endedWalkTombstones,
              prev.retiredTransitInstanceIds,
              prev.lastWsTransitEpochByChar,
              prev.lastTransitSeqByChar,
              pollStartEpoch,
              nowMs,
              true,
            );
            return {
              places: placesRes.places,
              userRoomId: placesRes.user_room_id ?? prev.userRoomId,
              characters: sanitizedCharacters,
            };
          }
          const incomingInstanceId = findIncomingTransitInstanceId(
            characters,
            prev.lastWsTransitEpochByChar,
            prev.retiredTransitInstanceIds,
            pollStartEpoch,
          );
          const instanceChanged =
            Boolean(incomingInstanceId) && incomingInstanceId !== prev.lastTransitInstanceId;
          const switchedFromKnownInstance =
            instanceChanged && prev.lastTransitInstanceId !== null;
          const nextRetired = switchedFromKnownInstance
            ? retireTransitInstanceIdSet(prev.retiredTransitInstanceIds, prev.lastTransitInstanceId)
            : prev.retiredTransitInstanceIds;
          const nextInstanceEpoch = switchedFromKnownInstance
            ? prev.transitInstanceEpoch + 1
            : prev.transitInstanceEpoch;
          const effectiveTombstones = instanceChanged
            ? {}
            : pruneEndedWalkTombstones(prev.endedWalkTombstones, nowMs);
          const effectiveSeqByChar = instanceChanged ? {} : prev.lastTransitSeqByChar;
          const effectiveWsEpochByChar = switchedFromKnownInstance
            ? {}
            : prev.lastWsTransitEpochByChar;
          const baseTransits =
            switchedFromKnownInstance && incomingInstanceId
              ? purgeTransitsFromOtherInstances(prev.transitsByChar, incomingInstanceId)
              : prev.transitsByChar;
          const nextInstanceId = instanceChanged ? incomingInstanceId : prev.lastTransitInstanceId;
          const nextTransits = mergeTransitsFromCharacters(baseTransits, characters, {
            tombstones: effectiveTombstones,
            retiredInstanceIds: nextRetired,
            lastWsEpochByChar: effectiveWsEpochByChar,
            lastTransitSeqByChar: effectiveSeqByChar,
            pollStartEpoch,
            nowMs,
          });
          const nextSeqByChar = updateMaxTransitSeqMap(
            effectiveSeqByChar,
            characters,
            effectiveWsEpochByChar,
            nextRetired,
            pollStartEpoch,
          );
          const sanitizedCharacters = reconcilePolledCharactersTransits(
            characters,
            nextTransits,
            effectiveTombstones,
            nextRetired,
            effectiveWsEpochByChar,
            nextSeqByChar,
            pollStartEpoch,
            nowMs,
          );
          const clearStaleNotice =
            switchedFromKnownInstance &&
            Boolean(prev.movedNotice) &&
            prev.movedNotice?.transit_instance_id !== incomingInstanceId;
          return {
            places: placesRes.places,
            userRoomId: placesRes.user_room_id ?? prev.userRoomId,
            characters: sanitizedCharacters,
            endedWalkTombstones: effectiveTombstones,
            lastWsTransitEpochByChar: effectiveWsEpochByChar,
            lastTransitSeqByChar: nextSeqByChar,
            lastTransitInstanceId: nextInstanceId,
            retiredTransitInstanceIds: nextRetired,
            transitInstanceEpoch: nextInstanceEpoch,
            transitsByChar: nextTransits,
            ...(clearStaleNotice ? { movedNotice: null } : {}),
          };
        });
      } catch (err) {
        if (get().worldStateEpoch !== reqWorldEpoch) return;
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
    endedWalkTombstones: {},
    worldStateEpoch: 0,
    transitMutationEpoch: 0,
    transitInstanceEpoch: 0,
    lastWsTransitEpochByChar: {},
    lastTransitSeqByChar: {},
    lastTransitInstanceId: null,
    retiredTransitInstanceIds: new Set<string>(),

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
      set((prev) => ({
        authStatus: 'unauthenticated',
        bootstrapLoaded: false,
        bootstrapError: null,
        systemConfig: null,
        activeWorld: null,
        worlds: [],
        places: [],
        characters: [],
        transitsByChar: {},
        endedWalkTombstones: {},
        worldStateEpoch: prev.worldStateEpoch + 1,
        transitMutationEpoch: prev.transitMutationEpoch + 1,
        transitInstanceEpoch: prev.transitInstanceEpoch + 1,
        lastWsTransitEpochByChar: {},
        lastTransitSeqByChar: {},
        lastTransitInstanceId: null,
        retiredTransitInstanceIds: new Set<string>(),
        movedNotice: null,
        userRoomId: null,
        unreadPhoneCount: 0,
        unreadPhoneByRoom: {},
        unreadPhoneByChar: {},
        phoneUnreadLoaded: false,
        unreadBackstageCount: 0,
        unreadDiaryCount: 0,
        unreadJournalCount: 0,
      }));
      applyWorldThemeToDocument(null);
    },

    loadWorlds: async () => {
      if (get().authStatus !== 'authenticated') return;
      const reqWorldEpoch = get().worldStateEpoch;
      try {
        const res = await listWorlds();
        if (get().authStatus !== 'authenticated' || get().worldStateEpoch !== reqWorldEpoch) {
          return;
        }
        const active =
          res.worlds.find((w) => w.id === res.active_world_id) ??
          res.worlds.find((w) => w.is_active) ??
          res.worlds[0] ??
          null;
        let committed = false;
        set((prev) => {
          if (prev.authStatus !== 'authenticated' || prev.worldStateEpoch !== reqWorldEpoch) {
            return prev;
          }
          committed = true;
          // T64 & T65: Discovering a different active world via HTTP advances worldStateEpoch
          // and clears stale world transits identically to handleWorldSwitched.
          const discoveredWorldSwitch =
            prev.activeWorld !== null && prev.activeWorld.id !== (active?.id ?? null);
          if (discoveredWorldSwitch) {
            return {
              worlds: res.worlds,
              activeWorld: active,
              worldStateEpoch: prev.worldStateEpoch + 1,
              transitMutationEpoch: prev.transitMutationEpoch + 1,
              transitsByChar: {},
              endedWalkTombstones: {},
              lastWsTransitEpochByChar: {},
              lastTransitSeqByChar: {},
              movedNotice: null,
            };
          }
          return {
            worlds: res.worlds,
            activeWorld: active,
          };
        });
        if (committed) {
          applyWorldThemeToDocument(active);
        }
      } catch (err) {
        if (get().worldStateEpoch !== reqWorldEpoch) return;
        if (!(err instanceof ApiError && err.status === 401)) {
          console.warn('[worlds] loadWorlds failed:', err);
        }
      }
    },

    setActiveWorld: (world) => {
      set((prev) => {
        if (!world) {
          const changed = prev.activeWorld !== null;
          return {
            activeWorld: null,
            ...(changed
              ? {
                  worldStateEpoch: prev.worldStateEpoch + 1,
                  transitMutationEpoch: prev.transitMutationEpoch + 1,
                  transitsByChar: {},
                  endedWalkTombstones: {},
                  lastWsTransitEpochByChar: {},
                  lastTransitSeqByChar: {},
                  movedNotice: null,
                }
              : {}),
          };
        }
        const switchedWorld = Boolean(prev.activeWorld && prev.activeWorld.id !== world.id);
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
          ...(switchedWorld
            ? {
                worldStateEpoch: prev.worldStateEpoch + 1,
                transitMutationEpoch: prev.transitMutationEpoch + 1,
                transitsByChar: {},
                endedWalkTombstones: {},
                lastWsTransitEpochByChar: {},
                lastTransitSeqByChar: {},
                movedNotice: null,
              }
            : {}),
        };
      });
      applyWorldThemeToDocument(world);
    },

    handleWorldSwitched: (opts) => {
      const nextWorld = opts?.world;
      const nextUserRoomId = opts?.userRoomId;
      set((prev) => {
        let nextWorlds = prev.worlds;
        let activeWorld = prev.activeWorld;
        if (nextWorld !== undefined) {
          if (nextWorld === null) {
            activeWorld = null;
          } else {
            const exists = prev.worlds.some((w) => w.id === nextWorld.id);
            nextWorlds = exists
              ? prev.worlds.map((w) =>
                  w.id === nextWorld.id
                    ? { ...w, ...nextWorld, is_active: true }
                    : { ...w, is_active: false },
                )
              : [
                  ...prev.worlds.map((w) => ({ ...w, is_active: false })),
                  { ...nextWorld, is_active: true },
                ];
            activeWorld = { ...nextWorld, is_active: true };
          }
        }
        return {
          activeWorld,
          worlds: nextWorlds,
          userRoomId: nextUserRoomId !== undefined ? nextUserRoomId : prev.userRoomId,
          worldStateEpoch: prev.worldStateEpoch + 1,
          transitMutationEpoch: prev.transitMutationEpoch + 1,
          transitsByChar: {},
          endedWalkTombstones: {},
          lastWsTransitEpochByChar: {},
          lastTransitSeqByChar: {},
          movedNotice: null,
        };
      });
      if (nextWorld !== undefined) {
        applyWorldThemeToDocument(nextWorld);
      }
    },

    resetTransitSeqWatermarksOnReconnect: () => {
      // T66: Ordinary WS reconnect must NOT retire lastTransitInstanceId or clear it to null;
      // bump transitInstanceEpoch to discard pre-reconnect in-flight HTTP polls while keeping
      // the still-live backend instance ID eligible for new WS/HTTP events.
      set((prev) => ({
        lastTransitSeqByChar: {},
        endedWalkTombstones: {},
        transitInstanceEpoch: prev.transitInstanceEpoch + 1,
        transitMutationEpoch: prev.transitMutationEpoch + 1,
      }));
    },

    loadBootstrap: async (force = false) => {
      const state = get();
      if (state.bootstrapLoading) return;
      if (state.bootstrapLoaded && !force) return;
      set({ bootstrapLoading: true, bootstrapError: null });
      const reqWorldEpoch = get().worldStateEpoch;
      const pollStartEpoch = get().transitMutationEpoch;
      const pollInstanceEpoch = get().transitInstanceEpoch;
      try {
        const [config, placesRes, characters, worldsRes] = await Promise.all([
          api.getSystemConfig(),
          api.getPlaces(),
          api.getCharacters(),
          listWorlds().catch(() => null),
        ]);
        if (get().authStatus !== 'authenticated' || get().worldStateEpoch !== reqWorldEpoch) {
          set({ bootstrapLoading: false });
          return;
        }
        const userRoomId = placesRes.user_room_id ?? config.user_room_id ?? null;
        const nextWorlds = worldsRes?.worlds ?? get().worlds;
        const nextActiveWorld = worldsRes
          ? (worldsRes.worlds.find((w) => w.id === worldsRes.active_world_id) ??
              worldsRes.worlds.find((w) => w.is_active) ??
              worldsRes.worlds[0] ??
              null)
          : get().activeWorld;
        let committed = false;
        set((prev) => {
          if (prev.worldStateEpoch !== reqWorldEpoch) {
            return { bootstrapLoading: false };
          }
          committed = true;
          const nowMs = Date.now();
          if (prev.transitInstanceEpoch !== pollInstanceEpoch) {
            const sanitizedCharacters = reconcilePolledCharactersTransits(
              characters,
              prev.transitsByChar,
              prev.endedWalkTombstones,
              prev.retiredTransitInstanceIds,
              prev.lastWsTransitEpochByChar,
              prev.lastTransitSeqByChar,
              pollStartEpoch,
              nowMs,
              true,
            );
            return {
              systemConfig: config,
              activeWorld: nextActiveWorld,
              worlds: nextWorlds,
              places: placesRes.places,
              userRoomId,
              characters: sanitizedCharacters,
              bootstrapLoaded: true,
              bootstrapLoading: false,
              bootstrapError: null,
            };
          }
          const incomingInstanceId = findIncomingTransitInstanceId(
            characters,
            prev.lastWsTransitEpochByChar,
            prev.retiredTransitInstanceIds,
            pollStartEpoch,
          );
          const instanceChanged =
            Boolean(incomingInstanceId) && incomingInstanceId !== prev.lastTransitInstanceId;
          const switchedFromKnownInstance =
            instanceChanged && prev.lastTransitInstanceId !== null;
          const nextRetired = switchedFromKnownInstance
            ? retireTransitInstanceIdSet(prev.retiredTransitInstanceIds, prev.lastTransitInstanceId)
            : prev.retiredTransitInstanceIds;
          const nextInstanceEpoch = switchedFromKnownInstance
            ? prev.transitInstanceEpoch + 1
            : prev.transitInstanceEpoch;
          const effectiveTombstones = instanceChanged
            ? {}
            : pruneEndedWalkTombstones(prev.endedWalkTombstones, nowMs);
          const effectiveSeqByChar = instanceChanged ? {} : prev.lastTransitSeqByChar;
          const effectiveWsEpochByChar = switchedFromKnownInstance
            ? {}
            : prev.lastWsTransitEpochByChar;
          const baseTransits =
            switchedFromKnownInstance && incomingInstanceId
              ? purgeTransitsFromOtherInstances(prev.transitsByChar, incomingInstanceId)
              : prev.transitsByChar;
          const nextInstanceId = instanceChanged ? incomingInstanceId : prev.lastTransitInstanceId;
          const nextTransits = mergeTransitsFromCharacters(baseTransits, characters, {
            tombstones: effectiveTombstones,
            retiredInstanceIds: nextRetired,
            lastWsEpochByChar: effectiveWsEpochByChar,
            lastTransitSeqByChar: effectiveSeqByChar,
            pollStartEpoch,
            nowMs,
          });
          const nextSeqByChar = updateMaxTransitSeqMap(
            effectiveSeqByChar,
            characters,
            effectiveWsEpochByChar,
            nextRetired,
            pollStartEpoch,
          );
          const sanitizedCharacters = reconcilePolledCharactersTransits(
            characters,
            nextTransits,
            effectiveTombstones,
            nextRetired,
            effectiveWsEpochByChar,
            nextSeqByChar,
            pollStartEpoch,
            nowMs,
          );
          const clearStaleNotice =
            switchedFromKnownInstance &&
            Boolean(prev.movedNotice) &&
            prev.movedNotice?.transit_instance_id !== incomingInstanceId;
          return {
            systemConfig: config,
            activeWorld: nextActiveWorld,
            worlds: nextWorlds,
            places: placesRes.places,
            userRoomId,
            characters: sanitizedCharacters,
            endedWalkTombstones: effectiveTombstones,
            lastWsTransitEpochByChar: effectiveWsEpochByChar,
            lastTransitSeqByChar: nextSeqByChar,
            lastTransitInstanceId: nextInstanceId,
            retiredTransitInstanceIds: nextRetired,
            transitInstanceEpoch: nextInstanceEpoch,
            transitsByChar: nextTransits,
            ...(clearStaleNotice ? { movedNotice: null } : {}),
            bootstrapLoaded: true,
            bootstrapLoading: false,
            bootstrapError: null,
          };
        });
        if (!committed) return;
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
      const reqWorldEpoch = get().worldStateEpoch;
      const res = await api.moveUser(roomId);
      if (get().worldStateEpoch !== reqWorldEpoch) return;
      const nextRoomId = res?.user_room_id ?? roomId;
      const pollStartEpoch = get().transitMutationEpoch;
      const pollInstanceEpoch = get().transitInstanceEpoch;
      const characters = await api.getCharacters();
      if (get().worldStateEpoch !== reqWorldEpoch) return;
      set((prev) => {
        if (prev.worldStateEpoch !== reqWorldEpoch) return prev;
        const nowMs = Date.now();
        if (prev.transitInstanceEpoch !== pollInstanceEpoch) {
          const sanitizedCharacters = reconcilePolledCharactersTransits(
            characters,
            prev.transitsByChar,
            prev.endedWalkTombstones,
            prev.retiredTransitInstanceIds,
            prev.lastWsTransitEpochByChar,
            prev.lastTransitSeqByChar,
            pollStartEpoch,
            nowMs,
            true,
          );
          return {
            userRoomId: nextRoomId,
            characters: sanitizedCharacters,
            systemConfig: prev.systemConfig
              ? { ...prev.systemConfig, user_room_id: nextRoomId }
              : null,
            movedNotice: null,
          };
        }
        const incomingInstanceId = findIncomingTransitInstanceId(
          characters,
          prev.lastWsTransitEpochByChar,
          prev.retiredTransitInstanceIds,
          pollStartEpoch,
        );
        const instanceChanged =
          Boolean(incomingInstanceId) && incomingInstanceId !== prev.lastTransitInstanceId;
        const switchedFromKnownInstance =
          instanceChanged && prev.lastTransitInstanceId !== null;
        const nextRetired = switchedFromKnownInstance
          ? retireTransitInstanceIdSet(prev.retiredTransitInstanceIds, prev.lastTransitInstanceId)
          : prev.retiredTransitInstanceIds;
        const nextInstanceEpoch = switchedFromKnownInstance
          ? prev.transitInstanceEpoch + 1
          : prev.transitInstanceEpoch;
        const effectiveTombstones = instanceChanged
          ? {}
          : pruneEndedWalkTombstones(prev.endedWalkTombstones, nowMs);
        const effectiveSeqByChar = instanceChanged ? {} : prev.lastTransitSeqByChar;
        const effectiveWsEpochByChar = switchedFromKnownInstance
          ? {}
          : prev.lastWsTransitEpochByChar;
        const baseTransits =
          switchedFromKnownInstance && incomingInstanceId
            ? purgeTransitsFromOtherInstances(prev.transitsByChar, incomingInstanceId)
            : prev.transitsByChar;
        const nextInstanceId = instanceChanged ? incomingInstanceId : prev.lastTransitInstanceId;
        const nextTransits = mergeTransitsFromCharacters(baseTransits, characters, {
          tombstones: effectiveTombstones,
          retiredInstanceIds: nextRetired,
          lastWsEpochByChar: effectiveWsEpochByChar,
          lastTransitSeqByChar: effectiveSeqByChar,
          pollStartEpoch,
          nowMs,
        });
        const nextSeqByChar = updateMaxTransitSeqMap(
          effectiveSeqByChar,
          characters,
          effectiveWsEpochByChar,
          nextRetired,
          pollStartEpoch,
        );
        const sanitizedCharacters = reconcilePolledCharactersTransits(
          characters,
          nextTransits,
          effectiveTombstones,
          nextRetired,
          effectiveWsEpochByChar,
          nextSeqByChar,
          pollStartEpoch,
          nowMs,
        );
        return {
          userRoomId: nextRoomId,
          characters: sanitizedCharacters,
          endedWalkTombstones: effectiveTombstones,
          lastWsTransitEpochByChar: effectiveWsEpochByChar,
          lastTransitSeqByChar: nextSeqByChar,
          lastTransitInstanceId: nextInstanceId,
          retiredTransitInstanceIds: nextRetired,
          transitInstanceEpoch: nextInstanceEpoch,
          transitsByChar: nextTransits,
          systemConfig: prev.systemConfig
            ? { ...prev.systemConfig, user_room_id: nextRoomId }
            : null,
          movedNotice: null,
        };
      });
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
      const incomingSeq =
        typeof transit.transit_seq === 'number' &&
        Number.isFinite(transit.transit_seq) &&
        transit.transit_seq >= 1
          ? Math.round(transit.transit_seq)
          : undefined;
      const incomingInstanceId =
        typeof transit.transit_instance_id === 'string' && transit.transit_instance_id.trim()
          ? transit.transit_instance_id.trim()
          : null;
      if (isCharacterTransitExpired(transit, undefined, nowMs)) {
        console.warn('[transit] dropped expired transit', {
          source: 'setCharacterTransit',
          character_id: charId,
          walk_id: transit.walk_id,
          arrive_at: transit.arrive_at,
        });
        get().clearCharacterTransit(charId, {
          walkId: transit.walk_id,
          transitSeq: incomingSeq,
          transitInstanceId: incomingInstanceId,
        });
        return;
      }
      set((prev) => {
        // T56: Reject packets from any retired backend instance whole.
        if (isTransitInstanceRetired(prev.retiredTransitInstanceIds, incomingInstanceId)) {
          return prev;
        }
        const instanceChanged =
          Boolean(incomingInstanceId) && incomingInstanceId !== prev.lastTransitInstanceId;
        const switchedFromKnownInstance =
          instanceChanged && prev.lastTransitInstanceId !== null;
        const nextRetired = switchedFromKnownInstance
          ? retireTransitInstanceIdSet(prev.retiredTransitInstanceIds, prev.lastTransitInstanceId)
          : prev.retiredTransitInstanceIds;
        const nextInstanceEpoch = switchedFromKnownInstance
          ? prev.transitInstanceEpoch + 1
          : prev.transitInstanceEpoch;
        let tombstones = instanceChanged
          ? {}
          : pruneEndedWalkTombstones(prev.endedWalkTombstones, nowMs);
        const baseSeqByChar = instanceChanged ? {} : prev.lastTransitSeqByChar;
        const baseWsEpochByChar = switchedFromKnownInstance ? {} : prev.lastWsTransitEpochByChar;
        const baseTransits =
          switchedFromKnownInstance && incomingInstanceId
            ? purgeTransitsFromOtherInstances(prev.transitsByChar, incomingInstanceId)
            : prev.transitsByChar;
        const baseCharacters =
          switchedFromKnownInstance && incomingInstanceId
            ? purgeCharactersTransitsFromOtherInstances(prev.characters, incomingInstanceId)
            : prev.characters;
        const clearStaleNotice =
          switchedFromKnownInstance &&
          Boolean(prev.movedNotice) &&
          prev.movedNotice?.transit_instance_id !== incomingInstanceId;
        const nextInstanceId = instanceChanged ? incomingInstanceId : prev.lastTransitInstanceId;

        if (isWalkIdTombstoned(tombstones, transit.walk_id, nowMs)) {
          return tombstones === prev.endedWalkTombstones &&
            nextInstanceId === prev.lastTransitInstanceId &&
            baseTransits === prev.transitsByChar
            ? prev
            : {
                endedWalkTombstones: tombstones,
                lastTransitSeqByChar: baseSeqByChar,
                lastWsTransitEpochByChar: baseWsEpochByChar,
                lastTransitInstanceId: nextInstanceId,
                retiredTransitInstanceIds: nextRetired,
                transitInstanceEpoch: nextInstanceEpoch,
                transitsByChar: baseTransits,
                ...(baseCharacters !== prev.characters ? { characters: baseCharacters } : {}),
                ...(clearStaleNotice ? { movedNotice: null } : {}),
              };
        }
        const prevMaxSeq = baseSeqByChar[charId];
        if (incomingSeq !== undefined && prevMaxSeq !== undefined && incomingSeq < prevMaxSeq) {
          return tombstones === prev.endedWalkTombstones &&
            nextInstanceId === prev.lastTransitInstanceId &&
            baseTransits === prev.transitsByChar
            ? prev
            : {
                endedWalkTombstones: tombstones,
                lastTransitSeqByChar: baseSeqByChar,
                lastWsTransitEpochByChar: baseWsEpochByChar,
                lastTransitInstanceId: nextInstanceId,
                retiredTransitInstanceIds: nextRetired,
                transitInstanceEpoch: nextInstanceEpoch,
                transitsByChar: baseTransits,
                ...(baseCharacters !== prev.characters ? { characters: baseCharacters } : {}),
                ...(clearStaleNotice ? { movedNotice: null } : {}),
              };
        }

        const existing = baseTransits[charId];
        const stabilized = stabilizeTransitAnchor(existing, transit, nowMs);
        // If anchor stabilization rejected the incoming stale packet whole, do not bump WS epoch.
        if (existing && stabilized === existing) {
          return tombstones === prev.endedWalkTombstones &&
            nextInstanceId === prev.lastTransitInstanceId &&
            baseTransits === prev.transitsByChar
            ? prev
            : {
                endedWalkTombstones: tombstones,
                lastTransitSeqByChar: baseSeqByChar,
                lastWsTransitEpochByChar: baseWsEpochByChar,
                lastTransitInstanceId: nextInstanceId,
                retiredTransitInstanceIds: nextRetired,
                transitInstanceEpoch: nextInstanceEpoch,
                transitsByChar: baseTransits,
                ...(baseCharacters !== prev.characters ? { characters: baseCharacters } : {}),
                ...(clearStaleNotice ? { movedNotice: null } : {}),
              };
        }

        // Replacing an older walk_id with a newer walk_id: tombstone the superseded walk_id too.
        if (existing?.walk_id && stabilized.walk_id && existing.walk_id !== stabilized.walk_id) {
          tombstones = recordEndedWalkTombstone(tombstones, existing.walk_id, nowMs);
        }

        const nextEpoch = prev.transitMutationEpoch + 1;
        const nextSeqByChar =
          incomingSeq !== undefined && (prevMaxSeq === undefined || incomingSeq > prevMaxSeq)
            ? { ...baseSeqByChar, [charId]: incomingSeq }
            : baseSeqByChar;
        const nextTransits = isSameTransit(existing, stabilized)
          ? baseTransits
          : {
              ...baseTransits,
              [charId]: stabilized,
            };

        return {
          endedWalkTombstones: tombstones,
          transitMutationEpoch: nextEpoch,
          transitInstanceEpoch: nextInstanceEpoch,
          retiredTransitInstanceIds: nextRetired,
          lastWsTransitEpochByChar: {
            ...baseWsEpochByChar,
            [charId]: nextEpoch,
          },
          lastTransitSeqByChar: nextSeqByChar,
          lastTransitInstanceId: nextInstanceId,
          ...(nextTransits !== prev.transitsByChar ? { transitsByChar: nextTransits } : {}),
          ...(baseCharacters !== prev.characters ? { characters: baseCharacters } : {}),
          ...(clearStaleNotice ? { movedNotice: null } : {}),
        };
      });
    },

    clearCharacterTransit: (characterId, opts) => {
      const charId = characterId.trim();
      if (!charId) return;
      const expectedWalkId =
        typeof opts?.walkId === 'string' && opts.walkId.trim() ? opts.walkId.trim() : '';
      const incomingSeq =
        typeof opts?.transitSeq === 'number' &&
        Number.isFinite(opts.transitSeq) &&
        opts.transitSeq >= 1
          ? Math.round(opts.transitSeq)
          : undefined;
      const incomingInstanceId =
        typeof opts?.transitInstanceId === 'string' && opts.transitInstanceId.trim()
          ? opts.transitInstanceId.trim()
          : null;
      const nowMs = Date.now();
      set((prev) => {
        // T56: Reject clear/cancel events from retired backend instances whole.
        if (isTransitInstanceRetired(prev.retiredTransitInstanceIds, incomingInstanceId)) {
          return prev;
        }
        const instanceChanged =
          Boolean(incomingInstanceId) && incomingInstanceId !== prev.lastTransitInstanceId;
        const switchedFromKnownInstance =
          instanceChanged && prev.lastTransitInstanceId !== null;
        const nextRetired = switchedFromKnownInstance
          ? retireTransitInstanceIdSet(prev.retiredTransitInstanceIds, prev.lastTransitInstanceId)
          : prev.retiredTransitInstanceIds;
        const nextInstanceEpoch = switchedFromKnownInstance
          ? prev.transitInstanceEpoch + 1
          : prev.transitInstanceEpoch;
        const baseTransits =
          switchedFromKnownInstance && incomingInstanceId
            ? purgeTransitsFromOtherInstances(prev.transitsByChar, incomingInstanceId)
            : prev.transitsByChar;
        const baseCharacters =
          switchedFromKnownInstance && incomingInstanceId
            ? purgeCharactersTransitsFromOtherInstances(prev.characters, incomingInstanceId)
            : prev.characters;
        const baseWsEpochByChar = switchedFromKnownInstance ? {} : prev.lastWsTransitEpochByChar;
        const clearStaleNotice =
          switchedFromKnownInstance &&
          Boolean(prev.movedNotice) &&
          prev.movedNotice?.transit_instance_id !== incomingInstanceId;
        const existing = baseTransits[charId];
        const charEntry = baseCharacters.find((c) => c.id === charId);
        const baseSeqByChar = instanceChanged ? {} : prev.lastTransitSeqByChar;
        const nextInstanceId = instanceChanged ? incomingInstanceId : prev.lastTransitInstanceId;
        const prevMaxSeq = baseSeqByChar[charId];
        const isStaleSeqClear =
          incomingSeq !== undefined && prevMaxSeq !== undefined && incomingSeq < prevMaxSeq;

        let tombstones = instanceChanged
          ? {}
          : pruneEndedWalkTombstones(prev.endedWalkTombstones, nowMs);
        if (expectedWalkId) {
          tombstones = recordEndedWalkTombstone(tombstones, expectedWalkId, nowMs);
        } else if (!isStaleSeqClear) {
          if (existing?.walk_id) {
            tombstones = recordEndedWalkTombstone(tombstones, existing.walk_id, nowMs);
          }
          if (charEntry?.transit?.walk_id) {
            tombstones = recordEndedWalkTombstone(tombstones, charEntry.transit.walk_id, nowMs);
          }
        }

        const shouldClearStoreTransit =
          Boolean(existing) &&
          !isStaleSeqClear &&
          (!expectedWalkId || !existing.walk_id || existing.walk_id === expectedWalkId);
        const nextTransitsByChar = shouldClearStoreTransit
          ? (() => {
              const next = { ...baseTransits };
              delete next[charId];
              return next;
            })()
          : baseTransits;

        let charsChanged = baseCharacters !== prev.characters;
        const nextCharacters = baseCharacters.map((ch) => {
          if (ch.id !== charId || !ch.transit) return ch;
          const matchesWalk = expectedWalkId
            ? !ch.transit.walk_id || ch.transit.walk_id === expectedWalkId
            : !isStaleSeqClear;
          if (!matchesWalk) return ch;
          charsChanged = true;
          return { ...ch, transit: null };
        });

        const nextSeqByChar =
          incomingSeq !== undefined && (prevMaxSeq === undefined || incomingSeq > prevMaxSeq)
            ? { ...baseSeqByChar, [charId]: incomingSeq }
            : baseSeqByChar;

        if (isStaleSeqClear) {
          if (
            !charsChanged &&
            nextTransitsByChar === prev.transitsByChar &&
            tombstones === prev.endedWalkTombstones &&
            nextSeqByChar === prev.lastTransitSeqByChar &&
            nextInstanceId === prev.lastTransitInstanceId
          ) {
            return prev;
          }
          return {
            endedWalkTombstones: tombstones,
            lastTransitInstanceId: nextInstanceId,
            lastWsTransitEpochByChar: baseWsEpochByChar,
            retiredTransitInstanceIds: nextRetired,
            transitInstanceEpoch: nextInstanceEpoch,
            ...(nextTransitsByChar !== prev.transitsByChar
              ? { transitsByChar: nextTransitsByChar }
              : {}),
            ...(charsChanged ? { characters: nextCharacters } : {}),
            ...(nextSeqByChar !== prev.lastTransitSeqByChar
              ? { lastTransitSeqByChar: nextSeqByChar }
              : {}),
            ...(clearStaleNotice ? { movedNotice: null } : {}),
          };
        }

        const nextEpoch = prev.transitMutationEpoch + 1;
        return {
          endedWalkTombstones: tombstones,
          transitMutationEpoch: nextEpoch,
          transitInstanceEpoch: nextInstanceEpoch,
          retiredTransitInstanceIds: nextRetired,
          lastWsTransitEpochByChar: {
            ...baseWsEpochByChar,
            [charId]: nextEpoch,
          },
          lastTransitSeqByChar: nextSeqByChar,
          lastTransitInstanceId: nextInstanceId,
          ...(nextTransitsByChar !== prev.transitsByChar
            ? { transitsByChar: nextTransitsByChar }
            : {}),
          ...(charsChanged ? { characters: nextCharacters } : {}),
          ...(clearStaleNotice ? { movedNotice: null } : {}),
        };
      });
    },

    syncTransitsFromCharacters: (chars, opts) => {
      if (!Array.isArray(chars)) return;
      const nowMs = Date.now();
      const pollStartEpoch = opts?.pollStartEpoch;
      const pollInstanceEpoch = opts?.pollInstanceEpoch;
      set((prev) => {
        // T56: If a reconnect or backend instance switch occurred after this poll started, skip whole.
        if (
          pollInstanceEpoch !== undefined &&
          prev.transitInstanceEpoch !== pollInstanceEpoch
        ) {
          return prev;
        }
        const incomingInstanceId = findIncomingTransitInstanceId(
          chars,
          prev.lastWsTransitEpochByChar,
          prev.retiredTransitInstanceIds,
          pollStartEpoch,
        );
        const instanceChanged =
          Boolean(incomingInstanceId) && incomingInstanceId !== prev.lastTransitInstanceId;
        const switchedFromKnownInstance =
          instanceChanged && prev.lastTransitInstanceId !== null;
        const nextRetired = switchedFromKnownInstance
          ? retireTransitInstanceIdSet(prev.retiredTransitInstanceIds, prev.lastTransitInstanceId)
          : prev.retiredTransitInstanceIds;
        const nextInstanceEpoch = switchedFromKnownInstance
          ? prev.transitInstanceEpoch + 1
          : prev.transitInstanceEpoch;
        const effectiveTombstones = instanceChanged
          ? {}
          : pruneEndedWalkTombstones(prev.endedWalkTombstones, nowMs);
        const effectiveSeqByChar = instanceChanged ? {} : prev.lastTransitSeqByChar;
        const effectiveWsEpochByChar = switchedFromKnownInstance
          ? {}
          : prev.lastWsTransitEpochByChar;
        const baseTransits =
          switchedFromKnownInstance && incomingInstanceId
            ? purgeTransitsFromOtherInstances(prev.transitsByChar, incomingInstanceId)
            : prev.transitsByChar;
        const baseCharacters =
          switchedFromKnownInstance && incomingInstanceId
            ? purgeCharactersTransitsFromOtherInstances(prev.characters, incomingInstanceId)
            : prev.characters;
        const clearStaleNotice =
          switchedFromKnownInstance &&
          Boolean(prev.movedNotice) &&
          prev.movedNotice?.transit_instance_id !== incomingInstanceId;
        const nextInstanceId = instanceChanged ? incomingInstanceId : prev.lastTransitInstanceId;
        const next = mergeTransitsFromCharacters(baseTransits, chars, {
          tombstones: effectiveTombstones,
          retiredInstanceIds: nextRetired,
          lastWsEpochByChar: effectiveWsEpochByChar,
          lastTransitSeqByChar: effectiveSeqByChar,
          pollStartEpoch,
          nowMs,
        });
        const nextSeqByChar = updateMaxTransitSeqMap(
          effectiveSeqByChar,
          chars,
          effectiveWsEpochByChar,
          nextRetired,
          pollStartEpoch,
        );
        if (
          next === prev.transitsByChar &&
          baseCharacters === prev.characters &&
          effectiveTombstones === prev.endedWalkTombstones &&
          effectiveWsEpochByChar === prev.lastWsTransitEpochByChar &&
          nextSeqByChar === prev.lastTransitSeqByChar &&
          nextInstanceId === prev.lastTransitInstanceId &&
          nextRetired === prev.retiredTransitInstanceIds &&
          nextInstanceEpoch === prev.transitInstanceEpoch &&
          !clearStaleNotice
        ) {
          return prev;
        }
        return {
          endedWalkTombstones: effectiveTombstones,
          lastWsTransitEpochByChar: effectiveWsEpochByChar,
          lastTransitSeqByChar: nextSeqByChar,
          lastTransitInstanceId: nextInstanceId,
          retiredTransitInstanceIds: nextRetired,
          transitInstanceEpoch: nextInstanceEpoch,
          transitsByChar: next,
          ...(baseCharacters !== prev.characters ? { characters: baseCharacters } : {}),
          ...(clearStaleNotice ? { movedNotice: null } : {}),
        };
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
  activeTransit?: CharacterTransit | null,
  nowMs = Date.now(),
): boolean {
  const effectiveTransit = activeTransit !== undefined ? activeTransit : char.transit;
  if (effectiveTransit && !isCharacterTransitExpired(effectiveTransit, undefined, nowMs)) {
    // Physical location semantics: during `dressing`, the character is still physically in `from_room_id`;
    // once `walking`, they have departed and are in transit.
    if (isTransitDressing(effectiveTransit, nowMs)) {
      if (userRoomId) {
        return effectiveTransit.from_room_id === userRoomId;
      }
      return Boolean(char.same_room_as_user);
    }
    return false;
  }
  if (userRoomId && char.room_id) {
    return char.room_id === userRoomId;
  }
  if (char.same_room_as_user) return true;
  return false;
}
