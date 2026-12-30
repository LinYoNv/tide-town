import { create } from 'zustand';
import {
  ApiError,
  api,
  getApiBase,
  isCapacitorNative,
  isCharacterTransitExpired,
  normalizeMapConfig,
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
  TimeOfDay,
  TimeOfDayChoice,
  ToastItem,
  TownPlace,
  WorldSummary,
} from '../lib/types';
import { listWorlds } from '../lib/worldApi';
import {
  applyWorldThemeToDocument,
  clearStoredWorldTodOverride,
  extractWorldTodOverride,
  readNightUiFollowEnabled,
  readStoredLastTz,
  readStoredTodChoice,
  readStoredWorldId,
  readStoredWorldThemeKey,
  readStoredWorldTodOverride,
  resolveEffectiveTod,
  writeNightUiFollowEnabled,
  writeStoredTodChoice,
  writeStoredWorldTodOverride,
} from '../lib/worldThemes';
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

export interface TodOverrideReadToken {
  startTodRev: number;
  startWorldId: string | null;
  requestSeq: number;
}

export interface CommitHttpMapTodOverrideOptions extends TodOverrideReadToken {
  worldId: string | null;
  /** Optional world payload used only for cold-boot hydration when `activeWorld` is still null. */
  hydrateWorldIfEmpty?: WorldSummary | null;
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
  todChoice: TimeOfDayChoice;
  mapTodOverride: TimeOfDay | null;
  nightUiFollowEnabled: boolean;
  effectiveTod: TimeOfDay;
  places: TownPlace[];
  userRoomId: string | null;
  characters: Character[];
  transitsByChar: Record<string, CharacterTransit>;
  endedWalkTombstones: EndedWalkTombstones;
  worldStateEpoch: number;
  todOverrideMutationRev: number;
  todOverrideMutationWorldId: string | null;
  lastCommittedTodHttpSeq: number;
  lastCommittedTodHttpWorldId: string | null;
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
  setTodChoice: (choice: TimeOfDayChoice) => void;
  setMapTodOverride: (override: TimeOfDay | null, opts?: { worldId?: string | null }) => void;
  beginTodOverrideRead: () => TodOverrideReadToken;
  commitHttpMapTodOverride: (
    override: TimeOfDay | null,
    opts: CommitHttpMapTodOverrideOptions,
  ) => TimeOfDay | null;
  setNightUiFollowEnabled: (enabled: boolean) => void;
  syncEffectiveTod: () => void;
  handleWorldSwitched: (opts?: {
    world?: WorldSummary | null;
    userRoomId?: string | null;
    mapTodOverride?: TimeOfDay | null;
  }) => void;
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
let todOverrideHttpReadSeq = 0;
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

function resolveStoreTimezone(systemConfig: SystemConfig | null): string {
  const configured = systemConfig?.system_timezone?.trim();
  if (configured) return configured;
  return readStoredLastTz() ?? '';
}

function normalizeOptionalTimeOfDay(value: TimeOfDay | null | undefined): TimeOfDay | null {
  if (value === 'morning' || value === 'afternoon' || value === 'dusk' || value === 'night') {
    return value;
  }
  return null;
}

function normalizeTimeOfDayChoice(value: TimeOfDayChoice): TimeOfDayChoice {
  if (
    value === 'auto' ||
    value === 'morning' ||
    value === 'afternoon' ||
    value === 'dusk' ||
    value === 'night'
  ) {
    return value;
  }
  return 'auto';
}

function deriveWorldMapTodOverride(
  world: WorldSummary | null | undefined,
  prevWorld: WorldSummary | null,
  prevOverride: TimeOfDay | null,
): TimeOfDay | null {
  if (!world) return null;
  if (world.map_config !== undefined) {
    return extractWorldTodOverride(world);
  }
  if (prevWorld && prevWorld.id === world.id) {
    return prevOverride;
  }
  return null;
}

function applyTodOverrideToWorld(
  world: WorldSummary | null,
  override: TimeOfDay | null,
): WorldSummary | null {
  if (!world) return null;
  if (world.map_config && world.map_config.time_of_day_override === override) {
    return world;
  }
  return {
    ...world,
    map_config: {
      ...(world.map_config ?? {}),
      time_of_day_override: override,
    },
  };
}

function syncWorldTodOverrideInList(
  worlds: WorldSummary[],
  worldId: string | null | undefined,
  override: TimeOfDay | null,
): WorldSummary[] {
  if (!worldId) return worlds;
  let changed = false;
  const next = worlds.map((w) => {
    if (w.id !== worldId) return w;
    const patched = applyTodOverrideToWorld(w, override);
    if (patched && patched !== w) {
      changed = true;
      return patched;
    }
    return w;
  });
  return changed ? next : worlds;
}

function normalizeOptionalWorldId(value: string | null | undefined): string | null {
  return typeof value === 'string' && value.trim() ? value.trim() : null;
}

function shouldPreserveCurrentTodOverrideForHttpRead(params: {
  token: TodOverrideReadToken;
  targetWorldId: string | null;
  prev: {
    activeWorld: WorldSummary | null;
    todOverrideMutationRev: number;
    todOverrideMutationWorldId: string | null;
    lastCommittedTodHttpSeq: number;
    lastCommittedTodHttpWorldId: string | null;
  };
}): boolean {
  const { token, targetWorldId, prev } = params;
  const startWorldId = normalizeOptionalWorldId(token.startWorldId);

  // Guard 1: Same-world authoritative local/WS mutation occurred after this HTTP read started.
  if (prev.todOverrideMutationRev !== token.startTodRev) {
    if (targetWorldId === null) {
      return prev.activeWorld === null && startWorldId === null;
    }
    if (startWorldId !== null) {
      if (targetWorldId === startWorldId) return true;
    } else if (prev.activeWorld !== null) {
      if (targetWorldId === prev.activeWorld.id) return true;
    } else if (
      prev.todOverrideMutationWorldId === null ||
      targetWorldId === prev.todOverrideMutationWorldId
    ) {
      return true;
    }
  }

  // Guard 2: A newer overlapping HTTP read for the same world already committed its TOD override.
  if (
    token.requestSeq < prev.lastCommittedTodHttpSeq &&
    prev.lastCommittedTodHttpWorldId === targetWorldId
  ) {
    return true;
  }

  return false;
}

export const useAppStore = create<AppState>((set, get) => {
  const applyCurrentTheme = (
    worldOverride?: WorldSummary | null,
    opts?: { preserveCachedWorldOnPending?: boolean },
  ) => {
    const state = get();
    const tz = resolveStoreTimezone(state.systemConfig);
    const effectiveTod = resolveEffectiveTod(state.todChoice, state.mapTodOverride, tz);
    if (effectiveTod !== state.effectiveTod) {
      set({ effectiveTod });
    }
    const targetWorld = worldOverride !== undefined ? worldOverride : state.activeWorld;
    if (
      opts?.preserveCachedWorldOnPending &&
      !targetWorld &&
      state.authStatus !== 'unauthenticated' &&
      !state.bootstrapLoaded
    ) {
      const cachedKey = readStoredWorldThemeKey();
      const cachedWorldId = readStoredWorldId();
      applyWorldThemeToDocument(
        cachedKey
          ? { id: cachedWorldId ?? undefined, name: '', theme_key: cachedKey }
          : null,
        {
          effectiveTod,
          nightUiFollowEnabled: state.nightUiFollowEnabled,
          tz: tz || null,
        },
      );
      return;
    }
    applyWorldThemeToDocument(targetWorld, {
      effectiveTod,
      nightUiFollowEnabled: state.nightUiFollowEnabled,
      tz: tz || null,
    });
  };

  const handleAuthLost = () => {
    cancelPendingWorldRefresh();
    phoneUnreadMutationEpoch += 1;
    phoneRoomMutationEpoch.clear();
    lastPhoneUnreadRefreshAt = 0;
    rerunPhoneUnreadQueued = false;
    clearStoredWorldTodOverride();
    set((prev) => {
      const tz = resolveStoreTimezone(prev.systemConfig);
      return {
        authStatus: 'unauthenticated',
        bootstrapLoaded: false,
        bootstrapError: null,
        activeWorld: null,
        worlds: [],
        mapTodOverride: null,
        effectiveTod: resolveEffectiveTod(prev.todChoice, null, tz),
        transitsByChar: {},
        endedWalkTombstones: {},
        worldStateEpoch: prev.worldStateEpoch + 1,
        todOverrideMutationRev: prev.todOverrideMutationRev + 1,
        todOverrideMutationWorldId: null,
        lastCommittedTodHttpSeq: 0,
        lastCommittedTodHttpWorldId: null,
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
      };
    });
    applyCurrentTheme(null);
  };

  // Fail-closed: any 401 on protected HTTP endpoint or 4401 WS close returns user to LoginGate
  setUnauthorizedHandler(handleAuthLost);
  townWs.onAuthError(handleAuthLost);

  // Sync active world, theme, map, and user room state on WS events
  townWs.subscribeTypes(['world.switched', 'world.updated', 'map.updated', 'user.moved'], (msg) => {
    if (get().authStatus !== 'authenticated') return;
    if (msg.type === 'world.switched') {
      const msgMapConfig =
        msg.map_config && typeof msg.map_config === 'object' && !Array.isArray(msg.map_config)
          ? normalizeMapConfig(msg.map_config)
          : undefined;
      const worldObj =
        msg.world && typeof msg.world === 'object' && !Array.isArray(msg.world)
          ? (msg.world as Record<string, unknown>)
          : null;
      const worldRaw = worldObj
        ? normalizeWorldSummary({
            ...worldObj,
            ...(!worldObj.map_config && msgMapConfig ? { map_config: msgMapConfig } : {}),
          })
        : null;
      const nextUserRoomId =
        typeof msg.user_room_id === 'string' && msg.user_room_id ? msg.user_room_id : undefined;
      const explicitOverride =
        msgMapConfig !== undefined
          ? (msgMapConfig.time_of_day_override ?? null)
          : worldRaw?.map_config !== undefined
            ? extractWorldTodOverride(worldRaw)
            : undefined;
      get().handleWorldSwitched({
        world: worldRaw ? { ...worldRaw, is_active: true } : undefined,
        userRoomId: nextUserRoomId,
        ...(explicitOverride !== undefined ? { mapTodOverride: explicitOverride } : {}),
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
            set((prev) => ({
              systemConfig: cfg,
              effectiveTod: resolveEffectiveTod(
                prev.todChoice,
                prev.mapTodOverride,
                resolveStoreTimezone(cfg),
              ),
            }));
            applyCurrentTheme(undefined, { preserveCachedWorldOnPending: true });
          }
        })
        .catch(() => {
          // ignore transient sync error
        });
      return;
    }

    if (msg.type === 'world.updated') {
      const msgMapConfig =
        msg.map_config && typeof msg.map_config === 'object' && !Array.isArray(msg.map_config)
          ? normalizeMapConfig(msg.map_config)
          : undefined;
      const worldObj =
        msg.world && typeof msg.world === 'object' && !Array.isArray(msg.world)
          ? (msg.world as Record<string, unknown>)
          : null;
      const worldRaw = worldObj
        ? normalizeWorldSummary({
            ...worldObj,
            ...(!worldObj.map_config && msgMapConfig ? { map_config: msgMapConfig } : {}),
          })
        : null;
      const curActive = get().activeWorld;
      if (worldRaw && curActive && worldRaw.id === curActive.id) {
        get().setActiveWorld({
          ...curActive,
          ...worldRaw,
          map_config: worldRaw.map_config,
          is_active: true,
        });
      }
      void get().loadWorlds();
      return;
    }

    if (msg.type === 'map.updated') {
      const rawMapCfg =
        msg.map_config && typeof msg.map_config === 'object' && !Array.isArray(msg.map_config)
          ? (msg.map_config as Record<string, unknown>)
          : null;
      if (rawMapCfg && 'time_of_day_override' in rawMapCfg) {
        const msgWorldId =
          typeof msg.world_id === 'string' && msg.world_id.trim() ? msg.world_id.trim() : null;
        const curActive = get().activeWorld;
        if (!msgWorldId || !curActive || msgWorldId === curActive.id) {
          const normalized = normalizeMapConfig(rawMapCfg);
          get().setMapTodOverride(
            normalized.time_of_day_override ?? null,
            msgWorldId ? { worldId: msgWorldId } : undefined,
          );
        }
      }
      return;
    }

    if (msg.type === 'user.moved') {
      const msgWorldId =
        typeof msg.world_id === 'string' && msg.world_id.trim() ? msg.world_id.trim() : null;
      const curActive = get().activeWorld;
      if (msgWorldId && curActive && msgWorldId !== curActive.id) {
        return;
      }
      const nextRoomId =
        typeof msg.to_room_id === 'string' && msg.to_room_id.trim()
          ? msg.to_room_id.trim()
          : typeof msg.user_room_id === 'string' && msg.user_room_id.trim()
            ? msg.user_room_id.trim()
            : null;
      if (!nextRoomId) return;

      set((prev) => {
        if (msgWorldId && prev.activeWorld && msgWorldId !== prev.activeWorld.id) {
          return prev;
        }
        const nextSystemConfig =
          prev.systemConfig && prev.systemConfig.user_room_id !== nextRoomId
            ? { ...prev.systemConfig, user_room_id: nextRoomId }
            : prev.systemConfig;
        if (prev.userRoomId === nextRoomId && nextSystemConfig === prev.systemConfig) {
          return prev;
        }
        return {
          userRoomId: nextRoomId,
          systemConfig: nextSystemConfig,
        };
      });

      if (msg.source === 'joint_move') {
        void get().refreshWorld({ immediate: true });
      }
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

  const initialTodChoice = readStoredTodChoice();
  const initialNightUiFollowEnabled = readNightUiFollowEnabled();
  const initialCachedWorldTheme = readStoredWorldThemeKey();
  const initialMapTodOverride = initialCachedWorldTheme
    ? readStoredWorldTodOverride(readStoredWorldId())
    : null;
  const initialEffectiveTod = resolveEffectiveTod(
    initialTodChoice,
    initialMapTodOverride,
    readStoredLastTz() ?? '',
  );

  return {
    authStatus: 'checking',
    authCheckedOnce: false,
    bootstrapLoaded: false,
    bootstrapLoading: false,
    bootstrapError: null,

    systemConfig: null,
    activeWorld: null,
    worlds: [],
    todChoice: initialTodChoice,
    mapTodOverride: initialMapTodOverride,
    nightUiFollowEnabled: initialNightUiFollowEnabled,
    effectiveTod: initialEffectiveTod,
    places: [],
    userRoomId: null,
    characters: [],
    transitsByChar: {},
    endedWalkTombstones: {},
    worldStateEpoch: 0,
    todOverrideMutationRev: 0,
    todOverrideMutationWorldId: null,
    lastCommittedTodHttpSeq: 0,
    lastCommittedTodHttpWorldId: null,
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
          clearStoredWorldTodOverride();
          set((prev) => ({
            authStatus: 'unauthenticated',
            authCheckedOnce: true,
            bootstrapError: null,
            activeWorld: null,
            mapTodOverride: null,
            todOverrideMutationRev: prev.todOverrideMutationRev + 1,
            todOverrideMutationWorldId: null,
            lastCommittedTodHttpSeq: 0,
            lastCommittedTodHttpWorldId: null,
            effectiveTod: resolveEffectiveTod(
              prev.todChoice,
              null,
              resolveStoreTimezone(prev.systemConfig),
            ),
            transitsByChar: {},
            movedNotice: null,
          }));
          applyCurrentTheme(null);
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
      clearStoredWorldTodOverride();
      set((prev) => ({
        authStatus: 'unauthenticated',
        bootstrapLoaded: false,
        bootstrapError: null,
        systemConfig: null,
        activeWorld: null,
        worlds: [],
        mapTodOverride: null,
        effectiveTod: resolveEffectiveTod(prev.todChoice, null, readStoredLastTz() ?? ''),
        places: [],
        characters: [],
        transitsByChar: {},
        endedWalkTombstones: {},
        worldStateEpoch: prev.worldStateEpoch + 1,
        todOverrideMutationRev: prev.todOverrideMutationRev + 1,
        todOverrideMutationWorldId: null,
        lastCommittedTodHttpSeq: 0,
        lastCommittedTodHttpWorldId: null,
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
      applyCurrentTheme(null);
    },

    loadWorlds: async () => {
      if (get().authStatus !== 'authenticated') return;
      const reqWorldEpoch = get().worldStateEpoch;
      const readToken = get().beginTodOverrideRead();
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
          const targetWorldId = active?.id ?? null;
          // If a newer HTTP read already hydrated a different active world in this epoch
          // (e.g. cold-boot race), drop this older cross-world snapshot instead of switching backwards.
          if (
            readToken.requestSeq < prev.lastCommittedTodHttpSeq &&
            prev.activeWorld !== null &&
            prev.activeWorld.id !== targetWorldId
          ) {
            return prev;
          }
          committed = true;
          const preserveCurrentTodOverride = shouldPreserveCurrentTodOverrideForHttpRead({
            token: readToken,
            targetWorldId,
            prev,
          });
          const nextMapOverride = preserveCurrentTodOverride
            ? prev.mapTodOverride
            : deriveWorldMapTodOverride(active, prev.activeWorld, prev.mapTodOverride);
          const mergedActiveWorld = preserveCurrentTodOverride
            ? applyTodOverrideToWorld(active, nextMapOverride)
            : active;
          const mergedWorlds = preserveCurrentTodOverride
            ? syncWorldTodOverrideInList(res.worlds, mergedActiveWorld?.id ?? null, nextMapOverride)
            : res.worlds;
          const nextEffectiveTod = resolveEffectiveTod(
            prev.todChoice,
            nextMapOverride,
            resolveStoreTimezone(prev.systemConfig),
          );
          // T64 & T65: Discovering a different active world via HTTP advances worldStateEpoch
          // and clears stale world transits identically to handleWorldSwitched.
          const discoveredWorldSwitch =
            prev.activeWorld !== null && prev.activeWorld.id !== (mergedActiveWorld?.id ?? null);
          const shouldAdvanceHttpSeq =
            !preserveCurrentTodOverride &&
            (active === null || active.map_config !== undefined || discoveredWorldSwitch);
          const httpSeqPatch = shouldAdvanceHttpSeq
            ? {
                lastCommittedTodHttpSeq: readToken.requestSeq,
                lastCommittedTodHttpWorldId: mergedActiveWorld?.id ?? null,
              }
            : {};
          if (discoveredWorldSwitch) {
            return {
              worlds: mergedWorlds,
              activeWorld: mergedActiveWorld,
              mapTodOverride: nextMapOverride,
              effectiveTod: nextEffectiveTod,
              worldStateEpoch: prev.worldStateEpoch + 1,
              todOverrideMutationRev: prev.todOverrideMutationRev + 1,
              todOverrideMutationWorldId: mergedActiveWorld?.id ?? null,
              lastCommittedTodHttpSeq: readToken.requestSeq,
              lastCommittedTodHttpWorldId: mergedActiveWorld?.id ?? null,
              transitMutationEpoch: prev.transitMutationEpoch + 1,
              transitsByChar: {},
              endedWalkTombstones: {},
              lastWsTransitEpochByChar: {},
              lastTransitSeqByChar: {},
              movedNotice: null,
            };
          }
          return {
            worlds: mergedWorlds,
            activeWorld: mergedActiveWorld,
            mapTodOverride: nextMapOverride,
            effectiveTod: nextEffectiveTod,
            ...httpSeqPatch,
          };
        });
        if (committed) {
          const latestState = get();
          writeStoredWorldTodOverride(
            latestState.activeWorld?.id ?? null,
            latestState.mapTodOverride,
          );
          applyCurrentTheme(latestState.activeWorld);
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
        const tz = resolveStoreTimezone(prev.systemConfig);
        if (!world) {
          const changed = prev.activeWorld !== null;
          return {
            activeWorld: null,
            mapTodOverride: null,
            effectiveTod: resolveEffectiveTod(prev.todChoice, null, tz),
            ...(changed
              ? {
                  worldStateEpoch: prev.worldStateEpoch + 1,
                  todOverrideMutationRev: prev.todOverrideMutationRev + 1,
                  todOverrideMutationWorldId: null,
                  lastCommittedTodHttpSeq: 0,
                  lastCommittedTodHttpWorldId: null,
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
        const mergedWorld: WorldSummary =
          !switchedWorld &&
          prev.activeWorld &&
          world.map_config === undefined &&
          prev.activeWorld.map_config !== undefined
            ? { ...world, map_config: prev.activeWorld.map_config, is_active: true }
            : { ...world, is_active: true };
        const exists = prev.worlds.some((w) => w.id === mergedWorld.id);
        const nextWorlds = exists
          ? prev.worlds.map((w) =>
              w.id === mergedWorld.id
                ? {
                    ...w,
                    ...mergedWorld,
                    map_config: mergedWorld.map_config ?? w.map_config,
                    is_active: true,
                  }
                : { ...w, is_active: false },
            )
          : [...prev.worlds.map((w) => ({ ...w, is_active: false })), mergedWorld];
        const nextMapOverride = deriveWorldMapTodOverride(
          mergedWorld,
          prev.activeWorld,
          prev.mapTodOverride,
        );
        const nextEffectiveTod = resolveEffectiveTod(prev.todChoice, nextMapOverride, tz);
        const todOverrideMutated =
          switchedWorld ||
          world.map_config !== undefined ||
          nextMapOverride !== prev.mapTodOverride;
        return {
          activeWorld: mergedWorld,
          worlds: nextWorlds,
          mapTodOverride: nextMapOverride,
          effectiveTod: nextEffectiveTod,
          ...(todOverrideMutated
            ? {
                todOverrideMutationRev: prev.todOverrideMutationRev + 1,
                todOverrideMutationWorldId: mergedWorld.id,
              }
            : {}),
          ...(switchedWorld
            ? {
                worldStateEpoch: prev.worldStateEpoch + 1,
                lastCommittedTodHttpSeq: 0,
                lastCommittedTodHttpWorldId: null,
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
      const latestState = get();
      writeStoredWorldTodOverride(latestState.activeWorld?.id ?? null, latestState.mapTodOverride);
      applyCurrentTheme(latestState.activeWorld);
    },

    setTodChoice: (choice) => {
      const nextChoice = normalizeTimeOfDayChoice(choice);
      writeStoredTodChoice(nextChoice);
      set((prev) => ({
        todChoice: nextChoice,
        effectiveTod: resolveEffectiveTod(
          nextChoice,
          prev.mapTodOverride,
          resolveStoreTimezone(prev.systemConfig),
        ),
      }));
      applyCurrentTheme(undefined, { preserveCachedWorldOnPending: true });
    },

    setMapTodOverride: (override, opts) => {
      const nextOverride = normalizeOptionalTimeOfDay(override);
      const explicitWorldId =
        typeof opts?.worldId === 'string' && opts.worldId.trim() ? opts.worldId.trim() : null;
      let changed = false;
      let currentWorldId: string | null = null;
      set((prev) => {
        currentWorldId = prev.activeWorld?.id ?? explicitWorldId ?? readStoredWorldId();
        const nextEffectiveTod = resolveEffectiveTod(
          prev.todChoice,
          nextOverride,
          resolveStoreTimezone(prev.systemConfig),
        );
        const nextActiveWorld = applyTodOverrideToWorld(prev.activeWorld, nextOverride);
        const activeWorldNeedsUpdate = nextActiveWorld !== prev.activeWorld;
        const nextWorlds = syncWorldTodOverrideInList(
          prev.worlds,
          prev.activeWorld?.id ?? explicitWorldId,
          nextOverride,
        );
        const worldsNeedUpdate = nextWorlds !== prev.worlds;
        changed =
          prev.mapTodOverride !== nextOverride ||
          prev.effectiveTod !== nextEffectiveTod ||
          activeWorldNeedsUpdate;
        return {
          ...(activeWorldNeedsUpdate ? { activeWorld: nextActiveWorld } : {}),
          ...(worldsNeedUpdate ? { worlds: nextWorlds } : {}),
          mapTodOverride: nextOverride,
          effectiveTod: nextEffectiveTod,
          todOverrideMutationRev: prev.todOverrideMutationRev + 1,
          todOverrideMutationWorldId: prev.activeWorld?.id ?? explicitWorldId,
        };
      });
      writeStoredWorldTodOverride(currentWorldId, nextOverride);
      if (changed) {
        applyCurrentTheme(undefined, { preserveCachedWorldOnPending: true });
      }
    },

    beginTodOverrideRead: () => {
      todOverrideHttpReadSeq += 1;
      const state = get();
      return {
        startTodRev: state.todOverrideMutationRev,
        startWorldId: state.activeWorld?.id ?? null,
        requestSeq: todOverrideHttpReadSeq,
      };
    },

    commitHttpMapTodOverride: (override, opts) => {
      const nextOverride = normalizeOptionalTimeOfDay(override);
      const explicitWorldId = normalizeOptionalWorldId(opts.worldId);
      const startWorldId = normalizeOptionalWorldId(opts.startWorldId);
      let committed = false;
      let hydratedWorld = false;
      let resultOverride: TimeOfDay | null = get().mapTodOverride;

      set((prev) => {
        resultOverride = prev.mapTodOverride;
        if (prev.authStatus !== 'authenticated') {
          return prev;
        }
        const currentWorldId = prev.activeWorld?.id ?? null;

        // 1. Cross-world switch / world mismatch guard: ignore stale HTTP snapshots
        //    if the active world changed/cleared since this read started or differs from target.
        if (startWorldId !== null && currentWorldId !== startWorldId) {
          return prev;
        }
        if (currentWorldId !== null && explicitWorldId !== currentWorldId) {
          return prev;
        }

        const targetWorldId = currentWorldId ?? explicitWorldId;
        const preserveCurrent = shouldPreserveCurrentTodOverrideForHttpRead({
          token: {
            startTodRev: opts.startTodRev,
            startWorldId,
            requestSeq: opts.requestSeq,
          },
          targetWorldId,
          prev,
        });

        const coldBootWorld =
          prev.activeWorld === null && opts.hydrateWorldIfEmpty
            ? opts.hydrateWorldIfEmpty
            : null;

        // 2 & 3. Preserve current override when a newer local/WS mutation or newer HTTP read won.
        if (preserveCurrent) {
          resultOverride = prev.mapTodOverride;
          if (!coldBootWorld) {
            return prev;
          }
          const patchedWorld: WorldSummary = {
            ...(applyTodOverrideToWorld(coldBootWorld, prev.mapTodOverride) ?? coldBootWorld),
            is_active: true,
          };
          const exists = prev.worlds.some((w) => w.id === patchedWorld.id);
          const nextWorlds = exists
            ? syncWorldTodOverrideInList(
                prev.worlds.map((w) =>
                  w.id === patchedWorld.id
                    ? { ...w, ...patchedWorld, is_active: true }
                    : { ...w, is_active: false },
                ),
                patchedWorld.id,
                prev.mapTodOverride,
              )
            : [...prev.worlds.map((w) => ({ ...w, is_active: false })), patchedWorld];
          hydratedWorld = true;
          return {
            activeWorld: patchedWorld,
            worlds: nextWorlds,
          };
        }

        // 4. All guards passed: adopt HTTP override and record lastCommittedTodHttpSeq
        //    without incrementing todOverrideMutationRev.
        committed = true;
        resultOverride = nextOverride;
        const tz = resolveStoreTimezone(prev.systemConfig);
        const nextEffectiveTod = resolveEffectiveTod(prev.todChoice, nextOverride, tz);
        const baseActiveWorld =
          prev.activeWorld ?? (coldBootWorld ? { ...coldBootWorld, is_active: true } : null);
        const nextActiveWorld = applyTodOverrideToWorld(baseActiveWorld, nextOverride);
        const activeWorldChanged = nextActiveWorld !== prev.activeWorld;
        let nextWorlds = prev.worlds;
        if (coldBootWorld && nextActiveWorld) {
          hydratedWorld = true;
          const exists = prev.worlds.some((w) => w.id === nextActiveWorld.id);
          nextWorlds = exists
            ? prev.worlds.map((w) =>
                w.id === nextActiveWorld.id
                  ? { ...w, ...nextActiveWorld, is_active: true }
                  : { ...w, is_active: false },
              )
            : [...prev.worlds.map((w) => ({ ...w, is_active: false })), nextActiveWorld];
        } else {
          nextWorlds = syncWorldTodOverrideInList(prev.worlds, targetWorldId, nextOverride);
        }
        const worldsChanged = nextWorlds !== prev.worlds;
        return {
          ...(activeWorldChanged ? { activeWorld: nextActiveWorld } : {}),
          ...(worldsChanged ? { worlds: nextWorlds } : {}),
          mapTodOverride: nextOverride,
          effectiveTod: nextEffectiveTod,
          lastCommittedTodHttpSeq: opts.requestSeq,
          lastCommittedTodHttpWorldId: targetWorldId,
        };
      });

      if (committed || hydratedWorld) {
        const latestState = get();
        const persistWorldId =
          latestState.activeWorld?.id ?? explicitWorldId ?? readStoredWorldId();
        writeStoredWorldTodOverride(persistWorldId, latestState.mapTodOverride);
        if (hydratedWorld) {
          applyCurrentTheme(latestState.activeWorld);
        } else {
          applyCurrentTheme(undefined, { preserveCachedWorldOnPending: true });
        }
      }

      return resultOverride;
    },

    setNightUiFollowEnabled: (enabled) => {
      const nextEnabled = Boolean(enabled);
      writeNightUiFollowEnabled(nextEnabled);
      set((prev) => ({
        nightUiFollowEnabled: nextEnabled,
        effectiveTod: resolveEffectiveTod(
          prev.todChoice,
          prev.mapTodOverride,
          resolveStoreTimezone(prev.systemConfig),
        ),
      }));
      applyCurrentTheme(undefined, { preserveCachedWorldOnPending: true });
    },

    syncEffectiveTod: () => {
      set((prev) => {
        const nextEffectiveTod = resolveEffectiveTod(
          prev.todChoice,
          prev.mapTodOverride,
          resolveStoreTimezone(prev.systemConfig),
        );
        if (prev.effectiveTod === nextEffectiveTod) {
          return prev;
        }
        return { effectiveTod: nextEffectiveTod };
      });
      applyCurrentTheme(undefined, { preserveCachedWorldOnPending: true });
    },

    handleWorldSwitched: (opts) => {
      const nextWorld = opts?.world;
      const nextUserRoomId = opts?.userRoomId;
      const explicitOverride = opts?.mapTodOverride;
      set((prev) => {
        let nextWorlds = prev.worlds;
        let activeWorld = prev.activeWorld;
        if (nextWorld !== undefined) {
          if (nextWorld === null) {
            activeWorld = null;
          } else {
            const normalizedWorld: WorldSummary = { ...nextWorld, is_active: true };
            const exists = prev.worlds.some((w) => w.id === normalizedWorld.id);
            nextWorlds = exists
              ? prev.worlds.map((w) =>
                  w.id === normalizedWorld.id
                    ? {
                        ...w,
                        ...normalizedWorld,
                        map_config: normalizedWorld.map_config ?? w.map_config,
                        is_active: true,
                      }
                    : { ...w, is_active: false },
                )
              : [
                  ...prev.worlds.map((w) => ({ ...w, is_active: false })),
                  normalizedWorld,
                ];
            activeWorld = normalizedWorld;
          }
        }
        const nextMapOverride =
          explicitOverride !== undefined
            ? normalizeOptionalTimeOfDay(explicitOverride)
            : nextWorld !== undefined
              ? extractWorldTodOverride(nextWorld)
              : null;
        const syncedActiveWorld =
          activeWorld && explicitOverride !== undefined
            ? applyTodOverrideToWorld(activeWorld, nextMapOverride)
            : activeWorld;
        const syncedWorlds =
          syncedActiveWorld && explicitOverride !== undefined
            ? syncWorldTodOverrideInList(nextWorlds, syncedActiveWorld.id, nextMapOverride)
            : nextWorlds;
        return {
          activeWorld: syncedActiveWorld,
          worlds: syncedWorlds,
          mapTodOverride: nextMapOverride,
          effectiveTod: resolveEffectiveTod(
            prev.todChoice,
            nextMapOverride,
            resolveStoreTimezone(prev.systemConfig),
          ),
          userRoomId: nextUserRoomId !== undefined ? nextUserRoomId : prev.userRoomId,
          worldStateEpoch: prev.worldStateEpoch + 1,
          todOverrideMutationRev: prev.todOverrideMutationRev + 1,
          todOverrideMutationWorldId: syncedActiveWorld?.id ?? null,
          lastCommittedTodHttpSeq: 0,
          lastCommittedTodHttpWorldId: null,
          transitMutationEpoch: prev.transitMutationEpoch + 1,
          transitsByChar: {},
          endedWalkTombstones: {},
          lastWsTransitEpochByChar: {},
          lastTransitSeqByChar: {},
          movedNotice: null,
        };
      });
      const latestState = get();
      writeStoredWorldTodOverride(latestState.activeWorld?.id ?? null, latestState.mapTodOverride);
      if (nextWorld !== undefined) {
        applyCurrentTheme(latestState.activeWorld);
      } else {
        applyCurrentTheme(undefined, { preserveCachedWorldOnPending: true });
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
      const readToken = get().beginTodOverrideRead();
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
        let committed = false;
        set((prev) => {
          if (prev.authStatus !== 'authenticated' || prev.worldStateEpoch !== reqWorldEpoch) {
            return { bootstrapLoading: false };
          }
          committed = true;
          const candidateActiveWorld = worldsRes
            ? (worldsRes.worlds.find((w) => w.id === worldsRes.active_world_id) ??
                worldsRes.worlds.find((w) => w.is_active) ??
                worldsRes.worlds[0] ??
                null)
            : null;
          const staleCrossWorldBootstrapWorlds =
            worldsRes !== null &&
            readToken.requestSeq < prev.lastCommittedTodHttpSeq &&
            prev.activeWorld !== null &&
            prev.activeWorld.id !== (candidateActiveWorld?.id ?? null);
          const effectiveWorldsRes = staleCrossWorldBootstrapWorlds ? null : worldsRes;
          const rawNextWorlds = effectiveWorldsRes?.worlds ?? prev.worlds;
          const rawNextActiveWorld = effectiveWorldsRes
            ? candidateActiveWorld
            : prev.activeWorld;
          const targetWorldId = rawNextActiveWorld?.id ?? null;
          const preserveCurrentTodOverride =
            effectiveWorldsRes === null ||
            shouldPreserveCurrentTodOverrideForHttpRead({
              token: readToken,
              targetWorldId,
              prev,
            });
          const nextMapOverride = preserveCurrentTodOverride
            ? prev.mapTodOverride
            : deriveWorldMapTodOverride(rawNextActiveWorld, prev.activeWorld, prev.mapTodOverride);
          const nextActiveWorld =
            preserveCurrentTodOverride && effectiveWorldsRes !== null
              ? applyTodOverrideToWorld(rawNextActiveWorld, nextMapOverride)
              : rawNextActiveWorld;
          const nextWorlds =
            preserveCurrentTodOverride && effectiveWorldsRes !== null
              ? syncWorldTodOverrideInList(
                  rawNextWorlds,
                  nextActiveWorld?.id ?? null,
                  nextMapOverride,
                )
              : rawNextWorlds;
          const nextEffectiveTod = resolveEffectiveTod(
            prev.todChoice,
            nextMapOverride,
            resolveStoreTimezone(config),
          );
          const shouldAdvanceHttpSeq =
            effectiveWorldsRes !== null &&
            !preserveCurrentTodOverride &&
            (rawNextActiveWorld === null || rawNextActiveWorld.map_config !== undefined);
          const httpSeqPatch = shouldAdvanceHttpSeq
            ? {
                lastCommittedTodHttpSeq: readToken.requestSeq,
                lastCommittedTodHttpWorldId: nextActiveWorld?.id ?? null,
              }
            : {};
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
              mapTodOverride: nextMapOverride,
              effectiveTod: nextEffectiveTod,
              ...httpSeqPatch,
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
            mapTodOverride: nextMapOverride,
            effectiveTod: nextEffectiveTod,
            ...httpSeqPatch,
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
        const latestState = get();
        if (worldsRes !== null || latestState.activeWorld !== null) {
          writeStoredWorldTodOverride(
            latestState.activeWorld?.id ?? null,
            latestState.mapTodOverride,
          );
        }
        applyCurrentTheme(latestState.activeWorld);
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
