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
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  ArrowLeft,
  BookOpen,
  CalendarHeart,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Clock,
  CloudSun,
  Edit3,
  Globe,
  Home,
  ImagePlus,
  Layers,
  LayoutGrid,
  Loader2,
  Map as MapIcon,
  MapPin,
  MoonStar,
  Move,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Shirt,
  SlidersHorizontal,
  Sparkles,
  SunMedium,
  Theater,
  Trash2,
  Users,
  Wind,
  X,
} from 'lucide-react';
import { FridgeNotesCard } from '../components/FridgeNotesCard';
import { PlaceFloorplanView } from '../components/PlaceFloorplanView';
import { PlaceRoomsView } from '../components/PlaceRoomsView';
import { StorybookAvatar } from '../components/StorybookAvatar';
import { TownMapSvg } from '../components/TownMapSvg';
import { api, buildApiUrl, isCharacterTransitExpired } from '../lib/api';
import {
  formatIncomingTransitSummary,
  getNextDressingEndMs,
  runEpochScopedFetch,
  type EpochScopedFetchState,
} from '../lib/transitPhase';
import type {
  FloorItemInput,
  MapAssetRole,
  MapCharacterBrief,
  MapConfig,
  PlaceFloor,
  PlaceRoomDetail,
  SystemReadinessResponse,
  TimeOfDay,
  TimeOfDayChoice,
  TownDigestResponse,
  TownMapPlace,
} from '../lib/types';
import {
  getLocalClockInfo,
  getPlaceCategoryLabel,
  PLACE_CATEGORY_OPTIONS,
} from '../lib/worldThemes';
import { townWs } from '../lib/ws';
import {
  findRoomMeta,
  isSameRoomAsUser,
  useAppStore,
  type TodOverrideReadToken,
} from '../stores/appStore';

const DIGEST_COLLAPSED_KEY = 'rp_town_digest_collapsed';
const CUSTOM_WORLD_BANNER_DISMISSED_KEY = 'rp_town_custom_world_banner_dismissed';
const AMBIENT_ENABLED_STORAGE_KEY = 'rp_town_ambient_enabled';
const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--t-accent)]';
const MODAL_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C86D4E]';

const TOD_LABELS: Record<TimeOfDay, string> = {
  morning: '清晨',
  afternoon: '午后',
  dusk: '黄昏',
  night: '深夜',
};

const FLOORPLAN_BG_MODE_LABELS: Record<PlaceFloor['bg_mode'], string> = {
  preset: '水彩预设',
  custom: '自定义',
  svg: '建筑简图',
};

const DEFAULT_PLACE_FLOOR: PlaceFloor = {
  id: '1f',
  name: '一楼',
  sort_order: 1,
  image_url: null,
  has_preset: false,
  bg_mode: 'svg',
};

/**
 * Pending destructive map-background action. Every entry here physically deletes
 * custom / AI generated image files from disk, so it is guarded by a confirm dialog.
 */
type MapBgDestructiveConfirm =
  | { kind: 'town-bg-restore-preset'; worldId: string; worldName: string }
  | { kind: 'town-bg-delete-custom'; worldId: string; worldName: string }
  | {
      kind: 'floorplan-restore-preset';
      worldId: string;
      worldName: string;
      placeId: string;
      floorId: string;
      floorLabel: string;
    }
  | {
      kind: 'floorplan-delete-custom';
      worldId: string;
      worldName: string;
      placeId: string;
      floorId: string;
      floorLabel: string;
    };

const MAP_BG_CONFIRM_COPY: Record<
  MapBgDestructiveConfirm['kind'],
  { title: string; description: string; confirmLabel: string }
> = {
  'town-bg-restore-preset': {
    title: '恢复内置水彩底图？',
    description:
      '恢复内置水彩底图将永久删除当前自定义/AI 生成的全景底图文件（日间与夜间），此操作无法撤销。',
    confirmLabel: '删除并恢复水彩底图',
  },
  'town-bg-delete-custom': {
    title: '删除自定义全景底图？',
    description:
      '将永久删除当前自定义/AI 生成的全景底图文件（日间与夜间），此操作无法撤销。',
    confirmLabel: '永久删除底图文件',
  },
  'floorplan-restore-preset': {
    title: '恢复内置水彩平面图？',
    description:
      '恢复内置水彩平面图将永久删除该楼层当前自定义/AI 生成的平面图文件，此操作无法撤销。',
    confirmLabel: '删除并恢复水彩平面图',
  },
  'floorplan-delete-custom': {
    title: '删除自定义平面图？',
    description: '将永久删除该楼层当前自定义/AI 生成的平面图文件，此操作无法撤销。',
    confirmLabel: '永久删除平面图文件',
  },
};

function getSortedPlaceFloors(floors?: PlaceFloor[] | null): PlaceFloor[] {
  if (floors && floors.length > 0) {
    return [...floors].sort((a, b) => a.sort_order - b.sort_order);
  }
  return [DEFAULT_PLACE_FLOOR];
}

function pickSmartDefaultFloorId(
  floors: PlaceFloor[],
  rooms: PlaceRoomDetail[],
  userRoomId: string | null,
): string {
  const firstFloorId = floors[0]?.id ?? '1f';
  if (floors.length <= 1) return firstFloorId;
  const validFloorIds = new Set(floors.map((f) => f.id));
  const enabledRooms = rooms.filter((r) => r.enabled !== false);
  const resolveRoomFloor = (r: PlaceRoomDetail) =>
    r.floor_id && validFloorIds.has(r.floor_id) ? r.floor_id : firstFloorId;

  if (userRoomId) {
    const userRoom = enabledRooms.find((r) => r.id === userRoomId);
    if (userRoom) return resolveRoomFloor(userRoom);
  }

  const charCounts = new Map<string, number>(floors.map((f) => [f.id, 0]));
  for (const r of enabledRooms) {
    const count = r.characters?.length ?? 0;
    if (count > 0) {
      const fid = resolveRoomFloor(r);
      charCounts.set(fid, (charCounts.get(fid) ?? 0) + count);
    }
  }
  let bestFloorId = firstFloorId;
  let bestCount = 0;
  for (const f of floors) {
    const count = charCounts.get(f.id) ?? 0;
    if (count > bestCount) {
      bestCount = count;
      bestFloorId = f.id;
    }
  }
  return bestCount > 0 ? bestFloorId : firstFloorId;
}

function suggestNextFloorName(existingCount: number): string {
  const presets = ['一楼', '二楼', '三楼', '四楼', '五楼', '六楼'];
  return presets[existingCount] ?? `${existingCount + 1}楼`;
}

function readStoredDigestCollapsed(): boolean {
  try {
    return localStorage.getItem(DIGEST_COLLAPSED_KEY) === '1';
  } catch {
    return false;
  }
}

function readStoredCustomWorldBannerDismissed(): boolean {
  try {
    return localStorage.getItem(CUSTOM_WORLD_BANNER_DISMISSED_KEY) === '1';
  } catch {
    return false;
  }
}

function readStoredAmbientEnabled(): boolean {
  try {
    return localStorage.getItem(AMBIENT_ENABLED_STORAGE_KEY) !== '0';
  } catch {
    return true;
  }
}

function isImeEnter(e: ReactKeyboardEvent<HTMLInputElement>): boolean {
  if (e.key !== 'Enter') return false;
  return e.nativeEvent.isComposing || e.keyCode === 229;
}

interface PendingAssetUpload {
  role: MapAssetRole;
  targetId?: string;
  floorId?: string;
  label: string;
}

interface FloorDraftItem {
  key: string;
  id?: string;
  name: string;
}

export function TownMapPage() {
  const { placeId } = useParams<{ placeId?: string }>();
  const navigate = useNavigate();

  const storePlaces = useAppStore((s) => s.places);
  const storeChars = useAppStore((s) => s.characters);
  const transitsByChar = useAppStore((s) => s.transitsByChar);
  const storeUserRoomId = useAppStore((s) => s.userRoomId);
  const systemConfig = useAppStore((s) => s.systemConfig);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const worlds = useAppStore((s) => s.worlds);
  const todChoice = useAppStore((s) => s.todChoice);
  const effectiveTod = useAppStore((s) => s.effectiveTod);
  const setActiveWorld = useAppStore((s) => s.setActiveWorld);
  const setTodChoice = useAppStore((s) => s.setTodChoice);
  const beginTodOverrideRead = useAppStore((s) => s.beginTodOverrideRead);
  const commitHttpMapTodOverride = useAppStore((s) => s.commitHttpMapTodOverride);
  const bootstrapLoading = useAppStore((s) => s.bootstrapLoading);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const moveUserToRoom = useAppStore((s) => s.moveUserToRoom);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const worldName = activeWorld?.name || '潮汐小镇';
  const worldShortName = activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';
  // Frozen target world for every destructive map-asset action: a missing id must never
  // fall back to "whatever world the backend considers active right now".
  const currentWorldId = activeWorld?.id ?? null;
  const currentWorldIdRef = useRef<string | null>(currentWorldId);
  currentWorldIdRef.current = currentWorldId;
  const [customWorldBannerDismissed, setCustomWorldBannerDismissed] = useState<boolean>(
    readStoredCustomWorldBannerDismissed,
  );

  const [mapPlaces, setMapPlaces] = useState<TownMapPlace[] | null>(null);
  const [mapConfig, setMapConfig] = useState<MapConfig>({});
  const [mapUserRoomId, setMapUserRoomId] = useState<string | null>(null);
  const [placeDetailRooms, setPlaceDetailRooms] = useState<PlaceRoomDetail[] | null>(null);
  const [placeDetailMeta, setPlaceDetailMeta] = useState<TownMapPlace | null>(null);
  const [loadingMap, setLoadingMap] = useState(false);

  // Collapsible morning/night digest card
  const [digest, setDigest] = useState<TownDigestResponse | null>(null);
  const [loadingDigest, setLoadingDigest] = useState(false);
  const [digestCollapsed, setDigestCollapsed] = useState<boolean>(readStoredDigestCollapsed);
  const digestBodyId = useId();

  // C3 System readiness check card & D5 fridge refresh ticker
  const [readiness, setReadiness] = useState<SystemReadinessResponse | null>(null);
  const [fridgeRefreshSeq, setFridgeRefreshSeq] = useState(0);
  const [ambientEnabled, setAmbientEnabled] = useState<boolean>(readStoredAmbientEnabled);

  // B3 Horizontal scroll fade IntersectionObserver fallback for Row 2 toolbar
  const row2ScrollRef = useRef<HTMLDivElement | null>(null);
  const row2StartSentinelRef = useRef<HTMLSpanElement | null>(null);
  const row2EndSentinelRef = useRef<HTMLSpanElement | null>(null);
  const needsHScrollFallback = useMemo(() => {
    if (typeof window === 'undefined' || typeof CSS === 'undefined' || typeof CSS.supports !== 'function') {
      return false;
    }
    return !CSS.supports('animation-timeline', 'scroll()');
  }, []);

  const [l1Mode, setL1Mode] = useState<'map' | 'list'>('map');
  const [l2ViewMode, setL2ViewMode] = useState<'floorplan' | 'list'>('floorplan');
  const [activeFloorId, setActiveFloorId] = useState<string>('1f');
  const [l2AdjustMode, setL2AdjustMode] = useState(false);
  const [floorplanBusyKey, setFloorplanBusyKey] = useState<string | null>(null);
  const [adjustMode, setAdjustMode] = useState(false);
  const [uploadingBg, setUploadingBg] = useState(false);
  const [clearingBg, setClearingBg] = useState(false);
  const [restoringPresetBg, setRestoringPresetBg] = useState(false);
  // Destructive map-bg confirmation (physically deletes custom / AI generated files)
  const [bgConfirm, setBgConfirm] = useState<MapBgDestructiveConfirm | null>(null);
  const [bgConfirmBusy, setBgConfirmBusy] = useState(false);
  const bgConfirmDialogRef = useRef<HTMLDialogElement | null>(null);
  const [savingPlaceId, setSavingPlaceId] = useState<string | null>(null);
  const [movingRoomId, setMovingRoomId] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [clockTick, setClockTick] = useState(0);
  const [dressPhaseTick, setDressPhaseTick] = useState(0);

  // Space & Map Assets native <dialog> management state
  const [spaceDialogOpen, setSpaceDialogOpen] = useState(false);
  const spaceDialogRef = useRef<HTMLDialogElement | null>(null);
  const spaceCloseBtnRef = useRef<HTMLButtonElement | null>(null);
  const spaceClosingByPropRef = useRef(false);
  const spaceDialogTitleId = useId();
  const bgConfirmTitleId = useId();
  const bgConfirmDescId = useId();
  const spaceFileInputRef = useRef<HTMLInputElement | null>(null);
  const pendingUploadRef = useRef<PendingAssetUpload | null>(null);
  const [uploadingAssetKey, setUploadingAssetKey] = useState<string | null>(null);

  // Inline edit room / edit place / edit floors / create room / create place state inside space dialog
  const [editingRoomId, setEditingRoomId] = useState<string | null>(null);
  const [roomNameDraft, setRoomNameDraft] = useState('');
  const [roomDescDraft, setRoomDescDraft] = useState('');
  const [roomFloorDraft, setRoomFloorDraft] = useState('1f');
  const [savingRoomId, setSavingRoomId] = useState<string | null>(null);

  const [editingPlaceId, setEditingPlaceId] = useState<string | null>(null);
  const [placeNameDraft, setPlaceNameDraft] = useState('');
  const [placeDescDraft, setPlaceDescDraft] = useState('');
  const [savingPlaceMetaId, setSavingPlaceMetaId] = useState<string | null>(null);

  const [editingFloorsPlaceId, setEditingFloorsPlaceId] = useState<string | null>(null);
  const [floorDrafts, setFloorDrafts] = useState<FloorDraftItem[]>([]);
  const [savingFloorsPlaceId, setSavingFloorsPlaceId] = useState<string | null>(null);
  const floorDraftSeqRef = useRef(0);

  const [addingRoomPlaceId, setAddingRoomPlaceId] = useState<string | null>(null);
  const [newRoomName, setNewRoomName] = useState('');
  const [newRoomDesc, setNewRoomDesc] = useState('');
  const [newRoomFloorId, setNewRoomFloorId] = useState('1f');
  const [creatingRoom, setCreatingRoom] = useState(false);

  const [showCreatePlaceForm, setShowCreatePlaceForm] = useState(false);
  const [newPlaceName, setNewPlaceName] = useState('');
  const [newPlaceCategory, setNewPlaceCategory] = useState<string>('public');
  const [newPlaceDesc, setNewPlaceDesc] = useState('');
  const [creatingPlace, setCreatingPlace] = useState(false);

  const bgInputRef = useRef<HTMLInputElement | null>(null);
  const floorplanInputRef = useRef<HTMLInputElement | null>(null);
  const userPickedFloorRef = useRef(false);
  const smartFloorInitializedForRef = useRef<string | null>(null);

  // Request de-duplication & self-move echo suppression refs (eliminates mount double-fetch & 6-7x move storm)
  const placeIdRef = useRef<string | undefined>(placeId);
  placeIdRef.current = placeId;
  const townMapInFlightRef = useRef<EpochScopedFetchState | null>(null);
  const digestInFlightRef = useRef<Promise<void> | null>(null);
  const readinessInFlightRef = useRef<Promise<void> | null>(null);
  const placeDetailInFlightRef = useRef<{ placeId: string; promise: Promise<void> } | null>(null);
  const lastSelfMoveAtRef = useRef<number>(0);

  // Keep clock chip fresh every minute
  useEffect(() => {
    const id = window.setInterval(() => setClockTick((t) => t + 1), 60_000);
    return () => window.clearInterval(id);
  }, []);

  const tz = systemConfig?.system_timezone || 'Asia/Shanghai';
  const clockInfo = useMemo(() => {
    void clockTick;
    return getLocalClockInfo(tz);
  }, [tz, clockTick]);

  // Explicit three-state town background mode: 'preset' (watercolor) | 'custom' | 'svg' (flat vector)
  const hasPresetBg = mapConfig.has_preset_bg ?? (activeWorld ? activeWorld.is_builtin : true);
  const bgMode: 'preset' | 'custom' | 'svg' = useMemo(() => {
    if (
      mapConfig.bg_mode === 'preset' ||
      mapConfig.bg_mode === 'custom' ||
      mapConfig.bg_mode === 'svg'
    ) {
      return mapConfig.bg_mode;
    }
    if (mapConfig.bg_cleared) return 'svg';
    if (!mapConfig.bg_image_url && !mapConfig.bg_night_image_url) return 'svg';
    if (hasPresetBg) {
      const dayId = mapConfig.bg_asset_id ?? '';
      const nightId = mapConfig.bg_night_asset_id ?? '';
      if (
        dayId.startsWith('town-overview-') ||
        nightId.startsWith('town-overview-') ||
        (mapConfig.bg_image_url ?? '').includes('town-overview-')
      ) {
        return 'preset';
      }
    }
    return 'custom';
  }, [mapConfig, hasPresetBg]);
  // Custom town/floorplan files may sit hidden on disk while the flat SVG view is active.
  const hasCustomBg = Boolean(mapConfig.has_custom_bg || bgMode === 'custom');
  const bgActionBusy = uploadingBg || clearingBg || restoringPresetBg;

  // Fallback synthesis from global store if /api/map/town hasn't returned yet
  const fallbackPlaces: TownMapPlace[] = useMemo(() => {
    const enabledChars = storeChars.filter((c) => c.enabled);
    return storePlaces.map((p) => {
      const roomIds = new Set(p.rooms.map((r) => r.id));
      const chars: MapCharacterBrief[] = enabledChars
        .filter((c) => (c.room_id && roomIds.has(c.room_id)) || c.place_id === p.id)
        .map((c) => ({
          id: c.id,
          name: c.name,
          avatar_url: c.avatar_url,
          room_id: c.room_id,
          room_name: c.room_name,
          activity_text: c.activity_text,
          sleep_state: c.sleep_state ?? 'awake',
          mood_whisper: c.mood_whisper ?? null,
        }));
      return {
        id: p.id,
        name: p.name,
        description: p.description,
        category: p.category,
        map_x: p.map_x ?? 50,
        map_y: p.map_y ?? 50,
        cover_image_url: p.cover_image_url ?? null,
        icon: p.icon ?? null,
        sort_order: p.sort_order ?? 0,
        enabled: p.enabled ?? true,
        room_count: p.rooms.length,
        floors: p.floors,
        rooms: p.rooms,
        characters: chars,
      };
    });
  }, [storePlaces, storeChars]);

  const effectivePlaces = mapPlaces ?? fallbackPlaces;
  // Prefer storeUserRoomId so moveUserToRoom updates UI instantaneously without extra /api/map/town calls
  const effectiveUserRoomId = storeUserRoomId ?? mapUserRoomId;

  const fetchTownMap = useCallback(
    (silent = false) => {
      let readToken: TodOverrideReadToken | null = null;
      return runEpochScopedFetch(
        townMapInFlightRef,
        () => useAppStore.getState().worldStateEpoch,
        () => {
          readToken = beginTodOverrideRead();
          return api.getTownMap();
        },
        (res) => {
          const token = readToken ?? beginTodOverrideRead();
          const nextMapConfig = res.map_config ?? {};
          const hasMapConfigTod = 'time_of_day_override' in nextMapConfig;
          const incomingOverride = hasMapConfigTod
            ? (nextMapConfig.time_of_day_override ?? null)
            : (res.world?.map_config?.time_of_day_override ?? null);
          const storeState = useAppStore.getState();
          const current = storeState.activeWorld;
          const worldWithMapConfig = res.world
            ? res.world.map_config
              ? {
                  ...res.world,
                  map_config: {
                    ...nextMapConfig,
                    ...res.world.map_config,
                    ...(hasMapConfigTod ? { time_of_day_override: incomingOverride } : {}),
                  },
                }
              : { ...res.world, map_config: nextMapConfig }
            : null;

          // Ignore a stale cross-world snapshot if another newer request already hydrated a different world.
          if (
            worldWithMapConfig &&
            current &&
            current.id !== worldWithMapConfig.id &&
            (token.startWorldId !== current.id ||
              token.requestSeq < storeState.lastCommittedTodHttpSeq)
          ) {
            return;
          }

          let adoptedOverride: TimeOfDay | null;
          if (worldWithMapConfig && current && current.id !== worldWithMapConfig.id) {
            setActiveWorld(worldWithMapConfig);
            adoptedOverride = useAppStore.getState().mapTodOverride;
          } else {
            adoptedOverride = commitHttpMapTodOverride(incomingOverride, {
              ...token,
              worldId: worldWithMapConfig?.id ?? token.startWorldId,
              ...(worldWithMapConfig && !current
                ? { hydrateWorldIfEmpty: worldWithMapConfig }
                : {}),
            });
          }

          const resolvedMapConfig =
            hasMapConfigTod || adoptedOverride !== null
              ? { ...nextMapConfig, time_of_day_override: adoptedOverride }
              : nextMapConfig;
          setMapPlaces(res.places);
          setMapConfig(resolvedMapConfig);
          if (res.user_room_id) setMapUserRoomId(res.user_room_id);
        },
        {
          onStart: () => {
            if (!silent) setLoadingMap(true);
          },
          onFinallyLatest: () => {
            if (!silent) setLoadingMap(false);
          },
        },
      );
    },
    [setActiveWorld, beginTodOverrideRead, commitHttpMapTodOverride],
  );

  const fetchTownDigest = useCallback(async (silent = false) => {
    if (digestInFlightRef.current) {
      return digestInFlightRef.current;
    }
    if (!silent) setLoadingDigest(true);
    const task = (async () => {
      try {
        const res = await api.getTownDigest();
        setDigest(res);
      } catch {
        // Non-fatal: digest card degrades gracefully if endpoint temporarily fails
      } finally {
        digestInFlightRef.current = null;
        if (!silent) setLoadingDigest(false);
      }
    })();
    digestInFlightRef.current = task;
    return task;
  }, []);

  const fetchReadiness = useCallback(async () => {
    if (readinessInFlightRef.current) {
      return readinessInFlightRef.current;
    }
    const task = (async () => {
      try {
        const res = await api.getSystemReadiness();
        setReadiness(res);
      } catch {
        // Non-fatal: readiness card degrades silently if endpoint is unavailable
      } finally {
        readinessInFlightRef.current = null;
      }
    })();
    readinessInFlightRef.current = task;
    return task;
  }, []);

  const fetchPlaceDetail = useCallback(async (pid: string) => {
    if (placeDetailInFlightRef.current && placeDetailInFlightRef.current.placeId === pid) {
      return placeDetailInFlightRef.current.promise;
    }
    const task = (async () => {
      try {
        const res = await api.getPlaceDetail(pid);
        if (placeIdRef.current !== pid) return;
        setPlaceDetailMeta(res.place);
        setPlaceDetailRooms(res.rooms);
        if (res.user_room_id) setMapUserRoomId(res.user_room_id);
      } catch {
        if (placeIdRef.current !== pid) return;
        setPlaceDetailMeta(null);
        setPlaceDetailRooms(null);
      } finally {
        if (placeDetailInFlightRef.current?.placeId === pid) {
          placeDetailInFlightRef.current = null;
        }
      }
    })();
    placeDetailInFlightRef.current = { placeId: pid, promise: task };
    return task;
  }, []);

  // Load L1 map & morning/night digest on mount and whenever active world switches
  const activeWorldId = activeWorld?.id ?? null;
  const prevWorldIdRef = useRef<string | null>(activeWorldId);
  useEffect(() => {
    void fetchTownMap(false);
    void fetchTownDigest(false);
    void fetchReadiness();
  }, [fetchTownMap, fetchTownDigest, fetchReadiness]);

  // IntersectionObserver fallback for Row 2 horizontal scroll fade when scroll-driven animations are unsupported
  useEffect(() => {
    if (!needsHScrollFallback) return;
    const scroller = row2ScrollRef.current;
    const startEl = row2StartSentinelRef.current;
    const endEl = row2EndSentinelRef.current;
    if (!scroller || !startEl || !endEl || typeof IntersectionObserver === 'undefined') return;

    let startVisible = true;
    let endVisible = true;
    const syncClasses = () => {
      const scrollable = scroller.scrollWidth > scroller.clientWidth + 1;
      scroller.classList.toggle('more-start', scrollable && !startVisible);
      scroller.classList.toggle('more-end', scrollable && !endVisible);
    };

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.target === startEl) startVisible = entry.isIntersecting;
          if (entry.target === endEl) endVisible = entry.isIntersecting;
        }
        syncClasses();
      },
      { root: scroller, threshold: 0, rootMargin: '1px' },
    );

    observer.observe(startEl);
    observer.observe(endEl);
    window.addEventListener('resize', syncClasses);
    return () => {
      observer.disconnect();
      window.removeEventListener('resize', syncClasses);
      scroller.classList.remove('more-start', 'more-end');
    };
  }, [needsHScrollFallback]);

  useEffect(() => {
    if (prevWorldIdRef.current && activeWorldId && prevWorldIdRef.current !== activeWorldId) {
      setPlaceDetailMeta(null);
      setPlaceDetailRooms(null);
      if (placeIdRef.current) {
        navigate('/town', { replace: true });
      }
      void fetchTownMap(false);
      void fetchTownDigest(true);
    }
    prevWorldIdRef.current = activeWorldId;
  }, [activeWorldId, fetchTownMap, fetchTownDigest, navigate]);

  // Load L2 detail ONLY when placeId changes
  useEffect(() => {
    setL2AdjustMode(false);
    userPickedFloorRef.current = false;
    smartFloorInitializedForRef.current = null;
    if (!placeId) {
      setL2ViewMode('floorplan');
      setPlaceDetailMeta(null);
      setPlaceDetailRooms(null);
      return;
    }
    setAdjustMode(false);
    void fetchPlaceDetail(placeId);
  }, [placeId, fetchPlaceDetail]);

  // Debounced real-time WS updates (coalesces burst events & suppresses own move echo)
  useEffect(() => {
    let timerId: number | null = null;
    let pendingMap = false;
    let pendingDetail = false;
    let pendingDigest = false;

    const flush = () => {
      timerId = null;
      const doMap = pendingMap;
      const doDetail = pendingDetail;
      const doDigest = pendingDigest;
      pendingMap = false;
      pendingDetail = false;
      pendingDigest = false;

      const activePlaceId = placeIdRef.current;
      if (doMap) {
        void fetchTownMap(true);
      }
      if (doDetail && activePlaceId) {
        void fetchPlaceDetail(activePlaceId);
      }
      if (doDigest) {
        void fetchTownDigest(true);
      }
    };

    const unsub = townWs.subscribeTypes(
      [
        'character.moved',
        'character.walk_cancelled',
        'user.moved',
        'map.updated',
        'world.switched',
        'world.updated',
        'character.woke_up',
        'schedule.updated',
        'diary.created',
        'backstage.created',
        'outfit.updated',
      ],
      (msg) => {
        if (msg.type === 'user.moved' && Date.now() - lastSelfMoveAtRef.current < 1500) {
          return;
        }
        if (msg.type === 'world.switched') {
          if (placeIdRef.current) {
            navigate('/town', { replace: true });
          }
          pendingMap = true;
          pendingDigest = true;
        } else if (msg.type === 'world.updated') {
          pendingMap = true;
          pendingDetail = true;
        } else if (msg.type === 'diary.created' || msg.type === 'backstage.created' || msg.type === 'outfit.updated') {
          pendingDigest = true;
        } else if (msg.type === 'map.updated') {
          pendingMap = true;
          pendingDetail = true;
          pendingDigest = true;
        } else {
          // character.moved / user.moved / character.woke_up / schedule.updated
          if (!placeIdRef.current) {
            pendingMap = true;
          } else {
            pendingDetail = true;
          }
          pendingDigest = true;
        }

        if (timerId !== null) {
          window.clearTimeout(timerId);
        }
        timerId = window.setTimeout(flush, 320);
      },
    );

    return () => {
      unsub();
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
    };
  }, [fetchTownMap, fetchPlaceDetail, fetchTownDigest]);

  // Sync native <dialog> modal for Space & Map Assets management (native Esc & focus restoration)
  useEffect(() => {
    const dialog = spaceDialogRef.current;
    if (!dialog) return;
    if (spaceDialogOpen) {
      if (!dialog.open) {
        dialog.showModal();
        spaceCloseBtnRef.current?.focus();
      }
    } else if (dialog.open) {
      spaceClosingByPropRef.current = true;
      dialog.close('');
    }
  }, [spaceDialogOpen]);

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = spaceDialogRef.current;
    if (!dialog || typeof HTMLDialogElement === 'undefined') return;
    if ('closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (dialog.open && pressedOutside && isOutside(e)) dialog.close('');
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  // Open / close the destructive map-bg confirm dialog as a real modal (ESC + backdrop close).
  useEffect(() => {
    const dialog = bgConfirmDialogRef.current;
    if (!dialog) return;
    if (bgConfirm && !dialog.open) {
      dialog.showModal();
    } else if (!bgConfirm && dialog.open) {
      dialog.close('');
    }
  }, [bgConfirm]);

  // A destructive confirmation was frozen against one world. If the active world changes
  // while the dialog is open, drop the pending action instead of executing it cross-world.
  useEffect(() => {
    setBgConfirm((pending) =>
      pending && pending.worldId !== (currentWorldId ?? pending.worldId) ? null : pending,
    );
  }, [currentWorldId]);

  const currentLoc = useMemo(() => {
    const fromStore = findRoomMeta(storePlaces, effectiveUserRoomId);
    if (fromStore) {
      return { placeId: fromStore.place.id, placeName: fromStore.place.name, roomName: fromStore.room.name };
    }
    if (effectiveUserRoomId) {
      for (const p of effectivePlaces) {
        const room = p.rooms?.find((r) => r.id === effectiveUserRoomId);
        if (room) {
          return { placeId: p.id, placeName: p.name, roomName: room.name };
        }
      }
    }
    return null;
  }, [storePlaces, effectivePlaces, effectiveUserRoomId]);

  const selectedPlace: TownMapPlace | undefined = useMemo(() => {
    if (!placeId) return undefined;
    if (placeDetailMeta && placeDetailMeta.id === placeId) return placeDetailMeta;
    return effectivePlaces.find((p) => p.id === placeId);
  }, [placeId, placeDetailMeta, effectivePlaces]);

  const homePlace = useMemo(() => {
    const enabled = effectivePlaces.filter((p) => p.enabled !== false);
    if (activeWorld?.home_place_id) {
      const byWorld = enabled.find((p) => p.id === activeWorld.home_place_id);
      if (byWorld) return byWorld;
    }
    const byResidential = enabled.find((p) => p.category === 'residential');
    if (byResidential) return byResidential;
    return enabled.find((p) => p.id === 'home') ?? null;
  }, [effectivePlaces, activeWorld?.home_place_id]);

  const selectedPlaceFloors: PlaceFloor[] = useMemo(() => {
    if (!selectedPlace) return [];
    return getSortedPlaceFloors(selectedPlace.floors);
  }, [selectedPlace]);

  const activeFloor: PlaceFloor = useMemo(() => {
    return (
      selectedPlaceFloors.find((f) => f.id === activeFloorId) ??
      selectedPlaceFloors[0] ??
      DEFAULT_PLACE_FLOOR
    );
  }, [selectedPlaceFloors, activeFloorId]);

  const selectedPlaceRooms: PlaceRoomDetail[] = useMemo(() => {
    if (!placeId) return [];
    if (placeDetailRooms && placeDetailMeta?.id === placeId) {
      return placeDetailRooms;
    }
    const storePlace = storePlaces.find((p) => p.id === placeId);
    if (!storePlace) return [];
    const enabledChars = storeChars.filter((c) => c.enabled);
    return storePlace.rooms.map((r) => ({
      ...r,
      characters: enabledChars
        .filter((c) => c.room_id === r.id)
        .map((c) => ({
          id: c.id,
          name: c.name,
          avatar_url: c.avatar_url,
          room_id: c.room_id,
          room_name: r.name,
          activity_text: c.activity_text,
          sleep_state: c.sleep_state ?? 'awake',
          mood_whisper: c.mood_whisper ?? null,
        })),
    }));
  }, [placeId, placeDetailRooms, placeDetailMeta, storePlaces, storeChars]);

  // Smart default floor selection on entering a place + safe fallback when floor list changes
  useEffect(() => {
    if (!placeId || selectedPlaceFloors.length === 0) return;

    const currentStillValid = selectedPlaceFloors.some((f) => f.id === activeFloorId);
    if (!currentStillValid) {
      setActiveFloorId(selectedPlaceFloors[0].id);
      if (userPickedFloorRef.current) return;
    }

    if (userPickedFloorRef.current) return;
    if (smartFloorInitializedForRef.current === placeId) return;

    const hasAuthoritativeDetail = placeDetailMeta?.id === placeId;
    if (!hasAuthoritativeDetail && selectedPlaceRooms.length === 0) return;

    const bestFloorId = pickSmartDefaultFloorId(
      selectedPlaceFloors,
      selectedPlaceRooms,
      effectiveUserRoomId,
    );
    setActiveFloorId(bestFloorId);
    if (hasAuthoritativeDetail) {
      smartFloorInitializedForRef.current = placeId;
    }
  }, [
    placeId,
    selectedPlaceFloors,
    selectedPlaceRooms,
    effectiveUserRoomId,
    activeFloorId,
    placeDetailMeta,
  ]);

  const enabledChars = useMemo(
    () => storeChars.filter((c) => c.enabled),
    [storeChars],
  );

  // Merge places with full room & floor lists for the Space Management modal
  const managedPlaces = useMemo(() => {
    const storePlaceById = new Map(storePlaces.map((p) => [p.id, p]));
    return effectivePlaces.map((p) => {
      const sp = storePlaceById.get(p.id);
      return {
        ...p,
        floors: p.floors && p.floors.length > 0 ? p.floors : (sp?.floors ?? []),
        rooms: p.rooms && p.rooms.length > 0 ? p.rooms : (sp?.rooms ?? []),
      };
    });
  }, [effectivePlaces, storePlaces]);

  const handleTodChange = (next: TimeOfDayChoice) => {
    setTodChoice(next);
  };

  const handleToggleDigest = () => {
    setDigestCollapsed((prev) => {
      const next = !prev;
      try {
        localStorage.setItem(DIGEST_COLLAPSED_KEY, next ? '1' : '0');
      } catch {
        // ignore
      }
      return next;
    });
  };

  const handleToggleAmbient = () => {
    setAmbientEnabled((prev) => {
      const next = !prev;
      try {
        localStorage.setItem(AMBIENT_ENABLED_STORAGE_KEY, next ? '1' : '0');
      } catch {
        // ignore
      }
      return next;
    });
  };

  const syncAllTownViews = useCallback(async () => {
    setFridgeRefreshSeq((seq) => seq + 1);
    const tasks: Array<Promise<unknown>> = [
      refreshWorld({ immediate: true }),
      fetchTownMap(true),
      fetchTownDigest(true),
      fetchReadiness(),
    ];
    if (placeIdRef.current) {
      tasks.push(fetchPlaceDetail(placeIdRef.current));
    }
    await Promise.all(tasks);
  }, [refreshWorld, fetchTownMap, fetchTownDigest, fetchReadiness, fetchPlaceDetail]);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await syncAllTownViews();
    } finally {
      setRefreshing(false);
    }
  };

  const handleEnterRoom = async (room: { id: string; name: string }, mentionName?: string) => {
    setMovingRoomId(room.id);
    lastSelfMoveAtRef.current = Date.now();
    try {
      await moveUserToRoom(room.id);
      setMapUserRoomId(room.id);
      const query = mentionName ? `?mention=${encodeURIComponent(mentionName)}` : '';
      navigate(`/room/${encodeURIComponent(room.id)}${query}`);
    } catch (err) {
      pushApiError(err, '切换房间失败');
    } finally {
      setMovingRoomId(null);
    }
  };

  const handleMoveOnly = async (room: { id: string; name: string }) => {
    setMovingRoomId(room.id);
    lastSelfMoveAtRef.current = Date.now();
    try {
      await moveUserToRoom(room.id);
      setMapUserRoomId(room.id);
      pushToast({ type: 'success', message: `已移动到「${room.name}」` });
    } catch (err) {
      pushApiError(err, '移动位置失败');
    } finally {
      setMovingRoomId(null);
    }
  };

  const handleBgUpload = async (file: File) => {
    setUploadingBg(true);
    try {
      const res = await api.uploadMapAsset(file, 'town_bg');
      const sep = res.url.includes('?') ? '&' : '?';
      const nextUrl = res.url
        ? res.etag
          ? `${res.url}${sep}v=${encodeURIComponent(res.etag)}`
          : res.url
        : null;
      setMapConfig((prev) => ({
        ...prev,
        ...(res.map_config ?? {}),
        bg_asset_id: res.asset_id,
        bg_image_url: nextUrl ?? res.map_config?.bg_image_url ?? prev.bg_image_url,
        bg_cleared: false,
        bg_mode: 'custom',
      }));
      pushToast({ type: 'success', message: '已更新小镇自定义全景底图' });
      await fetchTownMap(true);
    } catch (err) {
      pushApiError(err, '上传小镇底图失败');
    } finally {
      setUploadingBg(false);
    }
  };

  const handleRestorePresetBg = async (deleteCustom = false, targetWorldId?: string) => {
    const wid = targetWorldId || currentWorldId;
    if (deleteCustom && !wid) {
      pushToast({ type: 'error', message: '当前世界标识缺失，已阻止破坏性恢复预设' });
      return;
    }
    setRestoringPresetBg(true);
    const readToken = beginTodOverrideRead();
    try {
      const res = await api.restorePresetTownBg(wid ?? undefined, { deleteCustom });
      if (currentWorldIdRef.current === (wid ?? currentWorldId)) {
        if (res.map_config) {
          const hasTod = 'time_of_day_override' in res.map_config;
          const adoptedOverride = hasTod
            ? commitHttpMapTodOverride(res.map_config.time_of_day_override ?? null, {
                ...readToken,
                worldId: readToken.startWorldId,
              })
            : useAppStore.getState().mapTodOverride;
          setMapConfig(
            hasTod
              ? { ...res.map_config, time_of_day_override: adoptedOverride }
              : res.map_config,
          );
        }
        pushToast({
          type: 'success',
          message: res.bg_mode === 'custom' ? '已恢复自定义底图' : '已恢复手绘水彩底图',
        });
        await fetchTownMap(true);
      }
    } catch (err) {
      pushApiError(err, '恢复水彩底图失败');
    } finally {
      setRestoringPresetBg(false);
    }
  };

  const handleClearBg = async (deleteCustom = false, targetWorldId?: string) => {
    const wid = targetWorldId || currentWorldId;
    if (deleteCustom && !wid) {
      pushToast({ type: 'error', message: '当前世界标识缺失，已阻止破坏性删除底图' });
      return;
    }
    setClearingBg(true);
    try {
      const res = await api.clearTownBg(wid ?? undefined, { deleteCustom });
      if (currentWorldIdRef.current === (wid ?? currentWorldId)) {
        const keptCustomBg = Boolean(res.has_custom_bg ?? hasCustomBg) && !deleteCustom;
        setMapConfig((prev) => ({
          ...prev,
          ...(res.map_config ?? {}),
          bg_asset_id: null,
          bg_image_url: null,
          bg_night_asset_id: null,
          bg_night_image_url: null,
          bg_cleared: true,
          bg_mode: 'svg',
          has_custom_bg: keptCustomBg,
        }));
        pushToast({
          type: 'success',
          message: deleteCustom
            ? '已删除自定义底图并切回扁平矢量底图'
            : keptCustomBg
              ? '已切换为扁平矢量底图（自定义底图已保留，可随时点「恢复自定义底图」切回）'
              : '已切换为扁平矢量底图（可随时点「恢复水彩底图」切回）',
        });
        await fetchTownMap(true);
      }
    } catch (err) {
      pushApiError(err, '切换扁平底图失败');
    } finally {
      setClearingBg(false);
    }
  };

  const handleUpdatePlaceCoords = async (pid: string, mapX: number, mapY: number) => {
    setSavingPlaceId(pid);
    const prevSnapshot = mapPlaces;
    setMapPlaces((curr) =>
      curr
        ? curr.map((p) => (p.id === pid ? { ...p, map_x: mapX, map_y: mapY } : p))
        : curr,
    );
    try {
      await api.updatePlace(pid, { map_x: mapX, map_y: mapY });
      pushToast({ type: 'success', message: `已保存坐标 (${mapX}%, ${mapY}%)` });
      void fetchTownMap(true);
      void refreshWorld();
    } catch (err) {
      setMapPlaces(prevSnapshot);
      pushApiError(err, '保存地点坐标失败');
    } finally {
      setSavingPlaceId(null);
    }
  };

  // --- L2 Floorplan Handlers ---

  const applyPlaceFloorsUpdate = useCallback((pid: string, nextFloors: PlaceFloor[]) => {
    setPlaceDetailMeta((curr) =>
      curr && curr.id === pid ? { ...curr, floors: nextFloors } : curr,
    );
    setMapPlaces((curr) =>
      curr ? curr.map((p) => (p.id === pid ? { ...p, floors: nextFloors } : p)) : curr,
    );
  }, []);

  const handleChangeFloor = useCallback((nextFloorId: string) => {
    userPickedFloorRef.current = true;
    setActiveFloorId(nextFloorId);
  }, []);

  const handleUpdateRoomPosition = async (roomId: string, roomX: number, roomY: number) => {
    const existing = placeDetailRooms?.find((r) => r.id === roomId);
    const prevCoords = existing
      ? { room_x: existing.room_x, room_y: existing.room_y }
      : null;
    setPlaceDetailRooms((curr) =>
      curr
        ? curr.map((r) => (r.id === roomId ? { ...r, room_x: roomX, room_y: roomY } : r))
        : curr,
    );
    try {
      await api.updateRoom(roomId, { room_x: roomX, room_y: roomY });
      pushToast({ type: 'success', message: `已保存房间点位 (${roomX}%, ${roomY}%)` });
      if (placeIdRef.current) {
        void fetchPlaceDetail(placeIdRef.current);
      }
      void fetchTownMap(true);
      void refreshWorld();
    } catch (err) {
      if (prevCoords) {
        setPlaceDetailRooms((curr) =>
          curr
            ? curr.map((r) =>
                r.id === roomId ? { ...r, room_x: prevCoords.room_x, room_y: prevCoords.room_y } : r,
              )
            : curr,
        );
      }
      pushApiError(err, '保存房间点位失败');
    }
  };

  const handleFloorplanUpload = async (
    pid: string,
    fid: string,
    file: File,
    floorLabel?: string,
  ) => {
    const key = `${pid}:${fid}:upload`;
    setFloorplanBusyKey(key);
    try {
      const res = await api.uploadMapAsset(file, 'place_floorplan', pid, fid);
      if (res.floors && res.floors.length > 0) {
        applyPlaceFloorsUpdate(pid, res.floors);
      }
      pushToast({ type: 'success', message: `已更新「${floorLabel || fid}」自定义平面图` });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, '上传室内平面图失败');
    } finally {
      setFloorplanBusyKey(null);
    }
  };

  const handleRestorePresetFloorplan = async (
    pid: string,
    fid: string,
    floorLabel?: string,
    deleteCustom = false,
  ) => {
    const key = `${pid}:${fid}:restore`;
    setFloorplanBusyKey(key);
    try {
      const res = await api.restorePresetFloorplan(pid, fid, { deleteCustom });
      if (res.floors && res.floors.length > 0) {
        applyPlaceFloorsUpdate(pid, res.floors);
      }
      pushToast({
        type: 'success',
        message:
          res.bg_mode === 'custom'
            ? `已恢复「${floorLabel || fid}」自定义平面图`
            : `已恢复「${floorLabel || fid}」水彩平面图`,
      });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, '恢复水彩平面图失败');
    } finally {
      setFloorplanBusyKey(null);
    }
  };

  const handleClearFloorplan = async (
    pid: string,
    fid: string,
    floorLabel?: string,
  ) => {
    const key = `${pid}:${fid}:clear`;
    setFloorplanBusyKey(key);
    try {
      const res = await api.clearFloorplanAsset(pid, fid);
      if (res.floors && res.floors.length > 0) {
        applyPlaceFloorsUpdate(pid, res.floors);
      }
      const keptCustomFloorplan = Boolean(res.has_custom ?? res.floor?.has_custom);
      pushToast({
        type: 'success',
        message: keptCustomFloorplan
          ? `已将「${floorLabel || fid}」切换为建筑简图（原自定义平面图已保留，可随时切回）`
          : `已将「${floorLabel || fid}」切换为建筑简图`,
      });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, '切换建筑简图失败');
    } finally {
      setFloorplanBusyKey(null);
    }
  };

  // --- Destructive Map Background Confirmation ---

  /**
   * Opens the confirm dialog with the target world frozen at click time. Refuses to open
   * when the world id is unknown: these actions delete files, and an unfrozen request
   * would silently target whichever world the backend currently considers active.
   */
  const openBgDestructiveConfirm = (
    pending:
      | { kind: 'town-bg-restore-preset' }
      | { kind: 'town-bg-delete-custom' }
      | { kind: 'floorplan-restore-preset'; placeId: string; floorId: string; floorLabel: string }
      | { kind: 'floorplan-delete-custom'; placeId: string; floorId: string; floorLabel: string },
  ) => {
    if (!currentWorldId) {
      pushToast({ type: 'error', message: '当前世界尚未就绪，已阻止破坏性底图操作' });
      return;
    }
    setBgConfirm({ ...pending, worldId: currentWorldId, worldName });
  };

  const runBgDestructiveConfirm = async (pending: MapBgDestructiveConfirm) => {
    setBgConfirmBusy(true);
    try {
      if (pending.kind === 'town-bg-restore-preset') {
        await handleRestorePresetBg(true, pending.worldId);
      } else if (pending.kind === 'town-bg-delete-custom') {
        await handleClearBg(true, pending.worldId);
      } else if (pending.kind === 'floorplan-restore-preset') {
        await handleRestorePresetFloorplan(
          pending.placeId,
          pending.floorId,
          pending.floorLabel,
          true,
        );
      } else {
        const busyKey = `${pending.placeId}:${pending.floorId}:delete-custom`;
        setFloorplanBusyKey(busyKey);
        try {
          const res = await api.clearFloorplanAsset(pending.placeId, pending.floorId, {
            deleteCustom: true,
          });
          if (res.floors && res.floors.length > 0) {
            applyPlaceFloorsUpdate(pending.placeId, res.floors);
          }
          pushToast({
            type: 'success',
            message: `已永久删除「${pending.floorLabel}」自定义平面图`,
          });
          await syncAllTownViews();
        } finally {
          setFloorplanBusyKey(null);
        }
      }
      setBgConfirm(null);
    } catch (err) {
      pushApiError(err, '删除自定义底图失败');
    } finally {
      setBgConfirmBusy(false);
    }
  };

  // --- Space & Assets Management Dialog Handlers ---

  const triggerSpaceAssetUpload = (
    role: MapAssetRole,
    label: string,
    targetId?: string,
    floorId?: string,
  ) => {
    pendingUploadRef.current = { role, targetId, floorId, label };
    spaceFileInputRef.current?.click();
  };

  const handleSpaceAssetFileSelected = async (file: File) => {
    const pending = pendingUploadRef.current;
    pendingUploadRef.current = null;
    if (!pending) return;

    const busyKey = `${pending.role}:${pending.targetId ?? 'global'}${pending.floorId ? `:${pending.floorId}` : ''}`;
    setUploadingAssetKey(busyKey);
    const readToken = beginTodOverrideRead();
    try {
      const res = await api.uploadMapAsset(file, pending.role, pending.targetId, pending.floorId);
      if (res.map_config) {
        const hasTod = 'time_of_day_override' in res.map_config;
        const adoptedOverride = hasTod
          ? commitHttpMapTodOverride(res.map_config.time_of_day_override ?? null, {
              ...readToken,
              worldId: readToken.startWorldId,
            })
          : useAppStore.getState().mapTodOverride;
        setMapConfig(
          hasTod
            ? { ...res.map_config, time_of_day_override: adoptedOverride }
            : res.map_config,
        );
      }
      if (pending.role === 'place_floorplan' && pending.targetId && res.floors?.length) {
        applyPlaceFloorsUpdate(pending.targetId, res.floors);
      }
      pushToast({ type: 'success', message: `已更新「${pending.label}」图片` });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, `上传「${pending.label}」失败`);
    } finally {
      setUploadingAssetKey(null);
    }
  };

  const handleOpenFloorEditor = (pid: string, currentFloors: PlaceFloor[]) => {
    setEditingFloorsPlaceId(pid);
    setFloorDrafts(
      currentFloors.map((f) => ({
        key: `existing-${f.id}`,
        id: f.id,
        name: f.name,
      })),
    );
  };

  const handleAddFloorDraft = () => {
    setFloorDrafts((prev) => {
      if (prev.length >= 20) {
        pushToast({ type: 'error', message: '单个场所最多支持 20 个楼层' });
        return prev;
      }
      floorDraftSeqRef.current += 1;
      return [
        ...prev,
        {
          key: `new-${floorDraftSeqRef.current}`,
          name: suggestNextFloorName(prev.length),
        },
      ];
    });
  };

  const handleSavePlaceFloors = async (e: FormEvent, place: { id: string; name: string }) => {
    e.preventDefault();
    if (savingFloorsPlaceId) return;
    if (floorDrafts.length < 1) {
      pushToast({ type: 'error', message: '至少需要保留 1 个楼层' });
      return;
    }
    const cleaned: FloorItemInput[] = [];
    for (let i = 0; i < floorDrafts.length; i += 1) {
      const cleanName = floorDrafts[i].name.trim();
      if (!cleanName) {
        pushToast({ type: 'error', message: `第 ${i + 1} 层名称不能为空` });
        return;
      }
      cleaned.push({
        ...(floorDrafts[i].id ? { id: floorDrafts[i].id } : {}),
        name: cleanName,
        sort_order: i + 1,
      });
    }
    setSavingFloorsPlaceId(place.id);
    try {
      const res = await api.updatePlaceFloors(place.id, cleaned);
      if (res.floors && res.floors.length > 0) {
        applyPlaceFloorsUpdate(place.id, res.floors);
      }
      setEditingFloorsPlaceId(null);
      pushToast({ type: 'success', message: `已保存「${place.name}」楼层配置` });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, '保存楼层配置失败');
    } finally {
      setSavingFloorsPlaceId(null);
    }
  };

  const handleSaveRoomMeta = async (
    e: FormEvent,
    roomId: string,
    placeFloors: PlaceFloor[],
  ) => {
    e.preventDefault();
    if (savingRoomId) return;
    const cleanName = roomNameDraft.trim();
    if (!cleanName) {
      pushToast({ type: 'error', message: '房间名称不能为空' });
      return;
    }
    const validFloorId =
      placeFloors.length >= 2
        ? placeFloors.some((f) => f.id === roomFloorDraft)
          ? roomFloorDraft
          : placeFloors[0].id
        : undefined;
    setSavingRoomId(roomId);
    try {
      await api.updateRoom(roomId, {
        name: cleanName,
        description: roomDescDraft,
        ...(validFloorId ? { floor_id: validFloorId } : {}),
      });
      setEditingRoomId(null);
      pushToast({ type: 'success', message: `房间已更新为「${cleanName}」` });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, '更新房间失败');
    } finally {
      setSavingRoomId(null);
    }
  };

  const handleSavePlaceMeta = async (e: FormEvent, pid: string) => {
    e.preventDefault();
    if (savingPlaceMetaId) return;
    const cleanName = placeNameDraft.trim();
    if (!cleanName) {
      pushToast({ type: 'error', message: '场所名称不能为空' });
      return;
    }
    setSavingPlaceMetaId(pid);
    try {
      await api.updatePlace(pid, {
        name: cleanName,
        description: placeDescDraft,
      });
      setEditingPlaceId(null);
      pushToast({ type: 'success', message: `场所已更新为「${cleanName}」` });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, '更新场所失败');
    } finally {
      setSavingPlaceMetaId(null);
    }
  };

  const handleCreateRoom = async (e: FormEvent, pid: string, placeFloors: PlaceFloor[]) => {
    e.preventDefault();
    if (creatingRoom) return;
    const cleanName = newRoomName.trim();
    if (!cleanName) {
      pushToast({ type: 'error', message: '请填写新房间名称' });
      return;
    }
    const targetFloorId =
      placeFloors.length >= 2
        ? placeFloors.some((f) => f.id === newRoomFloorId)
          ? newRoomFloorId
          : placeFloors[0].id
        : (placeFloors[0]?.id ?? '1f');
    setCreatingRoom(true);
    try {
      await api.createRoom({
        place_id: pid,
        floor_id: targetFloorId,
        name: cleanName,
        description: newRoomDesc,
      });
      setAddingRoomPlaceId(null);
      setNewRoomName('');
      setNewRoomDesc('');
      pushToast({ type: 'success', message: `已新增房间「${cleanName}」` });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, '新增房间失败');
    } finally {
      setCreatingRoom(false);
    }
  };

  const handleCreatePlace = async (e: FormEvent) => {
    e.preventDefault();
    if (creatingPlace) return;
    const cleanName = newPlaceName.trim();
    if (!cleanName) {
      pushToast({ type: 'error', message: '请填写新场所名称' });
      return;
    }
    setCreatingPlace(true);
    try {
      await api.createPlace({
        name: cleanName,
        category: newPlaceCategory,
        description: newPlaceDesc,
      });
      setShowCreatePlaceForm(false);
      setNewPlaceName('');
      setNewPlaceDesc('');
      pushToast({ type: 'success', message: `已新增小镇场所「${cleanName}」` });
      await syncAllTownViews();
    } catch (err) {
      pushApiError(err, '新增场所失败');
    } finally {
      setCreatingPlace(false);
    }
  };

  const digestTitle =
    effectiveTod === 'night'
      ? '晚安手账'
      : activeWorld && !activeWorld.is_builtin
        ? `${worldName}晨报`
        : '潮汐晨报';

  const showCustomWorldBanner =
    !selectedPlace &&
    worlds.length === 1 &&
    Boolean(activeWorld?.is_builtin) &&
    !customWorldBannerDismissed;

  const handleDismissCustomWorldBanner = () => {
    setCustomWorldBannerDismissed(true);
    try {
      localStorage.setItem(CUSTOM_WORLD_BANNER_DISMISSED_KEY, '1');
    } catch {
      // ignore storage errors
    }
  };
  const digestCharacters = useMemo(() => {
    if (digest && digest.characters.length > 0) {
      return digest.characters;
    }
    return enabledChars.map((ch) => ({
      id: ch.id,
      name: ch.name,
      avatar_url: ch.avatar_url,
      room_id: ch.room_id,
      room_name: ch.room_name,
      place_id: ch.place_id,
      place_name: ch.place_name,
      activity_text: ch.activity_text,
      sleep_state: ch.sleep_state ?? 'awake',
      current_outfit: ch.current_outfit ?? null,
      outfit_summary: ch.current_outfit?.name || ch.current_outfit?.description || '',
      mood_whisper: ch.mood_whisper ?? null,
    }));
  }, [digest, enabledChars]);

  const extraImportantEvents = useMemo(() => {
    if (!digest) return [];
    const upcomingTitles = new Set(digest.upcoming_dates.map((u) => u.title));
    return digest.important_events.filter((ev) => !upcomingTitles.has(ev));
  }, [digest]);

  // E2 Live Room Portal companions & incoming walkers for the map topbar capsule
  const sameRoomCompanions = useMemo(() => {
    void dressPhaseTick;
    if (!effectiveUserRoomId) return [];
    return enabledChars.filter((c) =>
      isSameRoomAsUser(c, effectiveUserRoomId, transitsByChar[c.id] ?? null),
    );
  }, [enabledChars, effectiveUserRoomId, transitsByChar, dressPhaseTick]);

  const incomingToUserRoomEntries = useMemo(() => {
    void dressPhaseTick;
    if (!effectiveUserRoomId) return [];
    const nowMs = Date.now();
    const charNameById = new Map(storeChars.map((c) => [c.id, c.name]));
    const entries: Array<{ name: string; transit: (typeof transitsByChar)[string] }> = [];
    for (const transit of Object.values(transitsByChar)) {
      if (
        transit &&
        transit.to_room_id === effectiveUserRoomId &&
        transit.from_room_id !== effectiveUserRoomId &&
        !isCharacterTransitExpired(transit, undefined, nowMs)
      ) {
        entries.push({
          name: transit.character_name || charNameById.get(transit.character_id) || '居民',
          transit,
        });
      }
    }
    return entries;
  }, [transitsByChar, effectiveUserRoomId, storeChars, dressPhaseTick]);

  useEffect(() => {
    const relevantTransits = effectiveUserRoomId
      ? Object.values(transitsByChar).filter(
          (t) =>
            t &&
            (t.to_room_id === effectiveUserRoomId || t.from_room_id === effectiveUserRoomId),
        )
      : [];
    const nextEndMs = getNextDressingEndMs(relevantTransits);
    if (nextEndMs === null || typeof window === 'undefined') return;
    const delayMs = Math.max(50, nextEndMs - Date.now() + 50);
    const timer = window.setTimeout(() => setDressPhaseTick((n) => n + 1), delayMs);
    return () => window.clearTimeout(timer);
  }, [transitsByChar, effectiveUserRoomId, dressPhaseTick]);

  const incomingToUserRoomSummary = useMemo(() => {
    void dressPhaseTick;
    return formatIncomingTransitSummary(incomingToUserRoomEntries);
  }, [incomingToUserRoomEntries, dressPhaseTick]);

  const mapLocationPortalTarget =
    effectiveUserRoomId && currentLoc ? `/room/${encodeURIComponent(effectiveUserRoomId)}` : '/town';

  const mapLocationPortalAriaLabel = useMemo(() => {
    const base =
      currentLoc && effectiveUserRoomId
        ? `一键回到当前房间：${currentLoc.placeName} ${currentLoc.roomName}`
        : `${worldShortName}漫步中`;
    const extras: string[] = [];
    if (sameRoomCompanions.length > 0) {
      extras.push(`此刻同室：${sameRoomCompanions.map((c) => c.name).join('、')}`);
    }
    if (incomingToUserRoomSummary.hasAny) {
      extras.push(incomingToUserRoomSummary.ariaLabel);
    }
    return extras.length > 0 ? `${base}（${extras.join('；')}）` : base;
  }, [currentLoc, effectiveUserRoomId, worldShortName, sameRoomCompanions, incomingToUserRoomSummary]);

  // E4 Golden ribbon badge when today has an anniversary, festival, or solar term
  const todayRibbonBadge = useMemo(() => {
    if (!digest) return null;
    const todayDate = digest.upcoming_dates?.find((item) => item.is_today);
    const festival = digest.festival?.trim() || '';
    const solarTerm = digest.solar_term?.trim() || '';
    if (todayDate) {
      const noteParts = [
        todayDate.note?.trim() || '',
        festival ? `节日：${festival}` : '',
        solarTerm ? `节气：${solarTerm}` : '',
      ].filter(Boolean);
      return {
        kind: 'anniversary' as const,
        label: `今天 · ${todayDate.title}`,
        title: noteParts.length > 0 ? `${todayDate.title}（${noteParts.join(' · ')}）` : `今日纪念日：${todayDate.title}`,
      };
    }
    if (festival) {
      return {
        kind: 'festival' as const,
        label: festival,
        title: solarTerm ? `今日节日：${festival} · 节气：${solarTerm}` : `今日节日：${festival}`,
      };
    }
    if (solarTerm) {
      return {
        kind: 'solar_term' as const,
        label: solarTerm,
        title: `今日节气：${solarTerm}`,
      };
    }
    return null;
  }, [digest]);

  const readinessSteps = useMemo(() => {
    if (!readiness) return [];
    return [
      {
        id: 'chat-main',
        title: '配置主对话模型（chat_main）',
        desc: '接入并绑定主对话模型，居民就能自然开口交流',
        done: readiness.has_chat_main,
        to: '/settings',
        actionLabel: '去配置模型',
      },
      {
        id: 'characters',
        title: '创建或启用第 1 位居民',
        desc: '添加角色或导入角色卡，让小镇迎来第一位陪伴者',
        done: readiness.active_character_count > 0,
        to: '/characters',
        actionLabel: '去管理角色',
      },
      {
        id: 'password',
        title: '修改默认弱口令（rp-town-dev）',
        desc: '前往设置页安全卡更换个人访问密码，守住私密空间',
        done: !readiness.is_default_password,
        to: '/settings',
        actionLabel: '去修改密码',
      },
    ];
  }, [readiness]);

  const readinessDoneCount = useMemo(
    () => readinessSteps.filter((step) => step.done).length,
    [readinessSteps],
  );

  return (
    <div
      className="town-style-a app-page-bleed w-full min-w-0 flex-1"
      data-tod={effectiveTod}
      style={{ backgroundColor: 'var(--t-bg)' }}
    >
      <div className="max-w-[1320px] mx-auto w-full px-3 sm:px-5 py-3.5 sm:py-6 space-y-3.5 sm:space-y-4">
        {/* Top Style A Toolbar (compact 2-row on narrow mobile, single bar on desktop) */}
        <header
          className="rounded-2xl px-3 sm:px-4 py-2.5 sm:py-3 flex flex-col sm:flex-row sm:flex-wrap sm:items-center sm:justify-between gap-2"
          style={{
            background: 'var(--t-surface)',
            border: '1px solid var(--t-line)',
            boxShadow: 'var(--t-shadow-sm)',
            color: 'var(--t-ink)',
          }}
        >
          {/* Row 1: Clock + Location + Mobile quick refresh */}
          <div className="flex items-center justify-between gap-2 min-w-0">
            <div className="flex flex-wrap items-center gap-1.5 sm:gap-2 min-w-0">
              <span
                data-testid="town-clock-pill"
                className="town-topbar-pill inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] sm:text-xs font-semibold tabular-nums shrink-0"
              >
                <Clock className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                <span>
                  {clockInfo.label} · {TOD_LABELS[effectiveTod]}
                </span>
              </span>

              <Link
                to={mapLocationPortalTarget}
                data-testid="town-location-pill"
                aria-label={mapLocationPortalAriaLabel}
                title={mapLocationPortalAriaLabel}
                className={`town-me-tag town-me-tag--portal min-w-0 max-w-full ${FOCUS_RING}`}
              >
                <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span className="truncate max-w-[140px] sm:max-w-none">
                  你在：{currentLoc ? `${currentLoc.placeName} · ${currentLoc.roomName}` : `${worldShortName}漫步中`}
                </span>
                {sameRoomCompanions.length > 0 && (
                  <span
                    className="tide-mini-avatar-stack inline-flex items-center -space-x-1.5 shrink-0 ml-0.5"
                    aria-hidden="true"
                  >
                    {sameRoomCompanions.slice(0, 3).map((ch) => (
                      <span
                        key={ch.id}
                        className="inline-flex rounded-full ring-1 ring-white/90"
                        title={ch.name}
                      >
                        <StorybookAvatar char={ch} size={18} showMoodDot={false} />
                      </span>
                    ))}
                    {sameRoomCompanions.length > 3 && (
                      <span
                        className="inline-flex items-center justify-center h-[18px] min-w-[18px] px-1 rounded-full text-[9.5px] font-bold tabular-nums ring-1 ring-white/90"
                        style={{ background: 'var(--t-surface-solid)', color: 'var(--t-ink)' }}
                      >
                        +{sameRoomCompanions.length - 3}
                      </span>
                    )}
                  </span>
                )}
                {incomingToUserRoomSummary.hasAny && (
                  <span
                    data-testid="town-portal-incoming-dot"
                    data-phase={
                      incomingToUserRoomSummary.hasDressing && !incomingToUserRoomSummary.hasWalking
                        ? 'dressing'
                        : 'walking'
                    }
                    role="img"
                    aria-label={incomingToUserRoomSummary.shortAriaLabel}
                    title={incomingToUserRoomSummary.title}
                    className="tide-portal-incoming-dot ml-0.5"
                  />
                )}
              </Link>

              {todayRibbonBadge && (
                <span
                  data-testid="town-today-ribbon-badge"
                  title={todayRibbonBadge.title}
                  className="town-ribbon-badge min-w-0 shrink-0"
                >
                  {todayRibbonBadge.kind === 'anniversary' ? (
                    <CalendarHeart className="w-3 h-3 shrink-0" aria-hidden="true" />
                  ) : (
                    <Sparkles className="w-3 h-3 shrink-0" aria-hidden="true" />
                  )}
                  <span className="truncate max-w-[155px] sm:max-w-[220px]">
                    {todayRibbonBadge.label}
                  </span>
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={() => void handleRefresh()}
              disabled={refreshing}
              aria-label="刷新小镇状态"
              className={`sm:hidden town-topbar-pill inline-flex items-center justify-center p-1.5 rounded-full text-xs font-semibold cursor-pointer shrink-0 ${FOCUS_RING}`}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} aria-hidden="true" />
            </button>
          </div>

          {/* Row 2: Actions (single compact scroll strip on narrow mobile with fade affordance, wrapped pills on sm+) */}
          <div
            ref={row2ScrollRef}
            data-testid="town-toolbar-actions"
            className="town-toolbar-actions tide-hscroll-fade min-w-0 max-w-full flex items-center gap-1.5 sm:gap-2 overflow-x-auto no-scrollbar sm:flex-wrap sm:overflow-visible pb-0.5 sm:pb-0"
          >
            {needsHScrollFallback && (
              <span
                ref={row2StartSentinelRef}
                aria-hidden="true"
                className="w-px h-px shrink-0 pointer-events-none -mr-1.5 sm:hidden"
              />
            )}
            {/* 4-tier Time of Day Select */}
            <label className="inline-flex items-center shrink-0 text-xs">
              <span className="sr-only">天色时段</span>
              <select
                data-testid="town-tod-select"
                aria-label="天色时段"
                value={todChoice}
                onChange={(e) => handleTodChange(e.target.value as TimeOfDayChoice)}
                className={`town-topbar-pill px-2.5 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
              >
                <option value="auto">天色：自动 ({TOD_LABELS[clockInfo.autoTod]})</option>
                <option value="morning">清晨</option>
                <option value="afternoon">午后</option>
                <option value="dusk">黄昏</option>
                <option value="night">深夜</option>
              </select>
            </label>

            {/* L1 Quick Shortcut to Home Floorplan */}
            {!selectedPlace && homePlace && (
              <button
                type="button"
                data-testid="town-quick-home-btn"
                onClick={() => {
                  setAdjustMode(false);
                  setL2ViewMode('floorplan');
                  setL2AdjustMode(false);
                  navigate(`/town/${encodeURIComponent(homePlace.id)}`);
                }}
                className={`inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer motion-safe:transition-opacity hover:opacity-95 shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                style={{
                  background: 'var(--t-accent-btn-bg, var(--t-accent))',
                  border: '1px solid var(--t-accent-btn-bg, var(--t-accent))',
                  color: 'var(--t-accent-btn-ink, #ffffff)',
                }}
              >
                <Home className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{homePlace.id === 'home' ? '我家平面图' : `${homePlace.name}平面图`}</span>
              </button>
            )}

            {/* L1 View Toggle */}
            {!selectedPlace && (
              <button
                type="button"
                data-testid="town-view-toggle"
                onClick={() => {
                  setAdjustMode(false);
                  setL1Mode((m) => (m === 'map' ? 'list' : 'map'));
                }}
                className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer motion-safe:transition-colors shrink-0 whitespace-nowrap ${FOCUS_RING}`}
              >
                {l1Mode === 'map' ? (
                  <>
                    <LayoutGrid className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>切列表视图</span>
                  </>
                ) : (
                  <>
                    <MapIcon className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>切地图视图</span>
                  </>
                )}
              </button>
            )}

            {/* Space & Assets Management Dialog Trigger */}
            <button
              type="button"
              data-testid="town-space-manage-btn"
              onClick={() => setSpaceDialogOpen(true)}
              className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer motion-safe:transition-colors shrink-0 whitespace-nowrap ${FOCUS_RING}`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
              <span>空间与底图</span>
            </button>

            {/* World Management Shortcut */}
            <button
              type="button"
              data-testid="map-manage-world-btn"
              onClick={() => navigate('/settings?tab=world')}
              title="切换、创建或导入世界观与地图"
              className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer motion-safe:transition-colors shrink-0 whitespace-nowrap ${FOCUS_RING}`}
            >
              <Globe className="w-3.5 h-3.5" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
              <span>管理世界</span>
            </button>

            {/* Three-State Town Background Toolbar (100% intact for Bug #7) */}
            {!selectedPlace && l1Mode === 'map' && (
              <>
                <input
                  ref={bgInputRef}
                  data-testid="town-bg-upload"
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) {
                      void handleBgUpload(file);
                      e.target.value = '';
                    }
                  }}
                />
                <button
                  type="button"
                  disabled={bgActionBusy}
                  onClick={() => bgInputRef.current?.click()}
                  className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer disabled:opacity-60 shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                >
                  {uploadingBg ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <ImagePlus className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>换自定义底图</span>
                </button>

                {((bgMode === 'svg' && (hasCustomBg || hasPresetBg)) ||
                  (bgMode === 'custom' && hasPresetBg)) && (
                  <button
                    type="button"
                    data-testid="town-restore-preset-bg-btn"
                    disabled={bgActionBusy}
                    onClick={() => {
                      if (bgMode === 'svg') {
                        // Lossless: the custom file (if any) stays on disk. `restore_preset`
                        // only un-hides the built-in watercolor preset.
                        void handleRestorePresetBg();
                        return;
                      }
                      // bgMode === 'custom': physically deletes the custom / AI generated files.
                      openBgDestructiveConfirm({ kind: 'town-bg-restore-preset' });
                    }}
                    className={`inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer disabled:opacity-60 transition-opacity hover:opacity-95 shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                    style={{
                      background: 'var(--t-accent-btn-bg, var(--t-accent))',
                      border: '1px solid var(--t-accent-btn-bg, var(--t-accent))',
                      color: 'var(--t-accent-btn-ink, #ffffff)',
                    }}
                  >
                    {restoringPresetBg ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>
                      {bgMode === 'svg' && hasCustomBg
                        ? '恢复自定义底图'
                        : bgMode === 'svg'
                          ? '恢复水彩底图'
                          : '恢复默认水彩'}
                    </span>
                  </button>
                )}

                {bgMode !== 'svg' && (
                  <button
                    type="button"
                    data-testid="town-clear-bg-btn"
                    disabled={bgActionBusy}
                    onClick={() => void handleClearBg()}
                    className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer disabled:opacity-60 shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                  >
                    {clearingBg ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Layers className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>切扁平底图</span>
                  </button>
                )}

                <button
                  type="button"
                  data-testid="town-ambient-toggle"
                  aria-pressed={ambientEnabled}
                  title={ambientEnabled ? '关闭地图天气与昼夜环境微效' : '开启地图天气与昼夜环境微效'}
                  onClick={handleToggleAmbient}
                  className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer motion-safe:transition-colors shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                  style={
                    ambientEnabled
                      ? {
                          borderColor: 'color-mix(in srgb, var(--t-accent) 42%, var(--t-pill-border))',
                        }
                      : { opacity: 0.78 }
                  }
                >
                  <Wind
                    className="w-3.5 h-3.5 shrink-0"
                    style={{ color: ambientEnabled ? 'var(--t-accent)' : 'var(--t-ink-soft)' }}
                    aria-hidden="true"
                  />
                  <span>氛围微效</span>
                </button>

                <button
                  type="button"
                  onClick={() => setAdjustMode((v) => !v)}
                  className={`${adjustMode ? '' : 'town-topbar-pill'} app-desktop-only-inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold cursor-pointer shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                  style={
                    adjustMode
                      ? {
                          background: 'var(--t-accent-btn-bg, var(--t-accent))',
                          border: '1px solid var(--t-accent-btn-bg, var(--t-accent))',
                          color: 'var(--t-accent-btn-ink, #ffffff)',
                        }
                      : undefined
                  }
                >
                  <Move className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{adjustMode ? '完成微调' : '微调坐标'}</span>
                </button>
              </>
            )}

            <button
              type="button"
              onClick={() => void handleRefresh()}
              disabled={refreshing}
              className={`hidden sm:inline-flex town-topbar-pill items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold cursor-pointer shrink-0 whitespace-nowrap ${FOCUS_RING}`}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} aria-hidden="true" />
              <span>刷新</span>
            </button>

            {needsHScrollFallback && (
              <span
                ref={row2EndSentinelRef}
                aria-hidden="true"
                className="w-px h-px shrink-0 pointer-events-none -ml-1.5 sm:hidden"
              />
            )}
          </div>
        </header>

        {/* C3 Auto-hiding 3-Step Town Readiness Check Card */}
        {!selectedPlace && readiness && !readiness.ready && (
          <section
            data-testid="town-readiness-card"
            aria-label="开镇就绪检查"
            className="rounded-2xl px-3.5 sm:px-4 py-3 space-y-2.5"
            style={{
              background: 'var(--t-surface)',
              border: '1px solid color-mix(in srgb, var(--t-accent) 32%, var(--t-line))',
              boxShadow: 'var(--t-shadow-sm)',
              color: 'var(--t-ink)',
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  aria-hidden="true"
                  className="inline-flex items-center justify-center w-6 h-6 rounded-lg shrink-0"
                  style={{ background: 'var(--t-accent-soft)', color: 'var(--t-accent)' }}
                >
                  <ShieldCheck className="w-3.5 h-3.5" />
                </span>
                <div className="min-w-0">
                  <h2 className="text-xs sm:text-sm font-bold tracking-tight">
                    开镇就绪检查
                  </h2>
                  <p className="text-[11px]" style={{ color: 'var(--t-ink-soft)' }}>
                    完成以下 3 项后，这张引导卡会自动收起
                  </p>
                </div>
              </div>
              <span
                className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold tabular-nums shrink-0"
                style={{ background: 'var(--t-accent-soft)', color: 'var(--t-accent)' }}
              >
                已完成 {readinessDoneCount} / {readinessSteps.length}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              {readinessSteps.map((step) => (
                <div
                  key={step.id}
                  data-testid={`readiness-step-${step.id}`}
                  className="rounded-xl p-2.5 flex flex-col justify-between gap-2 min-w-0"
                  style={{
                    background: 'var(--t-paper)',
                    border: `1px solid ${
                      step.done
                        ? 'color-mix(in srgb, var(--t-me-badge) 36%, var(--t-line))'
                        : 'var(--t-line)'
                    }`,
                  }}
                >
                  <div className="flex items-start gap-2 min-w-0">
                    <span
                      aria-hidden="true"
                      className="mt-0.5 inline-flex items-center justify-center w-4 h-4 rounded-full shrink-0"
                      style={{
                        background: step.done ? 'var(--t-me-soft)' : 'var(--t-accent-soft)',
                        color: step.done ? 'var(--t-me-badge)' : 'var(--t-accent)',
                      }}
                    >
                      {step.done ? (
                        <CheckCircle2 className="w-3.5 h-3.5" />
                      ) : (
                        <span className="w-1.5 h-1.5 rounded-full bg-current" />
                      )}
                    </span>
                    <div className="min-w-0">
                      <div className="text-xs font-semibold leading-snug">{step.title}</div>
                      <p className="text-[11px] leading-relaxed mt-0.5" style={{ color: 'var(--t-ink-soft)' }}>
                        {step.desc}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center justify-end">
                    {step.done ? (
                      <span
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-semibold"
                        style={{ background: 'var(--t-me-soft)', color: 'var(--t-me-badge)' }}
                      >
                        <Check className="w-3 h-3" aria-hidden="true" />
                        <span>已完成</span>
                      </span>
                    ) : (
                      <Link
                        to={step.to}
                        className={`inline-flex items-center gap-0.5 px-2.5 py-1 rounded-full text-[11px] font-semibold transition-opacity hover:opacity-95 ${FOCUS_RING}`}
                        style={{
                          background: 'var(--t-accent-btn-bg, var(--t-accent))',
                          color: 'var(--t-accent-btn-ink, #ffffff)',
                        }}
                      >
                        <span>{step.actionLabel}</span>
                        <ChevronRight className="w-3 h-3" aria-hidden="true" />
                      </Link>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* 3A Dismissible Custom-World Gentle Onboarding Banner */}
        {showCustomWorldBanner && (
          <div
            data-testid="map-custom-world-banner"
            role="region"
            aria-label="自定义世界提示"
            className="rounded-2xl px-3.5 sm:px-4 py-2.5 flex flex-wrap items-center justify-between gap-2.5"
            style={{
              background: 'var(--t-surface)',
              border: '1px solid var(--t-line)',
              boxShadow: 'var(--t-shadow-sm)',
              color: 'var(--t-ink)',
            }}
          >
            <div className="flex items-center gap-2 min-w-0 flex-1">
              <span
                aria-hidden="true"
                className="inline-flex items-center justify-center w-6 h-6 rounded-lg shrink-0"
                style={{ background: 'var(--t-accent-soft)', color: 'var(--t-accent)' }}
              >
                <Sparkles className="w-3.5 h-3.5" />
              </span>
              <p className="text-xs leading-relaxed min-w-0">
                当前为内置示例世界「潮汐小镇」· 想换成贴合自己人设的世界观和地图？
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => navigate('/settings?tab=world&wizard=1')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold cursor-pointer motion-safe:transition-opacity hover:opacity-95 whitespace-nowrap ${FOCUS_RING}`}
                style={{
                  background: 'var(--t-accent-btn-bg, var(--t-accent))',
                  color: 'var(--t-accent-btn-ink, #ffffff)',
                }}
              >
                <Globe className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>创建 / 导入我的世界</span>
              </button>
              <button
                type="button"
                data-testid="map-custom-world-banner-dismiss"
                aria-label="关闭自定义世界提示"
                title="不再提示"
                onClick={handleDismissCustomWorldBanner}
                className={`town-topbar-pill inline-flex items-center justify-center w-7 h-7 rounded-full cursor-pointer shrink-0 ${FOCUS_RING}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        )}

        {/* Collapsible Tide Morning Digest / Night Journal Card (L1 Overview) */}
        {!selectedPlace && (
          <section
            data-testid="town-digest-card"
            aria-label={digestTitle}
            className="rounded-2xl overflow-hidden transition-colors"
            style={{
              background: 'var(--t-surface)',
              border: '1px solid var(--t-line)',
              boxShadow: 'var(--t-shadow-sm)',
              color: 'var(--t-ink)',
            }}
          >
            {/* Header Strip */}
            <div className="px-3.5 sm:px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <span
                  className="inline-flex items-center justify-center w-6 h-6 rounded-lg shrink-0"
                  style={{ background: 'var(--t-accent-soft)', color: 'var(--t-accent)' }}
                  aria-hidden="true"
                >
                  {effectiveTod === 'night' ? (
                    <MoonStar className="w-3.5 h-3.5" />
                  ) : (
                    <SunMedium className="w-3.5 h-3.5" />
                  )}
                </span>
                <h2 className="text-sm font-bold tracking-tight">{digestTitle}</h2>

                {digest ? (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] sm:text-xs" style={{ color: 'var(--t-ink-soft)' }}>
                    <span className="tabular-nums font-medium" style={{ color: 'var(--t-ink)' }}>
                      {digest.local_date} {digest.weekday_cn}
                    </span>
                    {digest.lunar_text && <span>· {digest.lunar_text}</span>}
                    {digest.solar_term && (
                      <span
                        className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold"
                        style={{ background: 'var(--t-me-soft)', color: 'var(--t-me-badge)' }}
                      >
                        {digest.solar_term}
                      </span>
                    )}
                    {digest.festival && (
                      <span
                        className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold"
                        style={{ background: 'var(--t-accent-soft)', color: 'var(--t-accent)' }}
                      >
                        {digest.festival}
                      </span>
                    )}
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] town-topbar-pill">
                      <CloudSun className="w-3 h-3 shrink-0" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                      <span>{digest.weather || '晴朗微风'}</span>
                    </span>
                  </div>
                ) : loadingDigest ? (
                  <span className="text-xs" style={{ color: 'var(--t-ink-soft)' }}>
                    正在翻开今日手账…
                  </span>
                ) : null}
              </div>

              <div className="flex items-center gap-2 shrink-0">
                {digest && digestCollapsed && (
                  <Link
                    to="/memoir?tab=backstage"
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium town-topbar-pill hover:opacity-90 ${FOCUS_RING}`}
                  >
                    <BookOpen className="w-3 h-3" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                    <span>
                      日记 {digest.diary_count_today} · 幕后 {digest.backstage_count_today}
                    </span>
                  </Link>
                )}

                <button
                  type="button"
                  data-testid="town-digest-toggle"
                  aria-expanded={!digestCollapsed}
                  aria-controls={digestBodyId}
                  onClick={handleToggleDigest}
                  className={`town-topbar-pill inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer ${FOCUS_RING}`}
                >
                  <span>{digestCollapsed ? '展开手账' : '收起'}</span>
                  {digestCollapsed ? (
                    <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
                  ) : (
                    <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>

            {/* Expandable Digest Body */}
            {!digestCollapsed && (
              <div
                id={digestBodyId}
                className="px-3.5 sm:px-4 pb-3.5 pt-2.5 space-y-3"
                style={{ borderTop: '1px solid var(--t-line)' }}
              >
                {/* Upcoming Birthdays/Anniversaries + Diary & Backstage Shortcut Links */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    {digest?.upcoming_dates && digest.upcoming_dates.length > 0 && (
                      <>
                        {digest.upcoming_dates.slice(0, 4).map((item) => (
                          <span
                            key={`${item.id || item.title}-${item.target_date}`}
                            data-testid="town-digest-upcoming-pill"
                            className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold"
                            style={{
                              background: item.is_today
                                ? 'var(--t-accent-btn-bg, var(--t-accent))'
                                : 'var(--t-accent-soft)',
                              color: item.is_today
                                ? 'var(--t-accent-btn-ink, #ffffff)'
                                : 'var(--t-accent)',
                            }}
                            title={item.note || item.target_date}
                          >
                            <CalendarHeart className="w-3 h-3 shrink-0" aria-hidden="true" />
                            <span>
                              {item.is_today
                                ? `今天 · ${item.title}`
                                : `${item.title} · 还有 ${item.days_until} 天`}
                            </span>
                          </span>
                        ))}
                      </>
                    )}
                    {extraImportantEvents.map((ev) => (
                      <span
                        key={ev}
                        className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold"
                        style={{ background: 'var(--t-accent-soft)', color: 'var(--t-accent)' }}
                      >
                        <CalendarHeart className="w-3 h-3 shrink-0" aria-hidden="true" />
                        <span>{ev}</span>
                      </span>
                    ))}
                  </div>

                  {/* Quick links to Memoir Backstage & Diaries */}
                  <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                    <Link
                      to="/memoir?tab=diary"
                      data-testid="town-digest-diary-link"
                      className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold hover:border-[var(--t-accent)] transition-colors ${FOCUS_RING}`}
                    >
                      <BookOpen className="w-3 h-3" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                      <span>今日新日记</span>
                      <span className="tabular-nums font-bold" style={{ color: 'var(--t-accent)' }}>
                        {digest?.diary_count_today ?? 0}
                      </span>
                    </Link>

                    <Link
                      to="/memoir?tab=backstage"
                      data-testid="town-digest-backstage-link"
                      className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold hover:border-[var(--t-accent)] transition-colors ${FOCUS_RING}`}
                    >
                      <Theater className="w-3 h-3" style={{ color: 'var(--t-me-badge)' }} aria-hidden="true" />
                      <span>幕后小剧场</span>
                      <span className="tabular-nums font-bold" style={{ color: 'var(--t-me-badge)' }}>
                        {digest?.backstage_count_today ?? 0}
                      </span>
                    </Link>
                  </div>
                </div>

                {/* Resident Cards (Location + Outfit Phrase + Poetic Mood Whisper) */}
                {digestCharacters.length > 0 && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    {digestCharacters.map((ch) => {
                      const outfitLine =
                        ch.outfit_summary?.trim() ||
                        ch.current_outfit?.name?.trim() ||
                        ch.current_outfit?.description?.trim() ||
                        '';
                      const whisper = ch.mood_whisper?.trim() || null;
                      const locationText = [ch.place_name || '小镇', ch.room_name]
                        .filter(Boolean)
                        .join(' · ');

                      return (
                        <button
                          key={ch.id}
                          type="button"
                          data-testid={`town-digest-char-${ch.id}`}
                          onClick={() => {
                            if (ch.room_id) {
                              void handleEnterRoom({ id: ch.room_id, name: ch.room_name || ch.room_id });
                            } else if (ch.place_id) {
                              navigate(`/town/${encodeURIComponent(ch.place_id)}`);
                            }
                          }}
                          className={`rounded-xl p-2.5 sm:p-3 text-left flex items-start gap-2.5 transition-colors hover:border-[var(--t-accent)] cursor-pointer ${FOCUS_RING}`}
                          style={{
                            background: 'var(--t-paper)',
                            border: '1px solid var(--t-line)',
                            color: 'var(--t-ink)',
                          }}
                        >
                          <StorybookAvatar char={ch} size={36} moodWhisper={whisper} />
                          <div className="min-w-0 flex-1 space-y-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="text-xs sm:text-[13px] font-bold truncate">
                                {ch.name}
                              </span>
                              <span
                                className="inline-flex items-center gap-1 text-[11px] truncate"
                                style={{ color: 'var(--t-ink-soft)' }}
                              >
                                <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" />
                                <span className="truncate">{locationText}</span>
                              </span>
                              {whisper && (
                                <span
                                  data-testid={`town-digest-mood-${ch.id}`}
                                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-medium max-w-full"
                                  style={{
                                    background: 'var(--t-accent-soft)',
                                    color: 'var(--t-accent)',
                                  }}
                                >
                                  <Sparkles className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                                  <span className="truncate">{whisper}</span>
                                </span>
                              )}
                            </div>

                            {ch.activity_text && (
                              <p
                                className="text-[11px] truncate"
                                style={{ color: 'var(--t-ink-soft)' }}
                              >
                                {ch.sleep_state === 'asleep' ? '熟睡中 · ' : ''}
                                {ch.activity_text}
                              </p>
                            )}

                            {outfitLine && (
                              <p
                                className="inline-flex items-center gap-1 text-[11px] max-w-full truncate"
                                style={{ color: 'var(--t-ink-soft)' }}
                              >
                                <Shirt className="w-3 h-3 shrink-0" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                                <span className="truncate">今日穿搭：{outfitLine}</span>
                              </p>
                            )}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {/* Main Stage Card */}
        <section className="town-stage-card">
          {/* Breadcrumb, L2 Toolbar & Subtitle */}
          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2 min-w-0">
              {selectedPlace ? (
                <>
                  <div className="flex items-center gap-2 flex-wrap min-w-0">
                    <button
                      type="button"
                      data-testid="town-breadcrumb-back"
                      onClick={() => navigate('/town')}
                      className={`town-topbar-pill inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold cursor-pointer transition-colors shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                    >
                      <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>返回{worldShortName}总览</span>
                    </button>
                    <ChevronRight className="w-4 h-4 shrink-0" style={{ color: 'var(--t-ink-soft)' }} aria-hidden="true" />
                    <h1 className="text-base sm:text-lg font-bold truncate">{selectedPlace.name}</h1>
                  </div>

                  {/* L2 View & Three-State Floorplan Controls (mobile 390px flex-wrap, zero overflow) */}
                  <div className="flex flex-wrap items-center gap-1.5 sm:gap-2 min-w-0 max-w-full">
                    <button
                      type="button"
                      data-testid="l2-view-mode-toggle"
                      onClick={() => {
                        setL2AdjustMode(false);
                        setL2ViewMode((m) => (m === 'floorplan' ? 'list' : 'floorplan'));
                      }}
                      className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer transition-colors shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                    >
                      {l2ViewMode === 'floorplan' ? (
                        <>
                          <LayoutGrid className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                          <span>切列表视图</span>
                        </>
                      ) : (
                        <>
                          <MapIcon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                          <span>切平面图</span>
                        </>
                      )}
                    </button>

                    {l2ViewMode === 'floorplan' && (() => {
                      const activePrefix = `${selectedPlace.id}:${activeFloor.id}:`;
                      const l2FloorBusy = Boolean(
                        floorplanBusyKey && floorplanBusyKey.startsWith(activePrefix),
                      );
                      const uploadingThisFloor = floorplanBusyKey === `${activePrefix}upload`;
                      const restoringThisFloor = floorplanBusyKey === `${activePrefix}restore`;
                      const clearingThisFloor = floorplanBusyKey === `${activePrefix}clear`;

                      return (
                        <>
                          <input
                            ref={floorplanInputRef}
                            data-testid="l2-floorplan-upload-input"
                            type="file"
                            accept="image/*"
                            className="hidden"
                            onChange={(e) => {
                              const file = e.target.files?.[0];
                              if (file) {
                                void handleFloorplanUpload(
                                  selectedPlace.id,
                                  activeFloor.id,
                                  file,
                                  `${selectedPlace.name} · ${activeFloor.name}`,
                                );
                                e.target.value = '';
                              }
                            }}
                          />

                          <button
                            type="button"
                            data-testid="l2-adjust-toggle"
                            aria-pressed={l2AdjustMode}
                            onClick={() => setL2AdjustMode((v) => !v)}
                            className={`${l2AdjustMode ? '' : 'town-topbar-pill'} inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                            style={
                              l2AdjustMode
                                ? {
                                    background: 'var(--t-accent-btn-bg, var(--t-accent))',
                                    border: '1px solid var(--t-accent-btn-bg, var(--t-accent))',
                                    color: 'var(--t-accent-btn-ink, #ffffff)',
                                  }
                                : undefined
                            }
                          >
                            <Move className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span>{l2AdjustMode ? '完成微调' : '微调点位'}</span>
                          </button>

                          <button
                            type="button"
                            data-testid="l2-upload-floorplan-btn"
                            disabled={l2FloorBusy}
                            onClick={() => floorplanInputRef.current?.click()}
                            className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer disabled:opacity-60 shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                          >
                            {uploadingThisFloor ? (
                              <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" aria-hidden="true" />
                            ) : (
                              <ImagePlus className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            )}
                            <span>换平面图</span>
                          </button>

                          {((activeFloor.bg_mode === 'svg' &&
                            (activeFloor.has_custom || activeFloor.has_preset)) ||
                            (activeFloor.bg_mode === 'custom' && activeFloor.has_preset)) && (
                              <button
                                type="button"
                                data-testid="l2-restore-floorplan-btn"
                                disabled={l2FloorBusy}
                                onClick={() => {
                                  const label = `${selectedPlace.name} · ${activeFloor.name}`;
                                  if (activeFloor.bg_mode === 'svg') {
                                    // Lossless: the custom floorplan (if any) stays on disk.
                                    void handleRestorePresetFloorplan(
                                      selectedPlace.id,
                                      activeFloor.id,
                                      label,
                                    );
                                    return;
                                  }
                                  // bgMode === 'custom': physically deletes the custom file.
                                  openBgDestructiveConfirm({
                                    kind: 'floorplan-restore-preset',
                                    placeId: selectedPlace.id,
                                    floorId: activeFloor.id,
                                    floorLabel: label,
                                  });
                                }}
                                className={`inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer disabled:opacity-60 transition-opacity hover:opacity-95 shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                                style={{
                                  background: 'var(--t-accent-btn-bg, var(--t-accent))',
                                  border: '1px solid var(--t-accent-btn-bg, var(--t-accent))',
                                  color: 'var(--t-accent-btn-ink, #ffffff)',
                                }}
                              >
                                {restoringThisFloor ? (
                                  <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" aria-hidden="true" />
                                ) : (
                                  <RotateCcw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                                )}
                                <span>
                                  {activeFloor.bg_mode === 'svg'
                                    ? activeFloor.has_custom
                                      ? '恢复自定义平面图'
                                      : '恢复水彩平面图'
                                    : '恢复默认水彩'}
                                </span>
                              </button>
                            )}

                          {activeFloor.bg_mode !== 'svg' && (
                            <button
                              type="button"
                              data-testid="l2-clear-floorplan-btn"
                              disabled={l2FloorBusy}
                              onClick={() =>
                                void handleClearFloorplan(
                                  selectedPlace.id,
                                  activeFloor.id,
                                  `${selectedPlace.name} · ${activeFloor.name}`,
                                )
                              }
                              className={`town-topbar-pill inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-full text-[11px] sm:text-xs font-semibold cursor-pointer disabled:opacity-60 shrink-0 whitespace-nowrap ${FOCUS_RING}`}
                            >
                              {clearingThisFloor ? (
                                <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" aria-hidden="true" />
                              ) : (
                                <Layers className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              )}
                              <span>切建筑简图</span>
                            </button>
                          )}
                        </>
                      );
                    })()}
                  </div>
                </>
              ) : (
                <>
                  <div className="flex items-center gap-2">
                    <h1 className="text-base sm:text-lg font-bold">{worldName} · 总览地图</h1>
                  </div>
                  <p className="text-xs" style={{ color: 'var(--t-ink-soft)' }}>
                    点任意地点进入内部房间，随时间自动切换清晨/午后/黄昏/深夜天色
                  </p>
                </>
              )}
            </div>

            {selectedPlace && (
              <p className="text-xs" style={{ color: 'var(--t-ink-soft)' }}>
                {l2ViewMode === 'floorplan'
                  ? '单击房间标查看在场居民，双击直接进房聊天；可切换楼层或开启微调拖拽点位'
                  : '点击进入房间秒切当面聊；点击角色胶囊可直达并 @她 搭话'}
              </p>
            )}
          </div>

          {/* Content Body */}
          {(bootstrapLoading || loadingMap) && effectivePlaces.length === 0 ? (
            <div className="h-[340px] rounded-2xl animate-pulse" style={{ background: 'var(--t-paper)' }} />
          ) : placeId && !selectedPlace ? (
            <div
              className="rounded-2xl p-8 text-center space-y-3"
              style={{ background: 'var(--t-paper)', border: '1px solid var(--t-line)' }}
            >
              <p className="text-sm" style={{ color: 'var(--t-ink-soft)' }}>
                没有找到编号为 “{placeId}” 的{worldShortName}地点。
              </p>
              <button
                type="button"
                onClick={() => navigate('/town')}
                className={`px-4 py-2 rounded-full text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                style={{
                  background: 'var(--t-accent-btn-bg, var(--t-accent))',
                  color: 'var(--t-accent-btn-ink, #ffffff)',
                }}
              >
                返回{worldShortName}总览
              </button>
            </div>
          ) : selectedPlace ? (
            l2ViewMode === 'floorplan' ? (
              <PlaceFloorplanView
                place={selectedPlace}
                rooms={selectedPlaceRooms}
                userRoomId={effectiveUserRoomId}
                tod={effectiveTod}
                activeFloorId={activeFloor.id}
                onChangeFloor={handleChangeFloor}
                adjusting={l2AdjustMode}
                movingRoomId={movingRoomId}
                onEnterRoom={(roomId, mention) => {
                  const room = selectedPlaceRooms.find((r) => r.id === roomId);
                  void handleEnterRoom({ id: roomId, name: room?.name ?? roomId }, mention);
                }}
                onMoveToRoom={(roomId) => {
                  const room = selectedPlaceRooms.find((r) => r.id === roomId);
                  void handleMoveOnly({ id: roomId, name: room?.name ?? roomId });
                }}
                onUpdateRoomPosition={handleUpdateRoomPosition}
              />
            ) : (
              <PlaceRoomsView
                place={selectedPlace}
                rooms={selectedPlaceRooms}
                userRoomId={effectiveUserRoomId}
                tod={effectiveTod}
                movingRoomId={movingRoomId}
                homePlaceId={activeWorld?.home_place_id}
                onEnterRoom={(room, mention) => void handleEnterRoom(room, mention)}
                onMoveOnly={(room) => void handleMoveOnly(room)}
              />
            )
          ) : l1Mode === 'map' ? (
            <TownMapSvg
              tod={effectiveTod}
              places={effectivePlaces}
              userRoomId={effectiveUserRoomId}
              userPlaceId={currentLoc?.placeId ?? null}
              userRoomName={currentLoc?.roomName ?? null}
              world={activeWorld}
              bgImageUrl={mapConfig.bg_image_url}
              bgNightImageUrl={mapConfig.bg_night_image_url}
              weather={digest?.weather}
              weatherCode={digest?.weather_code}
              weatherIsDay={digest?.weather_is_day}
              season={digest?.season}
              ambientEnabled={ambientEnabled}
              adjustMode={adjustMode}
              savingPlaceId={savingPlaceId}
              onSelectPlace={(pid) => navigate(`/town/${encodeURIComponent(pid)}`)}
              onUpdatePlaceCoords={(pid, x, y) => void handleUpdatePlaceCoords(pid, x, y)}
            />
          ) : (
            /* L1 List View */
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {effectivePlaces
                .filter((p) => p.enabled !== false)
                .map((place) => {
                  const isMeHere = currentLoc?.placeId === place.id;
                  const chars = place.characters ?? [];
                  const roomCount = place.room_count || place.rooms?.length || 0;
                  return (
                    <button
                      key={place.id}
                      type="button"
                      data-testid={`place-card-${place.id}`}
                      onClick={() => navigate(`/town/${encodeURIComponent(place.id)}`)}
                      className={`rounded-2xl p-4 text-left flex flex-col justify-between gap-3 transition-transform hover:-translate-y-0.5 cursor-pointer ${FOCUS_RING}`}
                      style={{
                        background: 'var(--t-surface-solid)',
                        border: `1.5px solid ${isMeHere ? 'var(--t-accent)' : 'var(--t-line)'}`,
                      }}
                    >
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[15px] font-bold">{place.name}</span>
                          <span className="text-xs" style={{ color: 'var(--t-ink-soft)' }}>
                            {roomCount} 个房间 · 进入
                          </span>
                        </div>
                        <p className="text-xs leading-relaxed line-clamp-2" style={{ color: 'var(--t-ink-soft)' }}>
                          {place.description || '点击查看内部房间与在场角色'}
                        </p>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        {isMeHere && (
                          <span className="town-me-tag">
                            我在这{currentLoc?.roomName ? ` · ${currentLoc.roomName}` : ''}
                          </span>
                        )}
                        {chars.length > 0 ? (
                          chars.map((c) => (
                            <span key={c.id} className="town-char-pill">
                              <StorybookAvatar char={c} size={24} moodWhisper={c.mood_whisper} />
                              <span className="text-xs truncate max-w-[200px]">
                                <strong>{c.name}</strong>
                                {c.room_name ? ` · ${c.room_name}` : ''}
                                {c.activity_text ? `（${c.activity_text}）` : ''}
                              </span>
                            </span>
                          ))
                        ) : (
                          <span
                            className="inline-flex items-center gap-1 text-xs"
                            style={{ color: 'var(--t-ink-soft)' }}
                          >
                            <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
                            当前安静无人
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
            </div>
          )}

          {/* Quick Live Character Bar */}
          {enabledChars.length > 0 && (
            <div
              className="pt-2 flex flex-wrap items-center justify-between gap-2 text-xs"
              style={{ borderTop: '1px solid var(--t-line)', color: 'var(--t-ink-soft)' }}
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1 font-semibold">
                  <Users className="w-3.5 h-3.5" style={{ color: 'var(--t-accent)' }} aria-hidden="true" />
                  此刻{worldShortName}里：
                </span>
                {enabledChars.map((ch) => (
                  <button
                    key={ch.id}
                    type="button"
                    onClick={() => {
                      if (ch.room_id) {
                        void handleEnterRoom({ id: ch.room_id, name: ch.room_name || ch.room_id });
                      } else if (ch.place_id) {
                        navigate(`/town/${encodeURIComponent(ch.place_id)}`);
                      }
                    }}
                    className={`town-char-pill hover:border-[var(--t-accent)] motion-safe:transition-colors cursor-pointer ${FOCUS_RING}`}
                    style={{ color: 'var(--t-ink)' }}
                  >
                    <StorybookAvatar char={ch} size={22} moodWhisper={ch.mood_whisper} />
                    <span className="font-semibold">{ch.name}</span>
                    <span style={{ color: 'var(--t-ink-soft)' }}>
                      · {ch.place_name || worldName}
                      {ch.room_name ? ` ${ch.room_name}` : ''}
                    </span>
                  </button>
                ))}
              </div>
              <span className="text-[11px] hidden lg:inline">
                {activeWorld && !activeWorld.is_builtin
                  ? activeWorld.subtitle || `${worldName} · 主题地图与四档天色`
                  : '手绘俯视小镇 · 四档天色与深夜窗灯 · 主角的家真实户型'}
              </span>
            </div>
          )}
        </section>

        {/* D5 Living-Room Fridge Sticky Notes Card (below hero map canvas on L1 overview) */}
        {!selectedPlace && <FridgeNotesCard refreshSignal={fridgeRefreshSeq} />}
      </div>

      {/* Native <dialog> Modal: Space & Map Assets Management */}
      <dialog
        ref={spaceDialogRef}
        data-testid={spaceDialogOpen ? 'town-space-manage-dialog' : undefined}
        aria-labelledby={spaceDialogTitleId}
        onClose={() => {
          if (spaceDialogRef.current) spaceDialogRef.current.returnValue = '';
          if (spaceClosingByPropRef.current) {
            spaceClosingByPropRef.current = false;
            return;
          }
          setSpaceDialogOpen(false);
        }}
        {...({ closedby: 'any' } as Record<string, string>)}
        className="tide-sheet-dialog"
        style={{ width: 'min(calc(100dvw - 1.5rem - var(--sal) - var(--sar)), 46rem)' }}
      >
        {spaceDialogOpen && (
          <>
            <input
              ref={spaceFileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) {
                  void handleSpaceAssetFileSelected(file);
                  e.target.value = '';
                }
              }}
            />

            <div className="px-5 py-4 border-b border-[#EFE8DC] flex items-center justify-between gap-3 shrink-0 bg-[#FFFDFA]">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <SlidersHorizontal className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  <h1 id={spaceDialogTitleId} className="text-base font-bold text-[#2C2520] truncate">
                    空间与底图管理
                  </h1>
                </div>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  重命名房间与场所、管理楼层与室内平面图、上传昼/夜全景底图或扩建新空间
                </p>
              </div>
              <button
                ref={spaceCloseBtnRef}
                type="button"
                autoFocus
                onClick={() => spaceDialogRef.current?.close('close')}
                aria-label="关闭空间与底图管理"
                className={`p-2 rounded-xl hover:bg-[#FAF7F2] text-[#6E6259] cursor-pointer ${MODAL_FOCUS_RING}`}
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>

            <div className="flex-1 min-h-0 overflow-y-auto p-4 sm:p-5 space-y-5 bg-[#FCFBF8] tide-thin-scrollbar">
              {/* Section 1: Day & Night Overview Backgrounds */}
              <section className="rounded-2xl bg-white border border-[#E8E0D5] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-bold text-[#2C2520]">{worldShortName}昼 / 夜全景底图</h2>
                    <p className="text-[11px] text-[#6E6259]">
                      当前模式：{bgMode === 'preset' ? '手绘水彩预设' : bgMode === 'custom' ? '自定义全景图' : '扁平矢量'}
                      {bgMode === 'svg' && hasCustomBg ? '（自定义底图已保留在磁盘，随时可切回）' : ''}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {bgMode === 'svg' && hasCustomBg && (
                      <button
                        type="button"
                        data-testid="space-restore-custom-town-bg"
                        disabled={bgActionBusy}
                        onClick={() => void handleRestorePresetBg()}
                        className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#EEF5F0] hover:bg-[#E1EFE6] border border-[#CFE3D6] text-xs font-semibold text-[#355A44] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                      >
                        {restoringPresetBg ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                        ) : (
                          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                        )}
                        <span>恢复自定义底图</span>
                      </button>
                    )}
                    {hasCustomBg && (
                      <button
                        type="button"
                        data-testid="space-delete-custom-town-bg"
                        disabled={bgActionBusy}
                        onClick={() => openBgDestructiveConfirm({ kind: 'town-bg-delete-custom' })}
                        className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-xs font-semibold text-[#A63530] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>删除自定义底图</span>
                      </button>
                    )}
                    <button
                      type="button"
                      data-testid="space-upload-town-day-bg"
                      disabled={Boolean(uploadingAssetKey)}
                      onClick={() => triggerSpaceAssetUpload('town_bg', '日间小镇全景底图')}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E6DDD0] hover:border-[#C86D4E] text-xs font-semibold text-[#2C2520] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                    >
                      {uploadingAssetKey === 'town_bg:global' ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin text-[#C86D4E]" aria-hidden="true" />
                      ) : (
                        <SunMedium className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                      )}
                      <span>上传日间底图</span>
                    </button>

                    <button
                      type="button"
                      data-testid="space-upload-town-night-bg"
                      disabled={Boolean(uploadingAssetKey)}
                      onClick={() => triggerSpaceAssetUpload('town_bg_night', '夜间小镇全景底图')}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#EEF2F7] hover:bg-[#E0E8F2] border border-[#CFDCEB] text-xs font-semibold text-[#2F4760] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                    >
                      {uploadingAssetKey === 'town_bg_night:global' ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                      ) : (
                        <MoonStar className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>上传夜间底图</span>
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5 text-[11px] text-[#6E6259]">
                  <div className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] p-2.5 flex items-center gap-2.5 min-w-0">
                    {mapConfig.bg_image_url ? (
                      <img
                        src={buildApiUrl(mapConfig.bg_image_url)}
                        alt="日间全景底图预览"
                        loading="lazy"
                        decoding="async"
                        className="w-12 h-8 rounded-lg object-cover border border-[#E6DDD0] shrink-0"
                      />
                    ) : (
                      <div className="w-12 h-8 rounded-lg bg-[#EFE9DF] flex items-center justify-center shrink-0">
                        <SunMedium className="w-4 h-4 text-[#9C8F84]" aria-hidden="true" />
                      </div>
                    )}
                    <div className="min-w-0">
                      <div className="font-semibold text-[#2C2520]">日间底图</div>
                      <div className="truncate">
                        {mapConfig.bg_image_url
                          ? '已配置'
                          : bgMode === 'svg' && hasCustomBg
                            ? '已保留（扁平隐藏）'
                            : '扁平矢量'}
                      </div>
                    </div>
                  </div>

                  <div className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] p-2.5 flex items-center gap-2.5 min-w-0">
                    {mapConfig.bg_night_image_url ? (
                      <img
                        src={buildApiUrl(mapConfig.bg_night_image_url)}
                        alt="夜间全景底图预览"
                        loading="lazy"
                        decoding="async"
                        className="w-12 h-8 rounded-lg object-cover border border-[#E6DDD0] shrink-0"
                      />
                    ) : (
                      <div className="w-12 h-8 rounded-lg bg-[#243449] flex items-center justify-center shrink-0">
                        <MoonStar className="w-4 h-4 text-[#ffd982]" aria-hidden="true" />
                      </div>
                    )}
                    <div className="min-w-0">
                      <div className="font-semibold text-[#2C2520]">夜间底图</div>
                      <div className="truncate">
                        {mapConfig.bg_night_image_url
                          ? '已配置'
                          : bgMode === 'svg' && hasCustomBg
                            ? '已保留（扁平隐藏）'
                            : '随日间调暗'}
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              {/* Section 2: Places & Rooms CRUD */}
              <section className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-bold text-[#2C2520]">
                    全部场所与房间（{managedPlaces.length} 处场所）
                  </h2>
                  <button
                    type="button"
                    data-testid="space-create-place-btn"
                    onClick={() => setShowCreatePlaceForm((v) => !v)}
                    className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#FCEEE8] hover:bg-[#F7DFD4] border border-[#F2D5C7] text-xs font-semibold text-[#B35B3D] cursor-pointer ${MODAL_FOCUS_RING}`}
                  >
                    <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>{showCreatePlaceForm ? '收起新场所' : '新增场所'}</span>
                  </button>
                </div>

                {/* Create New Place Form */}
                {showCreatePlaceForm && (
                  <form
                    onSubmit={(e) => void handleCreatePlace(e)}
                    className="rounded-2xl bg-[#FFF9F5] border border-[#EBC5B3] p-4 space-y-3"
                  >
                    <div className="text-xs font-bold text-[#B35B3D]">新建{worldShortName}场所</div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <div className="space-y-1">
                        <label htmlFor="new-place-name" className="block text-[11px] font-semibold text-[#534A43]">
                          场所名称 <span aria-hidden="true">*</span>
                        </label>
                        <input
                          id="new-place-name"
                          name="place_name"
                          type="text"
                          required
                          maxLength={64}
                          value={newPlaceName}
                          onChange={(e) => setNewPlaceName(e.target.value)}
                          onKeyDown={(e) => {
                            if (isImeEnter(e)) e.preventDefault();
                          }}
                          placeholder="例如：海边灯塔、花艺温室"
                          className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                        />
                      </div>

                      <div className="space-y-1">
                        <label htmlFor="new-place-cat" className="block text-[11px] font-semibold text-[#534A43]">
                          场所类别
                        </label>
                        <select
                          id="new-place-cat"
                          name="place_category"
                          value={newPlaceCategory}
                          onChange={(e) => setNewPlaceCategory(e.target.value)}
                          className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                        >
                          {PLACE_CATEGORY_OPTIONS.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="space-y-1">
                      <label htmlFor="new-place-desc" className="block text-[11px] font-semibold text-[#534A43]">
                        场所氛围描述（可选）
                      </label>
                      <textarea
                        id="new-place-desc"
                        name="place_desc"
                        rows={2}
                        value={newPlaceDesc}
                        onChange={(e) => setNewPlaceDesc(e.target.value)}
                        placeholder="写几句环境光线与气质描写，角色聊天时也会自然感知到…"
                        className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                      />
                    </div>

                    <div className="flex items-center justify-end gap-2">
                      <button
                        type="button"
                        onClick={() => setShowCreatePlaceForm(false)}
                        className={`px-3 py-1.5 rounded-xl bg-white border border-[#E6DDD0] text-xs text-[#6E6259] cursor-pointer ${MODAL_FOCUS_RING}`}
                      >
                        取消
                      </button>
                      <button
                        type="submit"
                        disabled={creatingPlace}
                        className={`inline-flex items-center gap-1 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer ${MODAL_FOCUS_RING}`}
                      >
                        {creatingPlace ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                        ) : (
                          <Check className="w-3.5 h-3.5" aria-hidden="true" />
                        )}
                        <span>创建场所</span>
                      </button>
                    </div>
                  </form>
                )}

                {/* Existing Places & Rooms */}
                {managedPlaces.map((place) => {
                  const isEditingPlace = editingPlaceId === place.id;
                  const isEditingFloors = editingFloorsPlaceId === place.id;
                  const isAddingRoom = addingRoomPlaceId === place.id;
                  const coverBusy = uploadingAssetKey === `place_cover:${place.id}`;
                  const placeFloors = getSortedPlaceFloors(place.floors);
                  const hasMultiFloors = placeFloors.length >= 2;
                  const floorNameMap = new Map(placeFloors.map((f) => [f.id, f.name]));
                  const removedExistingFloor =
                    isEditingFloors &&
                    placeFloors.some((pf) => !floorDrafts.some((d) => d.id === pf.id));

                  return (
                    <div
                      key={place.id}
                      data-testid={`space-place-item-${place.id}`}
                      className="rounded-2xl bg-white border border-[#E8E0D5] overflow-hidden"
                    >
                      {/* Place Header */}
                      <div className="p-3.5 sm:p-4 bg-[#FAF7F2] border-b border-[#EFE8DC] space-y-2.5">
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="flex items-start gap-2.5 min-w-0 flex-1">
                            {place.cover_image_url ? (
                              <img
                                src={buildApiUrl(place.cover_image_url)}
                                alt={`${place.name}封面`}
                                loading="lazy"
                                decoding="async"
                                className="w-11 h-11 rounded-xl object-cover border border-[#E6DDD0] shrink-0"
                              />
                            ) : (
                              <div className="w-11 h-11 rounded-xl bg-white border border-[#E8E0D5] text-[#C86D4E] flex items-center justify-center shrink-0">
                                <MapPin className="w-4 h-4" aria-hidden="true" />
                              </div>
                            )}
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center gap-1.5 flex-wrap">
                                <h3 className="text-sm font-bold text-[#2C2520]">{place.name}</h3>
                                <span className="px-2 py-0.5 rounded-full bg-white border border-[#E6DDD0] text-[10px] font-medium text-[#6E6259]">
                                  {getPlaceCategoryLabel(place.category)}
                                </span>
                                <span className="text-[11px] text-[#8C7F74] tabular-nums">
                                  {placeFloors.length} 层 · {place.rooms.length} 间
                                </span>
                              </div>
                              <p className="text-[11px] text-[#6E6259] line-clamp-2 mt-0.5">
                                {place.description || '暂未填写场所环境描写'}
                              </p>
                            </div>
                          </div>

                          <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                            <button
                              type="button"
                              data-testid={`space-edit-place-btn-${place.id}`}
                              onClick={() => {
                                if (isEditingPlace) {
                                  setEditingPlaceId(null);
                                } else {
                                  setEditingPlaceId(place.id);
                                  setPlaceNameDraft(place.name);
                                  setPlaceDescDraft(place.description || '');
                                }
                              }}
                              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white hover:bg-[#FCEEE8] border border-[#E6DDD0] text-[11px] font-medium text-[#534A43] hover:text-[#B35B3D] cursor-pointer ${MODAL_FOCUS_RING}`}
                            >
                              <Edit3 className="w-3 h-3" aria-hidden="true" />
                              <span>{isEditingPlace ? '收起' : '编辑场所'}</span>
                            </button>

                            <button
                              type="button"
                              data-testid={`space-upload-place-cover-${place.id}`}
                              disabled={Boolean(uploadingAssetKey)}
                              onClick={() =>
                                triggerSpaceAssetUpload('place_cover', `${place.name}封面`, place.id)
                              }
                              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white hover:bg-[#EEF4F0] border border-[#E6DDD0] text-[11px] font-medium text-[#3F6B51] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                            >
                              {coverBusy ? (
                                <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                              ) : (
                                <ImagePlus className="w-3 h-3" aria-hidden="true" />
                              )}
                              <span>场所封面</span>
                            </button>

                            <button
                              type="button"
                              data-testid={`space-add-room-btn-${place.id}`}
                              onClick={() => {
                                if (isAddingRoom) {
                                  setAddingRoomPlaceId(null);
                                } else {
                                  setAddingRoomPlaceId(place.id);
                                  setNewRoomName('');
                                  setNewRoomDesc('');
                                  const preferredFloor =
                                    place.id === placeId &&
                                    placeFloors.some((f) => f.id === activeFloor.id)
                                      ? activeFloor.id
                                      : placeFloors[0].id;
                                  setNewRoomFloorId(preferredFloor);
                                }
                              }}
                              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#FCEEE8] hover:bg-[#F7DFD4] border border-[#F2D5C7] text-[11px] font-semibold text-[#B35B3D] cursor-pointer ${MODAL_FOCUS_RING}`}
                            >
                              <Plus className="w-3 h-3" aria-hidden="true" />
                              <span>加房间</span>
                            </button>
                          </div>
                        </div>

                        {/* Inline Edit Place Form */}
                        {isEditingPlace && (
                          <form
                            onSubmit={(e) => void handleSavePlaceMeta(e, place.id)}
                            className="rounded-xl bg-white border border-[#E6D6C7] p-3 space-y-2.5"
                          >
                            <div className="space-y-1">
                              <label
                                htmlFor={`edit-place-name-${place.id}`}
                                className="block text-[11px] font-semibold text-[#534A43]"
                              >
                                场所名称
                              </label>
                              <input
                                id={`edit-place-name-${place.id}`}
                                type="text"
                                required
                                maxLength={64}
                                value={placeNameDraft}
                                onChange={(e) => setPlaceNameDraft(e.target.value)}
                                onKeyDown={(e) => {
                                  if (isImeEnter(e)) e.preventDefault();
                                }}
                                className={`w-full px-2.5 py-1.5 rounded-lg bg-[#FAF7F2] border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                              />
                            </div>
                            <div className="space-y-1">
                              <label
                                htmlFor={`edit-place-desc-${place.id}`}
                                className="block text-[11px] font-semibold text-[#534A43]"
                              >
                                场所描述
                              </label>
                              <textarea
                                id={`edit-place-desc-${place.id}`}
                                rows={2}
                                value={placeDescDraft}
                                onChange={(e) => setPlaceDescDraft(e.target.value)}
                                className={`w-full px-2.5 py-1.5 rounded-lg bg-[#FAF7F2] border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                              />
                            </div>
                            <div className="flex justify-end gap-2">
                              <button
                                type="button"
                                onClick={() => setEditingPlaceId(null)}
                                className={`px-2.5 py-1 rounded-lg bg-[#FAF7F2] border border-[#E6DDD0] text-[11px] text-[#6E6259] cursor-pointer ${MODAL_FOCUS_RING}`}
                              >
                                取消
                              </button>
                              <button
                                type="submit"
                                disabled={savingPlaceMetaId === place.id}
                                className={`inline-flex items-center gap-1 px-3 py-1 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-[11px] font-semibold cursor-pointer ${MODAL_FOCUS_RING}`}
                              >
                                {savingPlaceMetaId === place.id ? (
                                  <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                ) : (
                                  <Check className="w-3 h-3" aria-hidden="true" />
                                )}
                                <span>保存场所</span>
                              </button>
                            </div>
                          </form>
                        )}

                        {/* Inline Create Room Form */}
                        {isAddingRoom && (
                          <form
                            onSubmit={(e) => void handleCreateRoom(e, place.id, placeFloors)}
                            className="rounded-xl bg-[#FFF9F5] border border-[#EBC5B3] p-3 space-y-2.5"
                          >
                            <div className="text-[11px] font-bold text-[#B35B3D]">
                              在「{place.name}」新增房间
                            </div>
                            <div className={`grid grid-cols-1 ${hasMultiFloors ? 'sm:grid-cols-2' : ''} gap-2.5`}>
                              <div className="space-y-1">
                                <label
                                  htmlFor={`new-room-name-${place.id}`}
                                  className="block text-[11px] font-semibold text-[#534A43]"
                                >
                                  房间名称 <span aria-hidden="true">*</span>
                                </label>
                                <input
                                  id={`new-room-name-${place.id}`}
                                  type="text"
                                  required
                                  maxLength={64}
                                  value={newRoomName}
                                  onChange={(e) => setNewRoomName(e.target.value)}
                                  onKeyDown={(e) => {
                                    if (isImeEnter(e)) e.preventDefault();
                                  }}
                                  placeholder="例如：阳光花房、露台小吧台"
                                  className={`w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                                />
                              </div>

                              {hasMultiFloors && (
                                <div className="space-y-1">
                                  <label
                                    htmlFor={`new-room-floor-${place.id}`}
                                    className="block text-[11px] font-semibold text-[#534A43]"
                                  >
                                    所属楼层
                                  </label>
                                  <select
                                    id={`new-room-floor-${place.id}`}
                                    data-testid={`space-new-room-floor-${place.id}`}
                                    value={
                                      placeFloors.some((f) => f.id === newRoomFloorId)
                                        ? newRoomFloorId
                                        : placeFloors[0].id
                                    }
                                    onChange={(e) => setNewRoomFloorId(e.target.value)}
                                    className={`w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6DDD0] text-base sm:text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                                  >
                                    {placeFloors.map((fl) => (
                                      <option key={fl.id} value={fl.id}>
                                        {fl.name}
                                      </option>
                                    ))}
                                  </select>
                                </div>
                              )}
                            </div>
                            <div className="space-y-1">
                              <label
                                htmlFor={`new-room-desc-${place.id}`}
                                className="block text-[11px] font-semibold text-[#534A43]"
                              >
                                房间描述（可选）
                              </label>
                              <textarea
                                id={`new-room-desc-${place.id}`}
                                rows={2}
                                value={newRoomDesc}
                                onChange={(e) => setNewRoomDesc(e.target.value)}
                                placeholder="描述室内陈设、光影与气氛…"
                                className={`w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                              />
                            </div>
                            <div className="flex justify-end gap-2">
                              <button
                                type="button"
                                onClick={() => setAddingRoomPlaceId(null)}
                                className={`px-2.5 py-1 rounded-lg bg-white border border-[#E6DDD0] text-[11px] text-[#6E6259] cursor-pointer ${MODAL_FOCUS_RING}`}
                              >
                                取消
                              </button>
                              <button
                                type="submit"
                                disabled={creatingRoom}
                                className={`inline-flex items-center gap-1 px-3 py-1 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-[11px] font-semibold cursor-pointer ${MODAL_FOCUS_RING}`}
                              >
                                {creatingRoom ? (
                                  <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                ) : (
                                  <Check className="w-3 h-3" aria-hidden="true" />
                                )}
                                <span>创建房间</span>
                              </button>
                            </div>
                          </form>
                        )}
                      </div>

                      {/* Compact Floors & Floorplan Management Section */}
                      <div
                        data-testid={`space-floors-section-${place.id}`}
                        className="px-3.5 sm:px-4 py-2.5 bg-[#FDFBF7] border-b border-[#EFE8DC] space-y-2"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="inline-flex items-center gap-1.5 text-[11px] font-bold text-[#534A43]">
                            <Layers className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                            <span>楼层与平面图</span>
                            <span className="font-normal text-[#8C7F74] tabular-nums">
                              ({placeFloors.length} 层)
                            </span>
                          </div>
                          <button
                            type="button"
                            data-testid={`space-edit-floors-btn-${place.id}`}
                            onClick={() => {
                              if (isEditingFloors) {
                                setEditingFloorsPlaceId(null);
                              } else {
                                handleOpenFloorEditor(place.id, placeFloors);
                              }
                            }}
                            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white hover:bg-[#FCEEE8] border border-[#E6DDD0] text-[11px] font-medium text-[#534A43] hover:text-[#B35B3D] cursor-pointer ${MODAL_FOCUS_RING}`}
                          >
                            <Edit3 className="w-3 h-3" aria-hidden="true" />
                            <span>{isEditingFloors ? '收起楼层编辑' : '管理楼层'}</span>
                          </button>
                        </div>

                        {isEditingFloors ? (
                          <form
                            onSubmit={(e) => void handleSavePlaceFloors(e, place)}
                            className="rounded-xl bg-white border border-[#E6D6C7] p-3 space-y-2.5"
                          >
                            <div className="space-y-1.5">
                              {floorDrafts.map((draft, idx) => (
                                <div key={draft.key} className="flex items-center gap-2 min-w-0">
                                  <span className="text-[11px] font-semibold text-[#8C7F74] tabular-nums w-6 shrink-0 text-right">
                                    #{idx + 1}
                                  </span>
                                  <input
                                    type="text"
                                    required
                                    maxLength={40}
                                    aria-label={`第 ${idx + 1} 层名称`}
                                    data-testid={`space-floor-name-input-${place.id}-${draft.id ?? idx}`}
                                    value={draft.name}
                                    onChange={(e) => {
                                      const val = e.target.value;
                                      setFloorDrafts((prev) =>
                                        prev.map((item) =>
                                          item.key === draft.key ? { ...item, name: val } : item,
                                        ),
                                      );
                                    }}
                                    onKeyDown={(e) => {
                                      if (isImeEnter(e)) e.preventDefault();
                                    }}
                                    placeholder="例如：一楼 · 公共区"
                                    className={`flex-1 min-w-0 px-2.5 py-1.5 rounded-lg bg-[#FAF7F2] border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                                  />
                                  <button
                                    type="button"
                                    data-testid={`space-delete-floor-btn-${place.id}-${draft.id ?? idx}`}
                                    disabled={floorDrafts.length <= 1}
                                    title={floorDrafts.length <= 1 ? '至少保留 1 个楼层' : `删除楼层「${draft.name}」`}
                                    aria-label={`删除楼层 ${draft.name || idx + 1}`}
                                    onClick={() =>
                                      setFloorDrafts((prev) =>
                                        prev.length <= 1
                                          ? prev
                                          : prev.filter((item) => item.key !== draft.key),
                                      )
                                    }
                                    className={`p-1.5 rounded-lg border border-[#E6DDD0] bg-white text-[#8C7F74] hover:border-[#F3C4C1] hover:bg-[#FDF0EF] hover:text-[#A63530] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer shrink-0 ${MODAL_FOCUS_RING}`}
                                  >
                                    <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                                  </button>
                                </div>
                              ))}
                            </div>

                            {removedExistingFloor && (
                              <p className="text-[11px] text-[#9E5B26] bg-[#FFF8EB] border border-[#F2DCBA] rounded-lg px-2.5 py-1.5">
                                提示：删除楼层后，原属该层的房间会自动迁移到保留的首个楼层，不会丢失。
                              </p>
                            )}

                            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                              <button
                                type="button"
                                data-testid={`space-add-floor-btn-${place.id}`}
                                onClick={handleAddFloorDraft}
                                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E6DDD0] text-[11px] font-medium text-[#534A43] hover:text-[#B35B3D] cursor-pointer ${MODAL_FOCUS_RING}`}
                              >
                                <Plus className="w-3 h-3" aria-hidden="true" />
                                <span>新增楼层</span>
                              </button>

                              <div className="flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => setEditingFloorsPlaceId(null)}
                                  className={`px-2.5 py-1 rounded-lg bg-[#FAF7F2] border border-[#E6DDD0] text-[11px] text-[#6E6259] cursor-pointer ${MODAL_FOCUS_RING}`}
                                >
                                  取消
                                </button>
                                <button
                                  type="submit"
                                  data-testid={`space-save-floors-btn-${place.id}`}
                                  disabled={savingFloorsPlaceId === place.id}
                                  className={`inline-flex items-center gap-1 px-3 py-1 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-[11px] font-semibold cursor-pointer ${MODAL_FOCUS_RING}`}
                                >
                                  {savingFloorsPlaceId === place.id ? (
                                    <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                  ) : (
                                    <Check className="w-3 h-3" aria-hidden="true" />
                                  )}
                                  <span>保存楼层</span>
                                </button>
                              </div>
                            </div>
                          </form>
                        ) : (
                          <div className="space-y-1.5">
                            {placeFloors.map((floor) => {
                              const uploadKey = `place_floorplan:${place.id}:${floor.id}`;
                              const anyBusy = Boolean(uploadingAssetKey) || Boolean(floorplanBusyKey);
                              const floorLabel = `${place.name} · ${floor.name}`;

                              return (
                                <div
                                  key={floor.id}
                                  data-testid={`space-floor-row-${place.id}-${floor.id}`}
                                  className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-white border border-[#EFE8DC] px-2.5 py-1.5"
                                >
                                  <div className="flex items-center gap-2 min-w-0 flex-1">
                                    {floor.bg_mode !== 'svg' && floor.image_url ? (
                                      <img
                                        src={buildApiUrl(floor.image_url)}
                                        alt={`${floorLabel} 平面图预览`}
                                        loading="lazy"
                                        decoding="async"
                                        className="w-10 h-6 rounded-md object-cover border border-[#E6DDD0] shrink-0"
                                      />
                                    ) : (
                                      <div className="w-10 h-6 rounded-md bg-[#F7F1E4] border border-[#E6DDD0] text-[#9C8B7A] flex items-center justify-center shrink-0">
                                        <Layers className="w-3.5 h-3.5" aria-hidden="true" />
                                      </div>
                                    )}
                                    <div className="min-w-0 flex items-center gap-1.5 flex-wrap">
                                      <span className="text-xs font-semibold text-[#2C2520] truncate">
                                        {floor.name}
                                      </span>
                                      <span className="px-1.5 py-0.5 rounded-full bg-[#FAF7F2] border border-[#EFE8DC] text-[10px] text-[#7A6E64] shrink-0">
                                        {FLOORPLAN_BG_MODE_LABELS[floor.bg_mode]}
                                      </span>
                                    </div>
                                  </div>

                                  <div className="flex flex-wrap items-center gap-1 shrink-0">
                                    <button
                                      type="button"
                                      data-testid={`space-upload-floorplan-${place.id}-${floor.id}`}
                                      disabled={anyBusy}
                                      onClick={() =>
                                        triggerSpaceAssetUpload(
                                          'place_floorplan',
                                          `${floorLabel} 平面图`,
                                          place.id,
                                          floor.id,
                                        )
                                      }
                                      className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#FAF7F2] hover:bg-[#EEF4F0] border border-[#E6DDD0] text-[10.5px] font-medium text-[#3F6B51] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                                    >
                                      {uploadingAssetKey === uploadKey ? (
                                        <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                      ) : (
                                        <ImagePlus className="w-3 h-3" aria-hidden="true" />
                                      )}
                                      <span>上传平面图</span>
                                    </button>

                                    {floor.has_custom && (
                                      <button
                                        type="button"
                                        data-testid={`space-delete-custom-floorplan-${place.id}-${floor.id}`}
                                        disabled={anyBusy}
                                        onClick={() =>
                                          openBgDestructiveConfirm({
                                            kind: 'floorplan-delete-custom',
                                            placeId: place.id,
                                            floorId: floor.id,
                                            floorLabel,
                                          })
                                        }
                                        className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-[10.5px] font-medium text-[#A63530] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                                      >
                                        {floorplanBusyKey === `${place.id}:${floor.id}:delete-custom` ? (
                                          <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                        ) : (
                                          <Trash2 className="w-3 h-3" aria-hidden="true" />
                                        )}
                                        <span>删除自定义</span>
                                      </button>
                                    )}

                                    {((floor.bg_mode === 'svg' &&
                                      (floor.has_custom || floor.has_preset)) ||
                                      (floor.bg_mode === 'custom' && floor.has_preset)) && (
                                        <button
                                          type="button"
                                          data-testid={`space-restore-floorplan-${place.id}-${floor.id}`}
                                          disabled={anyBusy}
                                          onClick={() => {
                                            if (floor.bg_mode === 'svg') {
                                              // Lossless: the custom floorplan (if any) stays on disk.
                                              void handleRestorePresetFloorplan(
                                                place.id,
                                                floor.id,
                                                floorLabel,
                                              );
                                              return;
                                            }
                                            // bgMode === 'custom': physically deletes the custom file.
                                            openBgDestructiveConfirm({
                                              kind: 'floorplan-restore-preset',
                                              placeId: place.id,
                                              floorId: floor.id,
                                              floorLabel,
                                            });
                                          }}
                                          className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#FCEEE8] hover:bg-[#F7DFD4] border border-[#F2D5C7] text-[10.5px] font-semibold text-[#B35B3D] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                                        >
                                          {floorplanBusyKey === `${place.id}:${floor.id}:restore` ? (
                                            <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                          ) : (
                                            <RotateCcw className="w-3 h-3" aria-hidden="true" />
                                          )}
                                          <span>
                                            {floor.bg_mode === 'svg'
                                              ? floor.has_custom
                                                ? '恢复自定义'
                                                : '恢复水彩'
                                              : '恢复默认水彩'}
                                          </span>
                                        </button>
                                      )}

                                    {floor.bg_mode !== 'svg' && (
                                      <button
                                        type="button"
                                        data-testid={`space-clear-floorplan-${place.id}-${floor.id}`}
                                        disabled={anyBusy}
                                        onClick={() =>
                                          void handleClearFloorplan(place.id, floor.id, floorLabel)
                                        }
                                        className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white hover:bg-[#FAF7F2] border border-[#E6DDD0] text-[10.5px] font-medium text-[#6E6259] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                                      >
                                        {floorplanBusyKey === `${place.id}:${floor.id}:clear` ? (
                                          <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                        ) : (
                                          <Layers className="w-3 h-3" aria-hidden="true" />
                                        )}
                                        <span>切简图</span>
                                      </button>
                                    )}
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>

                      {/* Rooms inside Place */}
                      <ul className="divide-y divide-[#F2ECE3]">
                        {place.rooms.length === 0 ? (
                          <li className="px-4 py-3 text-xs text-[#8C7F74]">
                            该场所还没有房间，点右上角「加房间」即可添加。
                          </li>
                        ) : (
                          place.rooms.map((room) => {
                            const isEditingRoom = editingRoomId === room.id;
                            const roomBgBusy = uploadingAssetKey === `room_bg:${room.id}`;
                            const roomFloorLabel = hasMultiFloors
                              ? ((room.floor_id ? floorNameMap.get(room.floor_id) : undefined) ??
                                placeFloors[0].name)
                              : null;

                            return (
                              <li key={room.id} className="px-3.5 sm:px-4 py-2.5 space-y-2.5">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex items-center gap-2.5 min-w-0 flex-1">
                                    {room.bg_image_url ? (
                                      <img
                                        src={buildApiUrl(room.bg_image_url)}
                                        alt={`${room.name}氛围图`}
                                        loading="lazy"
                                        decoding="async"
                                        className="w-10 h-10 rounded-lg object-cover border border-[#E6DDD0] shrink-0"
                                      />
                                    ) : (
                                      <div className="w-10 h-10 rounded-lg bg-[#FAF7F2] border border-[#EFE8DC] text-[#A49587] flex items-center justify-center shrink-0">
                                        <Layers className="w-4 h-4" aria-hidden="true" />
                                      </div>
                                    )}
                                    <div className="min-w-0 flex-1">
                                      <div className="flex items-center gap-1.5 flex-wrap">
                                        <span className="text-xs sm:text-[13px] font-semibold text-[#2C2520] truncate">
                                          {room.name}
                                        </span>
                                        {roomFloorLabel && (
                                          <span className="px-1.5 py-0.5 rounded-full bg-[#FAF7F2] border border-[#EFE8DC] text-[10px] font-medium text-[#7A6E64] shrink-0">
                                            {roomFloorLabel}
                                          </span>
                                        )}
                                      </div>
                                      <div className="text-[11px] text-[#7A6E64] truncate">
                                        {room.description || '未填写房间描述'}
                                      </div>
                                    </div>
                                  </div>

                                  <div className="flex items-center gap-1.5 shrink-0">
                                    <button
                                      type="button"
                                      data-testid={`space-edit-room-btn-${room.id}`}
                                      onClick={() => {
                                        if (isEditingRoom) {
                                          setEditingRoomId(null);
                                        } else {
                                          setEditingRoomId(room.id);
                                          setRoomNameDraft(room.name);
                                          setRoomDescDraft(room.description || '');
                                          const currentFloor =
                                            room.floor_id &&
                                            placeFloors.some((f) => f.id === room.floor_id)
                                              ? room.floor_id
                                              : placeFloors[0].id;
                                          setRoomFloorDraft(currentFloor);
                                        }
                                      }}
                                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E6DDD0] text-[11px] font-medium text-[#534A43] hover:text-[#B35B3D] cursor-pointer ${MODAL_FOCUS_RING}`}
                                    >
                                      <Edit3 className="w-3 h-3" aria-hidden="true" />
                                      <span>{isEditingRoom ? '收起' : '改名 / 描述'}</span>
                                    </button>

                                    <button
                                      type="button"
                                      data-testid={`space-upload-room-bg-${room.id}`}
                                      disabled={Boolean(uploadingAssetKey)}
                                      onClick={() =>
                                        triggerSpaceAssetUpload('room_bg', `${room.name}氛围图`, room.id)
                                      }
                                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#FAF7F2] hover:bg-[#EEF4F0] border border-[#E6DDD0] text-[11px] font-medium text-[#3F6B51] cursor-pointer disabled:opacity-55 ${MODAL_FOCUS_RING}`}
                                    >
                                      {roomBgBusy ? (
                                        <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                      ) : (
                                        <ImagePlus className="w-3 h-3" aria-hidden="true" />
                                      )}
                                      <span>氛围图</span>
                                    </button>
                                  </div>
                                </div>

                                {isEditingRoom && (
                                  <form
                                    onSubmit={(e) => void handleSaveRoomMeta(e, room.id, placeFloors)}
                                    className="rounded-xl bg-[#FAF7F2] border border-[#E6D6C7] p-3 space-y-2.5"
                                  >
                                    <div className={`grid grid-cols-1 ${hasMultiFloors ? 'sm:grid-cols-2' : ''} gap-2.5`}>
                                      <div className="space-y-1">
                                        <label
                                          htmlFor={`edit-room-name-${room.id}`}
                                          className="block text-[11px] font-semibold text-[#534A43]"
                                        >
                                          房间名称
                                        </label>
                                        <input
                                          id={`edit-room-name-${room.id}`}
                                          data-testid={`space-edit-room-name-${room.id}`}
                                          type="text"
                                          required
                                          maxLength={64}
                                          value={roomNameDraft}
                                          onChange={(e) => setRoomNameDraft(e.target.value)}
                                          onKeyDown={(e) => {
                                            if (isImeEnter(e)) e.preventDefault();
                                          }}
                                          placeholder="例如：阳光卧室"
                                          className={`w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                                        />
                                      </div>

                                      {hasMultiFloors && (
                                        <div className="space-y-1">
                                          <label
                                            htmlFor={`edit-room-floor-${room.id}`}
                                            className="block text-[11px] font-semibold text-[#534A43]"
                                          >
                                            所属楼层
                                          </label>
                                          <select
                                            id={`edit-room-floor-${room.id}`}
                                            data-testid={`space-edit-room-floor-${room.id}`}
                                            value={
                                              placeFloors.some((f) => f.id === roomFloorDraft)
                                                ? roomFloorDraft
                                                : placeFloors[0].id
                                            }
                                            onChange={(e) => setRoomFloorDraft(e.target.value)}
                                            className={`w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6DDD0] text-base sm:text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                                          >
                                            {placeFloors.map((fl) => (
                                              <option key={fl.id} value={fl.id}>
                                                {fl.name}
                                              </option>
                                            ))}
                                          </select>
                                        </div>
                                      )}
                                    </div>
                                    <div className="space-y-1">
                                      <label
                                        htmlFor={`edit-room-desc-${room.id}`}
                                        className="block text-[11px] font-semibold text-[#534A43]"
                                      >
                                        房间描述
                                      </label>
                                      <textarea
                                        id={`edit-room-desc-${room.id}`}
                                        data-testid={`space-edit-room-desc-${room.id}`}
                                        rows={2}
                                        value={roomDescDraft}
                                        onChange={(e) => setRoomDescDraft(e.target.value)}
                                        className={`w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6DDD0] text-xs text-[#2C2520] ${MODAL_FOCUS_RING}`}
                                      />
                                    </div>
                                    <div className="flex justify-end gap-2">
                                      <button
                                        type="button"
                                        onClick={() => setEditingRoomId(null)}
                                        className={`px-2.5 py-1 rounded-lg bg-white border border-[#E6DDD0] text-[11px] text-[#6E6259] cursor-pointer ${MODAL_FOCUS_RING}`}
                                      >
                                        取消
                                      </button>
                                      <button
                                        type="submit"
                                        data-testid={`space-save-room-btn-${room.id}`}
                                        disabled={savingRoomId === room.id}
                                        className={`inline-flex items-center gap-1 px-3 py-1 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-[11px] font-semibold cursor-pointer ${MODAL_FOCUS_RING}`}
                                      >
                                        {savingRoomId === room.id ? (
                                          <Loader2 className="w-3 h-3 animate-spin" aria-hidden="true" />
                                        ) : (
                                          <Check className="w-3 h-3" aria-hidden="true" />
                                        )}
                                        <span>保存房间</span>
                                      </button>
                                    </div>
                                  </form>
                                )}
                              </li>
                            );
                          })
                        )}
                      </ul>
                    </div>
                  );
                })}
              </section>
            </div>
          </>
        )}
      </dialog>

      {/* Destructive map-background confirmation (never window.confirm) */}
      <dialog
        ref={bgConfirmDialogRef}
        data-testid="map-bg-destructive-confirm-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={bgConfirmTitleId}
        aria-describedby={bgConfirmDescId}
        onCancel={(e) => {
          e.preventDefault();
          if (!bgConfirmBusy) setBgConfirm(null);
        }}
        {...({ closedby: bgConfirmBusy ? 'none' : 'any' } as Record<string, string>)}
        className="tide-confirm-dialog"
      >
        {bgConfirm && (
          <div className="p-5 sm:p-6 space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-start gap-3 min-w-0">
                <div className="w-9 h-9 rounded-2xl flex items-center justify-center shrink-0 border bg-[#FDF0EF] border-[#F3C4C1] text-[#A63530]">
                  <Trash2 className="w-4 h-4" aria-hidden="true" />
                </div>
                <div className="min-w-0 space-y-1">
                  <h2 id={bgConfirmTitleId} className="text-sm sm:text-base font-bold text-[#2C2520] break-words">
                    {MAP_BG_CONFIRM_COPY[bgConfirm.kind].title}
                  </h2>
                  <p id={bgConfirmDescId} className="text-xs text-[#5C5148] leading-relaxed break-words">
                    {MAP_BG_CONFIRM_COPY[bgConfirm.kind].description}
                  </p>
                  <p className="text-[11px] text-[#8C7F74] break-words">
                    所属世界：{bgConfirm.worldName}
                  </p>
                </div>
              </div>
              <button
                type="button"
                disabled={bgConfirmBusy}
                onClick={() => setBgConfirm(null)}
                aria-label="关闭确认框"
                className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1.5 rounded-lg text-[#8C7F74] hover:bg-[#F4EFE6] hover:text-[#2C2520] disabled:opacity-50 shrink-0 cursor-pointer ${MODAL_FOCUS_RING}`}
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>
            <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
              <button
                type="button"
                data-testid="map-bg-confirm-cancel-btn"
                autoFocus
                disabled={bgConfirmBusy}
                onClick={() => setBgConfirm(null)}
                className={`px-3.5 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-xs font-medium text-[#534A43] disabled:opacity-50 transition-colors cursor-pointer ${MODAL_FOCUS_RING}`}
              >
                取消
              </button>
              <button
                type="button"
                data-testid="map-bg-confirm-proceed-btn"
                disabled={bgConfirmBusy}
                onClick={() => void runBgDestructiveConfirm(bgConfirm)}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-white text-xs font-semibold shadow-xs disabled:opacity-60 transition-colors cursor-pointer bg-[#A63530] hover:bg-[#8E2A26] ${MODAL_FOCUS_RING}`}
              >
                {bgConfirmBusy && <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />}
                <span>{MAP_BG_CONFIRM_COPY[bgConfirm.kind].confirmLabel}</span>
              </button>
            </div>
          </div>
        )}
      </dialog>
    </div>
  );
}
