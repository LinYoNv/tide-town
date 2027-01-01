import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import {
  ArrowDown,
  ArrowUp,
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Eye,
  FileArchive,
  Globe2,
  Home,
  Image as ImageIcon,
  Layers,
  Loader2,
  MapPin,
  Move,
  Palette,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  Sparkles,
  Trash2,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import { api, buildApiUrl, getApiBase } from '../../lib/api';
import { imageGenApi } from '../../lib/imageGenApi';
import type {
  FloorItemInput,
  MapAssetRole,
  PlaceFloor,
  Room,
  RoomRole,
  TownPlace,
  WorldAssetJob,
  WorldDetail,
  WorldSummary,
  WorldThemeKey,
} from '../../lib/types';
import { normalizeWorldAssetJob, worldApi } from '../../lib/worldApi';
import {
  RECOMMENDED_WORLD_PROMPT_CHARS,
  buildExternalAgentPromptTemplate,
  clampMapCoord,
  isImageGenConfigReady,
  sanitizeWorldSlug,
} from '../../lib/worldPackHelpers';
import {
  PLACE_CATEGORY_OPTIONS,
  ROOM_ROLE_OPTIONS,
  WORLD_THEMES,
  WORLD_THEME_MAP,
  getPlaceCategoryLabel,
  getRoomRoleMeta,
  resolveWorldThemeKey,
} from '../../lib/worldThemes';
import { townWs } from '../../lib/ws';
import { useAppStore } from '../../stores/appStore';
import { ConfirmDialog } from '../ConfirmDialog';
import { ImageLightbox } from '../ImageLightbox';
import { LocalWeatherCard } from './LocalWeatherCard';
import { WorldWizardDialog } from './WorldWizardDialog';

export interface WorldSettingsPanelProps {
  autoOpenWizard?: boolean;
  onAutoOpenWizardConsumed?: () => void;
  onGoToImageGenTab?: () => void;
}

type ConfirmAction =
  | { kind: 'activate-world'; world: WorldSummary }
  | { kind: 'delete-world'; world: WorldSummary }
  | { kind: 'delete-place'; place: TownPlace }
  | { kind: 'delete-room'; place: TownPlace; room: Room };

/**
 * Pending destructive background / floorplan cleanup. Every variant physically deletes
 * custom or AI generated image files, so it is always guarded by `world-bg-destructive-confirm-dialog`.
 */
interface DestroyAssetConfirm {
  kind: 'clear-town-bg' | 'restore-town-bg' | 'clear-floorplan' | 'restore-floorplan';
  role: MapAssetRole;
  label: string;
  /** Frozen target world: the panel may have switched worlds before the user confirms. */
  worldId: string;
  worldName: string;
  targetId?: string;
  floorId?: string;
}

const DESTROY_ASSET_CONFIRM_COPY: Record<
  DestroyAssetConfirm['kind'],
  { title: string; description: string; confirmLabel: string }
> = {
  'clear-town-bg': {
    title: '清除自定义全景底图？',
    description:
      '清除将永久删除当前自定义/AI 生成的全景底图文件（日间与夜间），此操作无法撤销；清除后地图切回动态通用简图。',
    confirmLabel: '永久删除底图文件',
  },
  'restore-town-bg': {
    title: '恢复内置水彩总览底图？',
    description:
      '恢复内置水彩预设将永久删除当前自定义/AI 生成的全景底图文件（日间与夜间），此操作无法撤销。',
    confirmLabel: '删除并恢复预设',
  },
  'clear-floorplan': {
    title: '清除自定义楼层平面图？',
    description:
      '清除将永久删除该楼层当前自定义/AI 生成的平面图文件，此操作无法撤销；清除后该层回到动态平面简图 SVG。',
    confirmLabel: '永久删除平面图文件',
  },
  'restore-floorplan': {
    title: '恢复内置水彩楼层平面图？',
    description:
      '恢复内置水彩预设将永久删除该楼层当前自定义/AI 生成的平面图文件，此操作无法撤销。',
    confirmLabel: '删除并恢复预设',
  },
};

interface PlaceEditDraft {
  name: string;
  category: string;
  description: string;
  icon: string;
  map_x: number;
  map_y: number;
  cover_prompt: string;
  enabled: boolean;
}

interface FloorEditDraft {
  id: string;
  name: string;
  floorplan_prompt: string;
  image_url?: string | null;
  has_preset?: boolean;
  bg_mode?: string;
}

interface RoomEditDraft {
  name: string;
  floor_id: string;
  room_role: RoomRole;
  auto_schedule_excluded: boolean;
  room_x: number;
  room_y: number;
  description: string;
  bg_prompt: string;
  icon: string;
  enabled: boolean;
}

interface AssetUploadTarget {
  role: MapAssetRole;
  targetId?: string;
  floorId?: string;
  label: string;
}

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_CLS =
  'w-full min-h-[44px] px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';
const TEXTAREA_CLS =
  'w-full px-3 py-2.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] placeholder:text-[#9C8F84] leading-relaxed resize-y focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';

function isJobRunning(job: WorldAssetJob | null): boolean {
  return Boolean(job && (job.status === 'pending' || job.status === 'running'));
}

function buildPlaceDraft(place: TownPlace): PlaceEditDraft {
  return {
    name: place.name,
    category: place.category || 'public',
    description: place.description ?? '',
    icon: place.icon ?? '',
    map_x: clampMapCoord(place.map_x, 0, 100, 50),
    map_y: clampMapCoord(place.map_y, 0, 100, 50),
    cover_prompt: place.cover_prompt ?? '',
    enabled: place.enabled !== false,
  };
}

function buildFloorDrafts(place: TownPlace): FloorEditDraft[] {
  const src: PlaceFloor[] =
    Array.isArray(place.floors) && place.floors.length > 0
      ? place.floors
      : [{ id: '1f', name: '一楼', sort_order: 1, image_url: null, has_preset: false, bg_mode: 'svg' }];
  return src.map((fl) => ({
    id: fl.id,
    name: fl.name,
    floorplan_prompt: fl.floorplan_prompt ?? '',
    image_url: fl.image_url,
    has_preset: fl.has_preset,
    bg_mode: fl.bg_mode,
  }));
}

function buildRoomDraft(room: Room, defaultFloorId: string): RoomEditDraft {
  const role = (room.room_role ?? 'general') as RoomRole;
  return {
    name: room.name,
    floor_id: room.floor_id || defaultFloorId,
    room_role: role,
    auto_schedule_excluded: role === 'private_excluded' ? true : Boolean(room.auto_schedule_excluded),
    room_x: clampMapCoord(room.room_x, 0, 100, 50),
    room_y: clampMapCoord(room.room_y, 0, 100, 50),
    description: room.description ?? '',
    bg_prompt: room.bg_prompt ?? '',
    icon: room.icon ?? '',
    enabled: room.enabled !== false,
  };
}

export function WorldSettingsPanel({
  autoOpenWizard = false,
  onAutoOpenWizardConsumed,
  onGoToImageGenTab,
}: WorldSettingsPanelProps) {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const loadWorldsStore = useAppStore((s) => s.loadWorlds);
  const setActiveWorldStore = useAppStore((s) => s.setActiveWorld);
  const loadBootstrap = useAppStore((s) => s.loadBootstrap);
  const refreshWorldStore = useAppStore((s) => s.refreshWorld);

  const idPrefix = useId();
  const destroyAssetTitleId = useId();
  const destroyAssetDescId = useId();
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const assetFileInputRef = useRef<HTMLInputElement | null>(null);
  const pendingUploadTargetRef = useRef<AssetUploadTarget | null>(null);
  const detailReqSeqRef = useRef(0);

  // Top-level dialogs & drawers
  const [wizardOpen, setWizardOpen] = useState(false);
  const [agentGuideOpen, setAgentGuideOpen] = useState(false);
  const [confirmAction, setConfirmAction] = useState<ConfirmAction | null>(null);
  const [confirmBusy, setConfirmBusy] = useState(false);
  const [destroyAssetConfirm, setDestroyAssetConfirm] = useState<DestroyAssetConfirm | null>(null);
  const [destroyAssetBusy, setDestroyAssetBusy] = useState(false);
  const destroyAssetDialogRef = useRef<HTMLDialogElement | null>(null);
  const [lightbox, setLightbox] = useState<{ src: string; alt: string; caption?: string } | null>(null);

  // Section A: Worlds list
  const [worlds, setWorlds] = useState<WorldSummary[]>([]);
  const [activeWorldId, setActiveWorldId] = useState<string>('tide_town');
  const [selectedWorldId, setSelectedWorldId] = useState<string>('');
  const selectedWorldIdRef = useRef<string>(selectedWorldId);
  selectedWorldIdRef.current = selectedWorldId;
  const [loadingWorlds, setLoadingWorlds] = useState(true);
  const [exportingKey, setExportingKey] = useState<string | null>(null);

  // Section B: Selected world full detail & metadata form
  const [selectedWorld, setSelectedWorld] = useState<WorldDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [metaName, setMetaName] = useState('');
  const [metaBadge, setMetaBadge] = useState('');
  const [metaSubtitle, setMetaSubtitle] = useState('');
  const [metaThemeKey, setMetaThemeKey] = useState<WorldThemeKey>('warm_paper');
  const [metaWorldPrompt, setMetaWorldPrompt] = useState('');
  const [metaVisualStyle, setMetaVisualStyle] = useState('');
  const [metaNegativePrompt, setMetaNegativePrompt] = useState('');
  const [metaHomePlaceId, setMetaHomePlaceId] = useState<string>('');
  const [metaSpawnRoomId, setMetaSpawnRoomId] = useState<string>('');
  const [metaUserBedroomId, setMetaUserBedroomId] = useState<string>('');
  const [savingMeta, setSavingMeta] = useState(false);

  // Overview prompts
  const [dayPromptDraft, setDayPromptDraft] = useState('');
  const [nightPromptDraft, setNightPromptDraft] = useState('');
  const [savingOverviewPrompts, setSavingOverviewPrompts] = useState(false);

  // Section C: Place / Floor / Room visual editor & drag canvas
  const [selectedPlaceId, setSelectedPlaceId] = useState<string>('');
  const [selectedFloorId, setSelectedFloorId] = useState<string>('1f');
  const [canvasMode, setCanvasMode] = useState<'L1' | 'L2'>('L1');
  const [draggingPin, setDraggingPin] = useState<{
    kind: 'place' | 'room';
    id: string;
    x: number;
    y: number;
  } | null>(null);

  // Add place inline form
  const [addPlaceOpen, setAddPlaceOpen] = useState(false);
  const [newPlaceName, setNewPlaceName] = useState('');
  const [newPlaceCategory, setNewPlaceCategory] = useState('public');
  const [newPlaceDesc, setNewPlaceDesc] = useState('');
  const [creatingPlace, setCreatingPlace] = useState(false);

  // Edit selected place & floors
  const [placeDraft, setPlaceDraft] = useState<PlaceEditDraft | null>(null);
  const [savingPlace, setSavingPlace] = useState(false);
  const [floorDrafts, setFloorDrafts] = useState<FloorEditDraft[]>([]);
  const [newFloorId, setNewFloorId] = useState('');
  const [newFloorName, setNewFloorName] = useState('');
  const [savingFloors, setSavingFloors] = useState(false);

  // Add room inline form
  const [addRoomOpen, setAddRoomOpen] = useState(false);
  const [newRoomName, setNewRoomName] = useState('');
  const [newRoomFloorId, setNewRoomFloorId] = useState('1f');
  const [newRoomRole, setNewRoomRole] = useState<RoomRole>('general');
  const [newRoomExcluded, setNewRoomExcluded] = useState(false);
  const [newRoomDesc, setNewRoomDesc] = useState('');
  const [creatingRoom, setCreatingRoom] = useState(false);

  // Edit rooms drafts keyed by room.id
  const [roomDrafts, setRoomDrafts] = useState<Record<string, RoomEditDraft>>({});
  const [savingRoomId, setSavingRoomId] = useState<string | null>(null);
  const [roomFilterFloorId, setRoomFilterFloorId] = useState<string>('all');

  // Asset studio & batch image generation
  const [imageGenChecked, setImageGenChecked] = useState(false);
  const [imageGenReady, setImageGenReady] = useState(false);
  const [batchIncludeOverview, setBatchIncludeOverview] = useState(true);
  const [batchIncludeFloorplans, setBatchIncludeFloorplans] = useState(true);
  const [batchIncludeRooms, setBatchIncludeRooms] = useState(true);
  const [batchOverwrite, setBatchOverwrite] = useState(false);
  const [startingBatch, setStartingBatch] = useState(false);
  const [cancellingBatch, setCancellingBatch] = useState(false);
  const [assetJob, setAssetJob] = useState<WorldAssetJob | null>(null);
  const [busyAssetKey, setBusyAssetKey] = useState<string | null>(null);
  const assetStudioRef = useRef<HTMLElement | null>(null);

  // Handle autoOpenWizard query trigger (/settings?tab=world&wizard=1)
  useEffect(() => {
    if (autoOpenWizard) {
      setWizardOpen(true);
      onAutoOpenWizardConsumed?.();
    }
  }, [autoOpenWizard, onAutoOpenWizardConsumed]);

  const resolvedApiOrigin = useMemo(() => {
    const base = getApiBase();
    if (base) return base;
    if (typeof window !== 'undefined' && window.location?.origin) {
      return window.location.origin;
    }
    return 'http://127.0.0.1:8410';
  }, []);

  const schemaEndpointUrl = `${resolvedApiOrigin}/api/worlds/schema`;
  const externalAgentPrompt = useMemo(
    () => buildExternalAgentPromptTemplate(resolvedApiOrigin),
    [resolvedApiOrigin],
  );

  // Sync detail form fields from loaded WorldDetail
  const hydrateWorldDetail = useCallback((detail: WorldDetail) => {
    setSelectedWorld(detail);
    setMetaName(detail.name);
    setMetaBadge(detail.badge_char ?? '');
    setMetaSubtitle(detail.subtitle ?? '');
    setMetaThemeKey(resolveWorldThemeKey(detail.theme_key));
    setMetaWorldPrompt(detail.world_prompt ?? '');
    setMetaVisualStyle(detail.visual_style_prompt ?? '');
    setMetaNegativePrompt(detail.map_negative_prompt ?? '');
    setMetaHomePlaceId(detail.home_place_id ?? '');
    setMetaSpawnRoomId(detail.default_spawn_room_id ?? '');
    setMetaUserBedroomId(detail.user_bedroom_room_id ?? '');
    setDayPromptDraft(detail.map_config?.day_prompt ?? '');
    setNightPromptDraft(detail.map_config?.night_prompt ?? '');

    setSelectedPlaceId((prev) => {
      if (prev && detail.places.some((p) => p.id === prev)) return prev;
      return detail.home_place_id && detail.places.some((p) => p.id === detail.home_place_id)
        ? detail.home_place_id
        : (detail.places[0]?.id ?? '');
    });
  }, []);

  const fetchWorldDetail = useCallback(
    async (worldId: string) => {
      if (!worldId) return;
      const reqSeq = ++detailReqSeqRef.current;
      setLoadingDetail(true);
      try {
        const [detail, latestJob] = await Promise.all([
          worldApi.getWorld(worldId),
          worldApi.getLatestAssetJob(worldId).catch(() => null),
        ]);
        if (reqSeq !== detailReqSeqRef.current) return;
        hydrateWorldDetail(detail);
        setAssetJob(latestJob);
      } catch (err) {
        if (reqSeq !== detailReqSeqRef.current) return;
        pushApiError(err, '加载世界详情失败');
      } finally {
        if (reqSeq === detailReqSeqRef.current) {
          setLoadingDetail(false);
        }
      }
    },
    [hydrateWorldDetail, pushApiError],
  );

  const fetchWorldList = useCallback(
    async (preferredSelectId?: string) => {
      setLoadingWorlds(true);
      try {
        const res = await worldApi.listWorlds();
        setWorlds(res.worlds);
        setActiveWorldId(res.active_world_id);
        setSelectedWorldId((prev) => {
          if (preferredSelectId && res.worlds.some((w) => w.id === preferredSelectId)) {
            return preferredSelectId;
          }
          if (prev && res.worlds.some((w) => w.id === prev)) return prev;
          return res.active_world_id || res.worlds[0]?.id || 'tide_town';
        });
        void loadWorldsStore();
      } catch (err) {
        pushApiError(err, '加载世界列表失败');
      } finally {
        setLoadingWorlds(false);
      }
    },
    [loadWorldsStore, pushApiError],
  );

  // Initial load: worlds list + imageGen readiness
  useEffect(() => {
    void fetchWorldList();
    let mounted = true;
    void imageGenApi
      .getConfig()
      .then((cfg) => {
        if (!mounted) return;
        setImageGenReady(isImageGenConfigReady(cfg));
        setImageGenChecked(true);
      })
      .catch(() => {
        if (!mounted) return;
        setImageGenReady(false);
        setImageGenChecked(true);
      });
    return () => {
      mounted = false;
    };
  }, [fetchWorldList]);

  // Reload detail when selectedWorldId changes
  useEffect(() => {
    if (!selectedWorldId) return;
    void fetchWorldDetail(selectedWorldId);
  }, [selectedWorldId, fetchWorldDetail]);

  const currentPlace = useMemo(
    () => selectedWorld?.places.find((p) => p.id === selectedPlaceId) ?? selectedWorld?.places[0] ?? null,
    [selectedWorld, selectedPlaceId],
  );

  // Hydrate place/floors/rooms drafts when currentPlace changes
  useEffect(() => {
    if (!currentPlace) {
      setPlaceDraft(null);
      setFloorDrafts([]);
      setRoomDrafts({});
      return;
    }
    setPlaceDraft(buildPlaceDraft(currentPlace));
    const floors = buildFloorDrafts(currentPlace);
    setFloorDrafts(floors);
    const defaultFid = floors[0]?.id ?? '1f';
    setSelectedFloorId((prev) => (floors.some((f) => f.id === prev) ? prev : defaultFid));
    setNewRoomFloorId((prev) => (floors.some((f) => f.id === prev) ? prev : defaultFid));
    setRoomFilterFloorId((prev) =>
      prev === 'all' || floors.some((f) => f.id === prev) ? prev : 'all',
    );
    const nextRoomDrafts: Record<string, RoomEditDraft> = {};
    for (const rm of currentPlace.rooms) {
      nextRoomDrafts[rm.id] = buildRoomDraft(rm, defaultFid);
    }
    setRoomDrafts(nextRoomDrafts);
  }, [currentPlace]);

  // Subscribe to WS world.asset_job_update + polling fallback while job is active
  useEffect(() => {
    if (!selectedWorldId) return;
    let cancelled = false;
    const unsub = townWs.subscribeTypes(['world.asset_job_update'], (msg) => {
      const payload = (msg.payload ?? msg) as Record<string, unknown>;
      if (String(payload.world_id ?? '') !== selectedWorldId) return;
      const normalized = normalizeWorldAssetJob(payload);
      setAssetJob(normalized);
      if (normalized.status === 'completed' || normalized.status === 'failed' || normalized.status === 'cancelled') {
        void worldApi
          .getWorld(selectedWorldId)
          .then((detail) => {
            if (!cancelled) hydrateWorldDetail(detail);
          })
          .catch(() => {});
        if (selectedWorldId === activeWorldId) {
          void refreshWorldStore({ immediate: true });
        }
      }
    });
    return () => {
      cancelled = true;
      unsub();
    };
  }, [selectedWorldId, activeWorldId, hydrateWorldDetail, refreshWorldStore]);

  const activeAssetJobId = assetJob?.job_id ?? null;
  const isAssetJobActive = isJobRunning(assetJob);

  useEffect(() => {
    if (!selectedWorldId || !activeAssetJobId || !isAssetJobActive) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void worldApi
        .getAssetJob(selectedWorldId, activeAssetJobId)
        .then((nextJob) => {
          if (cancelled) return;
          setAssetJob(nextJob);
          if (!isJobRunning(nextJob)) {
            void worldApi
              .getWorld(selectedWorldId)
              .then((detail) => {
                if (!cancelled) hydrateWorldDetail(detail);
              })
              .catch(() => {});
            if (selectedWorldId === activeWorldId) {
              void refreshWorldStore({ immediate: true });
            }
          }
        })
        .catch(() => {
          // ignore transient error
        });
    }, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [selectedWorldId, activeWorldId, activeAssetJobId, isAssetJobActive, hydrateWorldDetail, refreshWorldStore]);

  // Open / close the destructive asset-cleanup dialog as a real modal (ESC + backdrop close).
  useEffect(() => {
    const dialog = destroyAssetDialogRef.current;
    if (!dialog) return;
    if (destroyAssetConfirm && !dialog.open) {
      dialog.showModal();
    } else if (!destroyAssetConfirm && dialog.open) {
      dialog.close('');
    }
  }, [destroyAssetConfirm]);

  // A pending destructive asset action was frozen against one world. Switching the
  // selection while it is open must drop it instead of firing it at the new world.
  useEffect(() => {
    setDestroyAssetConfirm(null);
  }, [selectedWorldId]);

  const syncIfActiveWorld = useCallback(
    async (worldId: string) => {
      if (worldId === activeWorldId) {
        await Promise.all([loadBootstrap(true), refreshWorldStore({ immediate: true })]);
      }
    },
    [activeWorldId, loadBootstrap, refreshWorldStore],
  );

  // --- Section A Actions ---
  const handleExportWorld = async (world: WorldSummary, format: 'json' | 'zip') => {
    const key = `${world.id}:${format}`;
    setExportingKey(key);
    try {
      const { filename } = await worldApi.downloadWorldExport(
        world.id,
        format,
        format === 'zip',
      );
      pushToast({ type: 'success', message: `已开始下载 ${filename}` });
    } catch (err) {
      pushApiError(err, `导出「${world.name}」失败`);
    } finally {
      setExportingKey(null);
    }
  };

  const executeConfirmAction = async () => {
    const action = confirmAction;
    if (!action) return;
    setConfirmBusy(true);
    try {
      if (action.kind === 'activate-world') {
        const res = await worldApi.activateWorld(action.world.id);
        setActiveWorldId(res.world_id);
        setSelectedWorldId(res.world_id);
        setActiveWorldStore(res.world);
        await Promise.all([
          fetchWorldList(res.world_id),
          loadBootstrap(true),
          refreshWorldStore({ immediate: true }),
        ]);
        pushToast({
          type: 'success',
          message: `已切换至世界「${res.world.name}」，今日未锁定日程将按新世界重排`,
        });
      } else if (action.kind === 'delete-world') {
        await worldApi.deleteWorld(action.world.id);
        pushToast({ type: 'success', message: `已删除世界「${action.world.name}」` });
        await fetchWorldList(selectedWorldId === action.world.id ? activeWorldId : selectedWorldId);
      } else if (action.kind === 'delete-place' && selectedWorld) {
        await api.deletePlace(action.place.id);
        pushToast({ type: 'success', message: `已删除场所「${action.place.name}」` });
        await fetchWorldDetail(selectedWorld.id);
        await fetchWorldList(selectedWorld.id);
        await syncIfActiveWorld(selectedWorld.id);
      } else if (action.kind === 'delete-room' && selectedWorld) {
        await api.deleteRoom(action.room.id);
        pushToast({ type: 'success', message: `已删除房间「${action.room.name}」` });
        await fetchWorldDetail(selectedWorld.id);
        await fetchWorldList(selectedWorld.id);
        await syncIfActiveWorld(selectedWorld.id);
      }
      setConfirmAction(null);
    } catch (err) {
      pushApiError(err, '操作失败');
    } finally {
      setConfirmBusy(false);
    }
  };

  // --- Section B Actions: Save World Metadata & Theme ---
  const handleSaveWorldMeta = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedWorld) return;
    if (!metaName.trim()) {
      pushToast({ type: 'error', message: '世界名称不能为空' });
      return;
    }
    setSavingMeta(true);
    try {
      const updated = await worldApi.updateWorld(selectedWorld.id, {
        name: metaName.trim(),
        badge_char: metaBadge.trim() || metaName.trim().slice(0, 1),
        subtitle: metaSubtitle,
        theme_key: metaThemeKey,
        // Preserve world_prompt verbatim (no .trim())
        world_prompt: metaWorldPrompt,
        visual_style_prompt: metaVisualStyle,
        map_negative_prompt: metaNegativePrompt,
        home_place_id: metaHomePlaceId || null,
        default_spawn_room_id: metaSpawnRoomId || null,
        user_bedroom_room_id: metaUserBedroomId || null,
      });
      hydrateWorldDetail(updated);
      setWorlds((prev) =>
        prev.map((w) => (w.id === updated.id ? { ...w, ...updated } : w)),
      );
      if (updated.id === activeWorldId) {
        setActiveWorldStore(updated);
        await loadBootstrap(true);
      }
      void loadWorldsStore();
      pushToast({ type: 'success', message: `世界「${updated.name}」设定与皮肤已保存生效` });
    } catch (err) {
      pushApiError(err, '保存世界设定失败');
    } finally {
      setSavingMeta(false);
    }
  };

  const handleSaveOverviewPrompts = async () => {
    if (!selectedWorld) return;
    setSavingOverviewPrompts(true);
    try {
      await api.updateMapConfig({
        world_id: selectedWorld.id,
        day_prompt: dayPromptDraft,
        night_prompt: nightPromptDraft,
      });
      await fetchWorldDetail(selectedWorld.id);
      pushToast({ type: 'success', message: '总览昼/夜英文生图提示词已保存' });
    } catch (err) {
      pushApiError(err, '保存总览生图提示词失败');
    } finally {
      setSavingOverviewPrompts(false);
    }
  };

  // --- Section C Actions: Place / Floor / Room CRUD ---
  const handleCreatePlace = async () => {
    if (!selectedWorld) return;
    const cleanName = newPlaceName.trim();
    if (!cleanName) {
      pushToast({ type: 'error', message: '请填写新场所名称' });
      return;
    }
    setCreatingPlace(true);
    try {
      const count = selectedWorld.places.length;
      const created = await api.createPlace({
        world_id: selectedWorld.id,
        name: cleanName,
        category: newPlaceCategory,
        description: newPlaceDesc,
        map_x: clampMapCoord(24 + ((count * 19) % 56), 14, 86),
        map_y: clampMapCoord(26 + ((count * 23) % 50), 14, 86),
        sort_order: count + 1,
        enabled: true,
      });
      setNewPlaceName('');
      setNewPlaceDesc('');
      setAddPlaceOpen(false);
      await fetchWorldDetail(selectedWorld.id);
      await fetchWorldList(selectedWorld.id);
      setSelectedPlaceId(created.id);
      await syncIfActiveWorld(selectedWorld.id);
      pushToast({ type: 'success', message: `已新增场所「${created.name}」` });
    } catch (err) {
      pushApiError(err, '新增场所失败');
    } finally {
      setCreatingPlace(false);
    }
  };

  const handleSavePlace = async () => {
    if (!selectedWorld || !currentPlace || !placeDraft) return;
    if (!placeDraft.name.trim()) {
      pushToast({ type: 'error', message: '场所名称不能为空' });
      return;
    }
    setSavingPlace(true);
    try {
      await api.updatePlace(currentPlace.id, {
        name: placeDraft.name.trim(),
        category: placeDraft.category,
        // Preserve description verbatim
        description: placeDraft.description,
        icon: placeDraft.icon.trim() || null,
        map_x: clampMapCoord(placeDraft.map_x, 0, 100, 50),
        map_y: clampMapCoord(placeDraft.map_y, 0, 100, 50),
        cover_prompt: placeDraft.cover_prompt,
        enabled: placeDraft.enabled,
      });
      await fetchWorldDetail(selectedWorld.id);
      await syncIfActiveWorld(selectedWorld.id);
      pushToast({ type: 'success', message: `场所「${placeDraft.name.trim()}」已保存` });
    } catch (err) {
      pushApiError(err, '保存场所失败');
    } finally {
      setSavingPlace(false);
    }
  };

  const handleAddFloorDraft = () => {
    const cleanId = sanitizeWorldSlug(
      newFloorId.trim() || `${floorDrafts.length + 1}f`,
      `${floorDrafts.length + 1}f`,
      24,
    );
    if (floorDrafts.some((f) => f.id === cleanId)) {
      pushToast({ type: 'error', message: `楼层标识 ${cleanId} 已存在，请更换` });
      return;
    }
    const cleanName = newFloorName.trim() || cleanId.toUpperCase();
    setFloorDrafts((prev) => [...prev, { id: cleanId, name: cleanName, floorplan_prompt: '' }]);
    setNewFloorId('');
    setNewFloorName('');
  };

  const handleMoveFloorDraft = (idx: number, delta: -1 | 1) => {
    setFloorDrafts((prev) => {
      const target = idx + delta;
      if (target < 0 || target >= prev.length) return prev;
      const next = [...prev];
      const [moved] = next.splice(idx, 1);
      next.splice(target, 0, moved);
      return next;
    });
  };

  const handleRemoveFloorDraft = (idx: number) => {
    setFloorDrafts((prev) => {
      if (prev.length <= 1) return prev;
      return prev.filter((_, i) => i !== idx);
    });
  };

  const handleSaveFloors = async () => {
    if (!selectedWorld || !currentPlace) return;
    if (floorDrafts.length === 0) {
      pushToast({ type: 'error', message: '至少需要保留 1 个楼层' });
      return;
    }
    setSavingFloors(true);
    try {
      const payload: FloorItemInput[] = floorDrafts.map((fl, idx) => ({
        id: fl.id,
        name: fl.name.trim() || fl.id.toUpperCase(),
        sort_order: idx + 1,
        floorplan_prompt: fl.floorplan_prompt,
      }));
      await api.updatePlaceFloors(currentPlace.id, payload);
      await fetchWorldDetail(selectedWorld.id);
      await syncIfActiveWorld(selectedWorld.id);
      pushToast({ type: 'success', message: `「${currentPlace.name}」楼层配置已保存` });
    } catch (err) {
      pushApiError(err, '保存楼层配置失败');
    } finally {
      setSavingFloors(false);
    }
  };

  const handleCreateRoom = async () => {
    if (!selectedWorld || !currentPlace) return;
    const cleanName = newRoomName.trim();
    if (!cleanName) {
      pushToast({ type: 'error', message: '请填写新房间名称' });
      return;
    }
    setCreatingRoom(true);
    try {
      const count = currentPlace.rooms.length;
      const created = await api.createRoom({
        place_id: currentPlace.id,
        floor_id: newRoomFloorId || floorDrafts[0]?.id || '1f',
        name: cleanName,
        description: newRoomDesc,
        room_role: newRoomRole,
        auto_schedule_excluded: newRoomRole === 'private_excluded' ? true : newRoomExcluded,
        room_x: clampMapCoord(24 + ((count * 21) % 54), 14, 86),
        room_y: clampMapCoord(28 + ((count * 17) % 46), 14, 86),
        sort_order: count + 1,
        enabled: true,
      });
      setNewRoomName('');
      setNewRoomDesc('');
      setNewRoomRole('general');
      setNewRoomExcluded(false);
      setAddRoomOpen(false);
      await fetchWorldDetail(selectedWorld.id);
      await fetchWorldList(selectedWorld.id);
      await syncIfActiveWorld(selectedWorld.id);
      pushToast({ type: 'success', message: `已新增房间「${created.name}」` });
    } catch (err) {
      pushApiError(err, '新增房间失败');
    } finally {
      setCreatingRoom(false);
    }
  };

  const handleSaveRoom = async (room: Room) => {
    if (!selectedWorld) return;
    const draft = roomDrafts[room.id];
    if (!draft) return;
    if (!draft.name.trim()) {
      pushToast({ type: 'error', message: '房间名称不能为空' });
      return;
    }
    setSavingRoomId(room.id);
    try {
      await api.updateRoom(room.id, {
        name: draft.name.trim(),
        floor_id: draft.floor_id,
        room_role: draft.room_role,
        auto_schedule_excluded:
          draft.room_role === 'private_excluded' ? true : draft.auto_schedule_excluded,
        room_x: clampMapCoord(draft.room_x, 0, 100, 50),
        room_y: clampMapCoord(draft.room_y, 0, 100, 50),
        // Preserve room description verbatim
        description: draft.description,
        bg_prompt: draft.bg_prompt,
        icon: draft.icon.trim() || null,
        enabled: draft.enabled,
      });
      await fetchWorldDetail(selectedWorld.id);
      await syncIfActiveWorld(selectedWorld.id);
      pushToast({ type: 'success', message: `房间「${draft.name.trim()}」已保存` });
    } catch (err) {
      pushApiError(err, `保存房间「${room.name}」失败`);
    } finally {
      setSavingRoomId(null);
    }
  };

  // --- Interactive 16:9 Coordinate Drag Canvas (Desktop & Mobile 390px) ---
  const computeCanvasPercent = (clientX: number, clientY: number): { x: number; y: number } | null => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return null;
    const rawX = ((clientX - rect.left) / rect.width) * 100;
    const rawY = ((clientY - rect.top) / rect.height) * 100;
    return {
      x: clampMapCoord(rawX, 6, 94),
      y: clampMapCoord(rawY, 6, 94),
    };
  };

  const persistPinCoords = useCallback(
    async (kind: 'place' | 'room', id: string, x: number, y: number) => {
      if (!selectedWorld) return;
      try {
        if (kind === 'place') {
          await api.updatePlace(id, { map_x: x, map_y: y });
          setSelectedWorld((prev) =>
            prev
              ? {
                  ...prev,
                  places: prev.places.map((p) => (p.id === id ? { ...p, map_x: x, map_y: y } : p)),
                }
              : prev,
          );
          if (currentPlace?.id === id) {
            setPlaceDraft((prev) => (prev ? { ...prev, map_x: x, map_y: y } : prev));
          }
        } else {
          await api.updateRoom(id, { room_x: x, room_y: y });
          setSelectedWorld((prev) =>
            prev
              ? {
                  ...prev,
                  places: prev.places.map((p) => ({
                    ...p,
                    rooms: p.rooms.map((r) => (r.id === id ? { ...r, room_x: x, room_y: y } : r)),
                  })),
                }
              : prev,
          );
          setRoomDrafts((prev) =>
            prev[id] ? { ...prev, [id]: { ...prev[id], room_x: x, room_y: y } } : prev,
          );
        }
        if (selectedWorld.id === activeWorldId) {
          void refreshWorldStore();
        }
      } catch (err) {
        pushApiError(err, '保存坐标失败');
        void fetchWorldDetail(selectedWorld.id);
      }
    },
    [selectedWorld, currentPlace?.id, activeWorldId, refreshWorldStore, pushApiError, fetchWorldDetail],
  );

  const handlePinPointerDown = (
    e: ReactPointerEvent<HTMLButtonElement>,
    kind: 'place' | 'room',
    id: string,
    initX: number,
    initY: number,
  ) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    if (kind === 'place') {
      setSelectedPlaceId(id);
    }
    setDraggingPin({ kind, id, x: initX, y: initY });
  };

  const handlePinPointerMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!draggingPin) return;
    const pct = computeCanvasPercent(e.clientX, e.clientY);
    if (!pct) return;
    setDraggingPin((prev) => (prev ? { ...prev, x: pct.x, y: pct.y } : prev));
  };

  const handlePinPointerUp = (e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!draggingPin) return;
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore capture release error
    }
    const { kind, id, x, y } = draggingPin;
    setDraggingPin(null);
    void persistPinCoords(kind, id, x, y);
  };

  const handlePinKeyDown = (
    e: KeyboardEvent<HTMLButtonElement>,
    kind: 'place' | 'room',
    id: string,
    curX: number,
    curY: number,
  ) => {
    const step = e.shiftKey ? 5 : 2;
    let dx = 0;
    let dy = 0;
    if (e.key === 'ArrowLeft') dx = -step;
    else if (e.key === 'ArrowRight') dx = step;
    else if (e.key === 'ArrowUp') dy = -step;
    else if (e.key === 'ArrowDown') dy = step;
    else return;
    e.preventDefault();
    const nx = clampMapCoord(curX + dx, 6, 94);
    const ny = clampMapCoord(curY + dy, 6, 94);
    void persistPinCoords(kind, id, nx, ny);
  };

  // --- Asset Studio Actions ---
  const triggerAssetUpload = (target: AssetUploadTarget) => {
    pendingUploadTargetRef.current = target;
    assetFileInputRef.current?.click();
  };

  const handleAssetFileSelected = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    const target = pendingUploadTargetRef.current;
    pendingUploadTargetRef.current = null;
    if (!file || !target || !selectedWorld) return;

    const key = `${target.role}:${target.targetId ?? ''}:${target.floorId ?? ''}`;
    setBusyAssetKey(key);
    try {
      await api.uploadMapAsset(file, target.role, target.targetId, target.floorId, selectedWorld.id);
      await fetchWorldDetail(selectedWorld.id);
      await syncIfActiveWorld(selectedWorld.id);
      pushToast({ type: 'success', message: `「${target.label}」底图上传成功` });
    } catch (err) {
      pushApiError(err, `上传「${target.label}」失败`);
    } finally {
      setBusyAssetKey(null);
    }
  };

  const handleGenerateSingleAsset = async (
    role: MapAssetRole,
    label: string,
    opts?: { targetId?: string; floorId?: string; prompt?: string },
  ) => {
    if (!selectedWorld) return;
    const key = `${role}:${opts?.targetId ?? ''}:${opts?.floorId ?? ''}`;
    setBusyAssetKey(key);
    try {
      await worldApi.generateSingleAsset(selectedWorld.id, {
        role,
        target_id: opts?.targetId ?? null,
        floor_id: opts?.floorId ?? null,
        prompt: opts?.prompt?.trim() || null,
      });
      await fetchWorldDetail(selectedWorld.id);
      await syncIfActiveWorld(selectedWorld.id);
      pushToast({ type: 'success', message: `「${label}」AI 底图已生成并落盘` });
    } catch (err) {
      pushApiError(err, `AI 生成「${label}」失败`);
    } finally {
      setBusyAssetKey(null);
    }
  };

  const handleClearAsset = async (
    role: MapAssetRole,
    label: string,
    opts?: { targetId?: string; floorId?: string; deleteCustom?: boolean; worldId?: string },
  ) => {
    if (!selectedWorld) return;
    const targetWorldId = opts?.worldId ?? selectedWorld.id;
    const key =
      role === 'town_bg' || role === 'town_bg_night'
        ? 'clear:town_bg::'
        : `${role}:${opts?.targetId ?? ''}:${opts?.floorId ?? ''}`;
    setBusyAssetKey(key);
    try {
      if (role === 'town_bg' || role === 'town_bg_night') {
        await api.clearTownBg(targetWorldId, { deleteCustom: opts?.deleteCustom });
      } else if (role === 'place_floorplan' && opts?.targetId && opts?.floorId) {
        await api.clearFloorplanAsset(opts.targetId, opts.floorId, {
          deleteCustom: opts?.deleteCustom,
        });
      } else if (role === 'place_cover' && opts?.targetId) {
        await api.clearPlaceCover(opts.targetId);
      } else if (role === 'room_bg' && opts?.targetId) {
        await api.clearRoomBg(opts.targetId);
      }
      if (selectedWorldIdRef.current === targetWorldId) {
        await fetchWorldDetail(targetWorldId);
      }
      await syncIfActiveWorld(targetWorldId);
      pushToast({ type: 'success', message: `已清除「${label}」，恢复动态通用简图` });
    } catch (err) {
      pushApiError(err, `清除「${label}」失败`);
    } finally {
      setBusyAssetKey(null);
    }
  };

  const handleRestorePresetAsset = async (
    role: 'town_bg' | 'place_floorplan',
    label: string,
    opts?: { targetId?: string; floorId?: string; deleteCustom?: boolean; worldId?: string },
  ) => {
    if (!selectedWorld) return;
    const targetWorldId = opts?.worldId ?? selectedWorld.id;
    const key = `restore:${role}:${opts?.targetId ?? ''}:${opts?.floorId ?? ''}`;
    setBusyAssetKey(key);
    try {
      if (role === 'town_bg') {
        await api.restorePresetTownBg(targetWorldId, { deleteCustom: opts?.deleteCustom });
      } else if (opts?.targetId && opts?.floorId) {
        await api.restorePresetFloorplan(opts.targetId, opts.floorId, {
          deleteCustom: opts?.deleteCustom,
        });
      }
      if (selectedWorldIdRef.current === targetWorldId) {
        await fetchWorldDetail(targetWorldId);
      }
      await syncIfActiveWorld(targetWorldId);
      pushToast({ type: 'success', message: `已为「${label}」恢复内置水彩预设` });
    } catch (err) {
      pushApiError(err, `恢复「${label}」预设失败`);
    } finally {
      setBusyAssetKey(null);
    }
  };

  /**
   * True only when the panel holds the detail of the world the user actually selected.
   * While false, `selectedWorld` still belongs to the previous world (or none), so any
   * asset action routed through it would hit the wrong world.
   */
  const worldDetailReady = Boolean(!loadingDetail && selectedWorld && selectedWorld.id === selectedWorldId);

  /** True when the world's town background is a custom / AI generated file on disk. */
  const worldHasCustomTownBg = Boolean(
    selectedWorld?.map_config?.has_custom_bg ||
      selectedWorld?.map_config?.bg_mode === 'custom',
  );

  /** True when this floor owns a custom / AI generated floorplan file on disk. */
  const placeHasCustomFloorplan = (placeId: string, floorId: string): boolean => {
    const fl = selectedWorld?.places
      ?.find((pl) => pl.id === placeId)
      ?.floors?.find((f) => f.id === floorId);
    return Boolean(fl?.has_custom || fl?.bg_mode === 'custom');
  };

  /** Clears a town/floorplan asset, asking first when it would delete a custom file. */
  const requestClearAsset = (
    role: MapAssetRole,
    label: string,
    opts?: { targetId?: string; floorId?: string },
  ) => {
    if (!worldDetailReady || !selectedWorld) return;
    if (role === 'town_bg' || role === 'town_bg_night') {
      if (worldHasCustomTownBg) {
        setDestroyAssetConfirm({
          kind: 'clear-town-bg',
          role,
          label,
          worldId: selectedWorld.id,
          worldName: selectedWorld.name,
          targetId: opts?.targetId,
          floorId: opts?.floorId,
        });
        return;
      }
      void handleClearAsset(role, label, opts);
      return;
    }
    if (role === 'place_floorplan' && opts?.targetId && opts?.floorId) {
      if (placeHasCustomFloorplan(opts.targetId, opts.floorId)) {
        setDestroyAssetConfirm({
          kind: 'clear-floorplan',
          role,
          label,
          worldId: selectedWorld.id,
          worldName: selectedWorld.name,
          targetId: opts.targetId,
          floorId: opts.floorId,
        });
        return;
      }
      void handleClearAsset(role, label, opts);
      return;
    }
    void handleClearAsset(role, label, opts);
  };

  /** Restores the built-in watercolor preset, asking first when a custom file would be deleted. */
  const requestRestorePresetAsset = (
    role: 'town_bg' | 'place_floorplan',
    label: string,
    opts?: { targetId?: string; floorId?: string },
  ) => {
    if (!worldDetailReady || !selectedWorld) return;
    const wouldDeleteCustom =
      role === 'town_bg'
        ? worldHasCustomTownBg
        : Boolean(
            opts?.targetId &&
              opts?.floorId &&
              placeHasCustomFloorplan(opts.targetId, opts.floorId),
          );
    if (wouldDeleteCustom) {
      setDestroyAssetConfirm({
        kind: role === 'town_bg' ? 'restore-town-bg' : 'restore-floorplan',
        role,
        label,
        worldId: selectedWorld.id,
        worldName: selectedWorld.name,
        targetId: opts?.targetId,
        floorId: opts?.floorId,
      });
      return;
    }
    void handleRestorePresetAsset(role, label, opts);
  };

  const runDestroyAssetConfirm = async () => {
    const pending = destroyAssetConfirm;
    if (!pending) return;
    setDestroyAssetBusy(true);
    try {
      if (pending.kind === 'clear-town-bg' || pending.kind === 'clear-floorplan') {
        await handleClearAsset(pending.role, pending.label, {
          targetId: pending.targetId,
          floorId: pending.floorId,
          deleteCustom: true,
          worldId: pending.worldId,
        });
      } else {
        await handleRestorePresetAsset(
          pending.kind === 'restore-town-bg' ? 'town_bg' : 'place_floorplan',
          pending.label,
          {
            targetId: pending.targetId,
            floorId: pending.floorId,
            deleteCustom: true,
            worldId: pending.worldId,
          },
        );
      }
      setDestroyAssetConfirm(null);
    } finally {
      setDestroyAssetBusy(false);
    }
  };

  const handleStartBatchGenerate = async () => {
    if (!selectedWorld) return;
    setStartingBatch(true);
    try {
      const job = await worldApi.startGenerateAssets(selectedWorld.id, {
        include_overview: batchIncludeOverview,
        include_floorplans: batchIncludeFloorplans,
        include_rooms: batchIncludeRooms,
        overwrite_existing: batchOverwrite,
      });
      setAssetJob(job);
      if (job.total === 0) {
        pushToast({ type: 'info', message: '所选范围内底图均已存在（如需全部重画请勾选覆盖已有底图）' });
      } else {
        pushToast({ type: 'success', message: `已启动后台批量生图（共 ${job.total} 张）` });
      }
    } catch (err) {
      pushApiError(err, '启动批量生图失败');
    } finally {
      setStartingBatch(false);
    }
  };

  const handleCancelBatchJob = async () => {
    if (!selectedWorld || !assetJob) return;
    setCancellingBatch(true);
    try {
      const cancelled = await worldApi.cancelAssetJob(selectedWorld.id, assetJob.job_id);
      setAssetJob(cancelled);
      pushToast({ type: 'info', message: '已请求取消批量生图任务' });
    } catch (err) {
      pushApiError(err, '取消生图任务失败');
    } finally {
      setCancellingBatch(false);
    }
  };

  const copyText = async (text: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      pushToast({ type: 'success', message: `已复制${label}` });
    } catch {
      pushToast({ type: 'error', message: '复制失败，请检查剪贴板权限' });
    }
  };

  const allRoomsInSelectedWorld = useMemo(() => {
    if (!selectedWorld) return [];
    return selectedWorld.places.flatMap((pl) =>
      pl.rooms.map((rm) => ({
        placeId: pl.id,
        placeName: pl.name,
        room: rm,
      })),
    );
  }, [selectedWorld]);

  const activeThemeMeta = WORLD_THEME_MAP[metaThemeKey];
  const currentFloorObj = useMemo(
    () =>
      currentPlace?.floors?.find((f) => f.id === selectedFloorId) ??
      currentPlace?.floors?.[0] ??
      null,
    [currentPlace, selectedFloorId],
  );
  const roomsOnSelectedFloor = useMemo(() => {
    if (!currentPlace) return [];
    const targetFid = currentFloorObj?.id ?? '1f';
    return currentPlace.rooms.filter((r) => (r.floor_id || targetFid) === targetFid);
  }, [currentPlace, currentFloorObj]);

  const filteredPlaceRooms = useMemo(() => {
    if (!currentPlace) return [];
    if (roomFilterFloorId === 'all') return currentPlace.rooms;
    return currentPlace.rooms.filter((r) => (r.floor_id || '1f') === roomFilterFloorId);
  }, [currentPlace, roomFilterFloorId]);

  const canvasBgImageUrl = useMemo(() => {
    if (!selectedWorld) return null;
    if (canvasMode === 'L1') {
      const cfg = selectedWorld.map_config;
      if (cfg?.bg_mode === 'svg' || cfg?.bg_cleared) return null;
      return cfg?.bg_image_url ? buildApiUrl(cfg.bg_image_url) : null;
    }
    if (!currentFloorObj || currentFloorObj.bg_mode === 'svg' || currentFloorObj.bg_cleared) {
      return null;
    }
    return currentFloorObj.image_url ? buildApiUrl(currentFloorObj.image_url) : null;
  }, [selectedWorld, canvasMode, currentFloorObj]);

  const batchProgressPct =
    assetJob && assetJob.total > 0
      ? Math.min(100, Math.round((assetJob.processed / assetJob.total) * 100))
      : 0;

  const isBuiltinTideTown = Boolean(selectedWorld?.is_builtin || selectedWorld?.id === 'tide_town');

  return (
    <div data-testid="world-settings-panel" className="space-y-5 min-w-0">
      {/* Hidden shared asset file input */}
      <input
        ref={assetFileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,image/gif"
        onChange={(e) => void handleAssetFileSelected(e)}
        className="visually-hidden"
        aria-label="选择地图底图图片"
      />

      {/* ================================================================= */}
      {/* TOP ACTION BAR + EXTERNAL AGENT SPEC DRAWER                       */}
      {/* ================================================================= */}
      <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
              <Globe2 className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>世界与地图工作台</span>
            </h2>
            <p className="text-xs text-[#6E6259] mt-0.5 leading-relaxed">
              多世界观无损切换、5 套主题皮肤、可视化坐标拖拽、楼层与房间编辑，以及外部 Agent 地图包一键导入
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              data-testid="world-agent-guide-btn"
              aria-expanded={agentGuideOpen}
              onClick={() => setAgentGuideOpen((v) => !v)}
              className={`min-h-[44px] inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#FAF7F2] hover:bg-[#F2EBE0] border border-[#E2D6C5] text-xs font-medium text-[#534A43] cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
            >
              <BookOpen className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
              <span>外部 Agent 规范 / 复制提示词</span>
              {agentGuideOpen ? (
                <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
              )}
            </button>

            <button
              type="button"
              data-testid="world-open-wizard-btn"
              onClick={() => setWizardOpen(true)}
              className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold cursor-pointer shadow-xs motion-safe:transition-colors ${FOCUS_RING}`}
            >
              <Plus className="w-4 h-4" aria-hidden="true" />
              <span>创建 / 导入新世界</span>
            </button>
          </div>
        </div>

        {/* Collapsible External Agent Guide & Prompt Template */}
        {agentGuideOpen && (
          <div
            data-testid="world-agent-guide-drawer"
            className="rounded-2xl bg-[#FAF7F2] border border-[#E4DACB] p-4 space-y-3"
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div className="min-w-0 space-y-0.5">
                <h3 className="text-xs font-semibold text-[#2C2520]">
                  让 Claude / ChatGPT / Cursor / Antigravity 帮你一键设计世界地图包
                </h3>
                <p className="text-[11px] text-[#6E6259] leading-relaxed">
                  复制下方开箱即用提示词发送给任意外部 Agent，拿到 `.json` 或含图 `.zip` 后点击「创建 / 导入新世界」即可直接预检并导入游玩（无图自动降级为动态通用简图）。
                </p>
              </div>
              <button
                type="button"
                data-testid="world-copy-agent-prompt-btn"
                onClick={() => void copyText(externalAgentPrompt, '外部 Agent 提示词模板')}
                className={`min-h-[44px] inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] text-white text-xs font-semibold cursor-pointer shrink-0 ${FOCUS_RING}`}
              >
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                <span>一键复制提示词模板</span>
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-2 rounded-xl bg-white border border-[#EAE1D3] px-3 py-2 text-xs">
              <span className="text-[11px] font-medium text-[#6E6259] shrink-0">
                机器可读 Schema 接口：
              </span>
              <code className="font-mono text-[11px] text-[#2C2520] break-all flex-1 min-w-0">
                GET {schemaEndpointUrl}
              </code>
              <button
                type="button"
                onClick={() => void copyText(schemaEndpointUrl, 'Schema 接口地址')}
                className={`min-h-[36px] inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E4DACB] text-[11px] font-medium text-[#534A43] cursor-pointer shrink-0 ${FOCUS_RING}`}
              >
                <Copy className="w-3 h-3" aria-hidden="true" />
                <span>复制地址</span>
              </button>
            </div>

            <pre className="rounded-xl bg-white border border-[#EAE1D3] p-3 text-[11px] font-mono text-[#534A43] leading-relaxed max-h-48 overflow-auto tide-thin-scrollbar whitespace-pre-wrap break-words">
              {externalAgentPrompt}
            </pre>
          </div>
        )}
      </section>

      {/* ================================================================= */}
      {/* LOCAL WEATHER CARD (TOWN-WIDE, SHARED ACROSS WORLDS)              */}
      {/* ================================================================= */}
      <LocalWeatherCard />

      {/* ================================================================= */}
      {/* SECTION A: MY WORLDS GRID (MULTI-WORLD SWITCHING)                 */}
      {/* ================================================================= */}
      <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
        <div className="flex items-center justify-between gap-2 pb-3 border-b border-[#F2ECE3]">
          <div className="min-w-0">
            <h3 className="text-sm sm:text-base font-semibold text-[#2C2520] flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>我的世界列表（{worlds.length}）</span>
            </h3>
            <p className="text-xs text-[#6E6259] mt-0.5">
              点击任意世界卡片即可在下方编辑其世界观、皮肤与地图；切换活跃世界不会丢失旧世界历史或世界书
            </p>
          </div>
        </div>

        {loadingWorlds ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
            {[1, 2].map((n) => (
              <div key={n} className="h-36 rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
            {worlds.map((w) => {
              const isActive = w.id === activeWorldId || Boolean(w.is_active);
              const isSelected = w.id === selectedWorldId;
              const themeMeta = WORLD_THEME_MAP[resolveWorldThemeKey(w.theme_key)];
              const canDelete = !w.is_builtin && !isActive;

              return (
                <article
                  key={w.id}
                  data-testid={`world-card-${w.id}`}
                  className={`rounded-2xl border p-4 flex flex-col justify-between gap-3 motion-safe:transition-colors min-w-0 ${
                    isSelected
                      ? 'bg-[#FFFDFA] border-[#C86D4E] ring-1 ring-[#C86D4E]/15 shadow-xs'
                      : 'bg-[#FCFBF8] border-[#E8E0D5] hover:border-[#D6C7B3]'
                  }`}
                >
                  <div className="space-y-2 min-w-0">
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => setSelectedWorldId(w.id)}
                        className={`flex items-start gap-2.5 text-left min-w-0 flex-1 cursor-pointer rounded-xl ${FOCUS_RING}`}
                      >
                        <span
                          aria-hidden="true"
                          className="w-9 h-9 rounded-xl flex items-center justify-center text-sm font-bold shrink-0 border border-black/10"
                          style={{
                            backgroundColor: themeMeta.swatches[0],
                            color: themeMeta.swatches[2],
                          }}
                        >
                          {w.badge_char || w.name.slice(0, 1) || '世'}
                        </span>
                        <div className="min-w-0 flex-1">
                          <div className="text-sm font-bold text-[#2C2520] truncate">{w.name}</div>
                          <div className="text-[11px] text-[#7C7066] truncate">
                            {w.subtitle || w.id}
                          </div>
                        </div>
                      </button>

                      <div className="flex flex-col items-end gap-1 shrink-0">
                        {isActive && (
                          <span className="px-2 py-0.5 rounded-full bg-[#EEF5F0] border border-[#CFE3D6] text-[#355A44] text-[10px] font-semibold">
                            当前使用
                          </span>
                        )}
                        {w.is_builtin && (
                          <span className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E4DACB] text-[#6E6259] text-[10px] font-medium">
                            内置示例
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#6E6259]">
                      <span className="inline-flex items-center gap-1.5">
                        <span className="inline-flex items-center gap-0.5" aria-hidden="true">
                          {themeMeta.swatches.map((hex, idx) => (
                            <span
                              key={idx}
                              className="w-2.5 h-2.5 rounded-full border border-black/15"
                              style={{ backgroundColor: hex }}
                            />
                          ))}
                        </span>
                        <span>{themeMeta.name}</span>
                      </span>
                      <span className="font-mono text-[11px]">
                        {w.place_count ?? 0} 场所 · {w.room_count ?? 0} 房间
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 pt-2 border-t border-[#EFE8DC]">
                    {!isActive ? (
                      <button
                        type="button"
                        data-testid={`world-activate-${w.id}`}
                        onClick={() => setConfirmAction({ kind: 'activate-world', world: w })}
                        className={`min-h-[38px] inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-[11px] font-semibold cursor-pointer ${FOCUS_RING}`}
                      >
                        <Check className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>切换使用</span>
                      </button>
                    ) : (
                      <span className="min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-[#EEF5F0] text-[#355A44] text-[11px] font-semibold">
                        <Check className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>正在使用</span>
                      </span>
                    )}

                    <button
                      type="button"
                      data-testid={`world-export-json-${w.id}`}
                      disabled={exportingKey === `${w.id}:json`}
                      onClick={() => void handleExportWorld(w, 'json')}
                      aria-label={`导出 ${w.name} JSON`}
                      className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E4DACB] text-[11px] font-medium text-[#534A43] disabled:opacity-50 cursor-pointer ${FOCUS_RING}`}
                    >
                      {exportingKey === `${w.id}:json` ? (
                        <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                      ) : (
                        <Download className="w-3 h-3" aria-hidden="true" />
                      )}
                      <span>JSON</span>
                    </button>

                    <button
                      type="button"
                      data-testid={`world-export-zip-${w.id}`}
                      disabled={exportingKey === `${w.id}:zip`}
                      onClick={() => void handleExportWorld(w, 'zip')}
                      aria-label={`导出 ${w.name} 含图 ZIP`}
                      className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E4DACB] text-[11px] font-medium text-[#534A43] disabled:opacity-50 cursor-pointer ${FOCUS_RING}`}
                    >
                      {exportingKey === `${w.id}:zip` ? (
                        <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                      ) : (
                        <FileArchive className="w-3 h-3" aria-hidden="true" />
                      )}
                      <span>含图 ZIP</span>
                    </button>

                    {canDelete && (
                      <button
                        type="button"
                        data-testid={`world-delete-${w.id}`}
                        aria-label={`删除世界 ${w.name}`}
                        onClick={() => setConfirmAction({ kind: 'delete-world', world: w })}
                        className={`min-h-[38px] min-w-[38px] ml-auto inline-flex items-center justify-center px-2 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] hover:border-[#F3C4C1] text-[#A63530] cursor-pointer ${FOCUS_RING}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* ================================================================= */}
      {/* SECTION B: SELECTED WORLD METADATA, THEME SKIN & SEMANTIC BINDING */}
      {/* ================================================================= */}
      {loadingDetail && !selectedWorld ? (
        <div className="bg-white border border-[#E8E0D5] rounded-3xl p-6 space-y-3">
          <div className="h-6 w-48 rounded-lg bg-[#FAF7F2] motion-safe:animate-pulse" />
          <div className="h-32 w-full rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
        </div>
      ) : selectedWorld ? (
        <>
          <form
            onSubmit={handleSaveWorldMeta}
            className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#F2ECE3]">
              <div className="min-w-0">
                <h3 className="text-sm sm:text-base font-semibold text-[#2C2520] flex items-center gap-2">
                  <Palette className="w-4 h-4 text-[#5E836D] shrink-0" aria-hidden="true" />
                  <span className="truncate">
                    当前世界观与风格设置 · {selectedWorld.name}
                  </span>
                </h3>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  编辑世界名称、5 套视觉主题皮肤、世界观提示词、全局画风标签与主居所/卧室语义绑定
                </p>
              </div>
              <button
                type="submit"
                data-testid="world-save-meta-btn"
                disabled={savingMeta}
                aria-busy={savingMeta || undefined}
                className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer shrink-0 ${FOCUS_RING}`}
              >
                {savingMeta ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>保存世界观与风格</span>
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-12 gap-3.5">
              <div className="sm:col-span-5 min-w-0">
                <label htmlFor={`${idPrefix}-w-name`} className="block text-xs font-medium text-[#6E6259] mb-1">
                  世界名称 *
                </label>
                <input
                  id={`${idPrefix}-w-name`}
                  type="text"
                  maxLength={64}
                  data-testid="world-edit-name"
                  value={metaName}
                  onChange={(e) => setMetaName(e.target.value)}
                  className={INPUT_CLS}
                />
              </div>
              <div className="sm:col-span-2 min-w-0">
                <label htmlFor={`${idPrefix}-w-badge`} className="block text-xs font-medium text-[#6E6259] mb-1">
                  徽章单字
                </label>
                <input
                  id={`${idPrefix}-w-badge`}
                  type="text"
                  maxLength={2}
                  value={metaBadge}
                  onChange={(e) => setMetaBadge(e.target.value)}
                  className={INPUT_CLS}
                />
              </div>
              <div className="sm:col-span-5 min-w-0">
                <label htmlFor={`${idPrefix}-w-sub`} className="block text-xs font-medium text-[#6E6259] mb-1">
                  副标题 / 氛围短句
                </label>
                <input
                  id={`${idPrefix}-w-sub`}
                  type="text"
                  maxLength={120}
                  value={metaSubtitle}
                  onChange={(e) => setMetaSubtitle(e.target.value)}
                  placeholder="例如：温柔海风与慢节奏共居小镇"
                  className={INPUT_CLS}
                />
              </div>
            </div>

            {/* 5 Theme Cards Picker */}
            <fieldset className="space-y-2">
              <legend className="text-xs font-semibold text-[#2C2520]">
                视觉风格皮肤（5 套精选主题，保存后即时生效）
              </legend>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
                {WORLD_THEMES.map((theme) => {
                  const selected = metaThemeKey === theme.key;
                  return (
                    <button
                      key={theme.key}
                      type="button"
                      data-testid={`world-theme-${theme.key}`}
                      aria-pressed={selected}
                      onClick={() => setMetaThemeKey(theme.key)}
                      className={`min-h-[44px] p-3 rounded-2xl border text-left space-y-2 cursor-pointer motion-safe:transition-colors ${FOCUS_RING} ${
                        selected
                          ? 'bg-[#FCEEE8]/70 border-[#C86D4E] ring-1 ring-[#C86D4E]/20'
                          : 'bg-[#FAF7F2] border-[#E8E0D5] hover:bg-white hover:border-[#D6C7B3]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="text-xs font-bold text-[#2C2520] truncate">
                          {theme.name}
                        </span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-white/90 border border-[#E4DACB] text-[#6E6259] shrink-0">
                          {theme.isDark ? '暗夜' : '日间'}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5" aria-hidden="true">
                        {theme.swatches.map((hex, i) => (
                          <span
                            key={i}
                            className="h-4 flex-1 rounded-md border border-black/10"
                            style={{ backgroundColor: hex }}
                          />
                        ))}
                      </div>
                      <p className="text-[11px] text-[#6E6259] leading-snug line-clamp-2">
                        {theme.tagline}
                      </p>
                    </button>
                  );
                })}
              </div>
            </fieldset>

            {/* World Prompt */}
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label htmlFor={`${idPrefix}-w-prompt`} className="text-xs font-semibold text-[#2C2520]">
                  世界观设定（world_prompt · 注入所有角色对话静态前缀）
                </label>
                <span
                  className={`text-[11px] font-mono tabular-nums ${
                    metaWorldPrompt.length > RECOMMENDED_WORLD_PROMPT_CHARS
                      ? 'text-[#A85D16] font-semibold'
                      : 'text-[#8C7F74]'
                  }`}
                >
                  {metaWorldPrompt.length} / {RECOMMENDED_WORLD_PROMPT_CHARS} 建议 ≤ 1200 字
                </span>
              </div>
              <textarea
                id={`${idPrefix}-w-prompt`}
                rows={5}
                data-testid="world-edit-prompt"
                value={metaWorldPrompt}
                onChange={(e) => setMetaWorldPrompt(e.target.value)}
                placeholder="描述整个世界的风貌、基调、地理氛围与日常共同生活规则…"
                className={TEXTAREA_CLS}
              />
            </div>

            {/* Visual Style Prompt + Map Negative Prompt */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
              <div className="space-y-1.5 min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <label htmlFor={`${idPrefix}-w-vstyle`} className="text-xs font-medium text-[#6E6259]">
                    生图画风标签（visual_style_prompt，英文）
                  </label>
                  <button
                    type="button"
                    onClick={() => setMetaVisualStyle(activeThemeMeta.defaultVisualStyle)}
                    className={`text-[11px] font-medium text-[#B35B3D] hover:underline cursor-pointer rounded ${FOCUS_RING}`}
                  >
                    填入当前皮肤默认画风
                  </button>
                </div>
                <textarea
                  id={`${idPrefix}-w-vstyle`}
                  rows={2}
                  spellCheck={false}
                  value={metaVisualStyle}
                  onChange={(e) => setMetaVisualStyle(e.target.value)}
                  placeholder="自动注入聊天生图与地图生图的全局英文风格词"
                  className={`${TEXTAREA_CLS} font-mono text-xs`}
                />
              </div>

              <div className="space-y-1.5 min-w-0">
                <label htmlFor={`${idPrefix}-w-neg`} className="block text-xs font-medium text-[#6E6259]">
                  地图负面词（map_negative_prompt，英文）
                </label>
                <textarea
                  id={`${idPrefix}-w-neg`}
                  rows={2}
                  spellCheck={false}
                  value={metaNegativePrompt}
                  onChange={(e) => setMetaNegativePrompt(e.target.value)}
                  placeholder="附加负面词（系统已自动拼接防人物与防文字负面词）"
                  className={`${TEXTAREA_CLS} font-mono text-xs`}
                />
              </div>
            </div>

            {/* Semantic Bindings */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1">
              <div className="min-w-0">
                <label htmlFor={`${idPrefix}-w-home`} className="block text-xs font-medium text-[#6E6259] mb-1">
                  主居所（home_place_id）
                </label>
                <select
                  id={`${idPrefix}-w-home`}
                  value={metaHomePlaceId}
                  onChange={(e) => setMetaHomePlaceId(e.target.value)}
                  className={INPUT_CLS}
                >
                  <option value="">（未指定）</option>
                  {selectedWorld.places.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="min-w-0">
                <label htmlFor={`${idPrefix}-w-spawn`} className="block text-xs font-medium text-[#6E6259] mb-1">
                  默认出生点（default_spawn_room_id）
                </label>
                <select
                  id={`${idPrefix}-w-spawn`}
                  value={metaSpawnRoomId}
                  onChange={(e) => setMetaSpawnRoomId(e.target.value)}
                  className={INPUT_CLS}
                >
                  <option value="">（未指定）</option>
                  {allRoomsInSelectedWorld.map(({ placeName, room }) => (
                    <option key={room.id} value={room.id}>
                      {placeName} · {room.name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="min-w-0">
                <label htmlFor={`${idPrefix}-w-ubed`} className="block text-xs font-medium text-[#6E6259] mb-1">
                  用户卧室（user_bedroom_room_id）
                </label>
                <select
                  id={`${idPrefix}-w-ubed`}
                  value={metaUserBedroomId}
                  onChange={(e) => setMetaUserBedroomId(e.target.value)}
                  className={INPUT_CLS}
                >
                  <option value="">（未指定）</option>
                  {allRoomsInSelectedWorld.map(({ placeName, room }) => (
                    <option key={room.id} value={room.id}>
                      {placeName} · {room.name}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </form>

          {/* ================================================================= */}
          {/* SECTION C1: VISUAL COORDINATE EDITOR & PLACE/FLOOR/ROOM CRUD      */}
          {/* ================================================================= */}
          <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-[#F2ECE3]">
              <div className="min-w-0">
                <h3 className="text-sm sm:text-base font-semibold text-[#2C2520] flex items-center gap-2">
                  <MapPin className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  <span>场所 / 楼层 / 房间可视化编辑器</span>
                </h3>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  直接拖拽调整 L1/L2 坐标实时保存，完整管理场所、楼层、房间角色与环境描述
                </p>
              </div>

              <button
                type="button"
                data-testid="world-jump-assets-btn"
                onClick={() =>
                  assetStudioRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
                }
                className={`min-h-[40px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F2EBE0] border border-[#E2D6C5] text-xs font-medium text-[#534A43] cursor-pointer self-start sm:self-auto shrink-0 ${FOCUS_RING}`}
              >
                <ImageIcon className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                <span>跳到底图与 AI 生图</span>
              </button>
            </div>

            <div className="space-y-5">
                {/* 1. Independent Non-Degrading 16:9 Coordinate Drag Canvas */}
                <div className="rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] p-3.5 sm:p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      <span className="text-xs font-semibold text-[#2C2520] inline-flex items-center gap-1.5">
                        <Move className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                        <span>16:9 交互式坐标拖拽画布</span>
                      </span>
                      <span className="text-[11px] text-[#7C7066]">
                        （拖拽标点松手即保存；键盘聚焦后可用方向键微调）
                      </span>
                    </div>

                    <div className="inline-flex p-0.5 rounded-xl bg-white border border-[#E4DACB] shrink-0">
                      <button
                        type="button"
                        data-testid="world-canvas-mode-l1"
                        aria-pressed={canvasMode === 'L1'}
                        onClick={() => setCanvasMode('L1')}
                        className={`min-h-[36px] px-3 py-1 rounded-lg text-xs font-medium cursor-pointer ${FOCUS_RING} ${
                          canvasMode === 'L1'
                            ? 'bg-[#C86D4E] text-white'
                            : 'text-[#534A43] hover:bg-[#FAF7F2]'
                        }`}
                      >
                        L1 场所总览
                      </button>
                      <button
                        type="button"
                        data-testid="world-canvas-mode-l2"
                        aria-pressed={canvasMode === 'L2'}
                        onClick={() => setCanvasMode('L2')}
                        className={`min-h-[36px] px-3 py-1 rounded-lg text-xs font-medium cursor-pointer ${FOCUS_RING} ${
                          canvasMode === 'L2'
                            ? 'bg-[#5E836D] text-white'
                            : 'text-[#534A43] hover:bg-[#FAF7F2]'
                        }`}
                      >
                        L2 房间平面
                      </button>
                    </div>
                  </div>

                  {canvasMode === 'L2' && currentPlace && (
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="text-[#6E6259]">当前场所：{currentPlace.name}</span>
                      <div className="flex flex-wrap gap-1.5">
                        {floorDrafts.map((fl) => (
                          <button
                            key={fl.id}
                            type="button"
                            aria-pressed={selectedFloorId === fl.id}
                            onClick={() => setSelectedFloorId(fl.id)}
                            className={`min-h-[34px] px-2.5 py-1 rounded-lg border text-[11px] font-medium cursor-pointer ${FOCUS_RING} ${
                              selectedFloorId === fl.id
                                ? 'bg-[#5E836D] border-[#5E836D] text-white'
                                : 'bg-white border-[#E4DACB] text-[#534A43] hover:bg-[#F5EFE6]'
                            }`}
                          >
                            {fl.name} ({fl.id})
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Pure 16:9 canvas — intentionally uses NO town-map.css classes so portrait mobile never collapses it */}
                  <div
                    ref={canvasRef}
                    data-testid="world-coord-canvas"
                    className="relative w-full aspect-video rounded-2xl overflow-hidden border border-[#DFD5C7] select-none"
                    style={{
                      backgroundColor: activeThemeMeta.swatches[0],
                    }}
                  >
                    {canvasBgImageUrl ? (
                      <img
                        src={canvasBgImageUrl}
                        alt={canvasMode === 'L1' ? '世界总览底图预览' : '楼层平面底图预览'}
                        draggable={false}
                        className="absolute inset-0 w-full h-full object-cover pointer-events-none"
                      />
                    ) : (
                      <svg
                        aria-hidden="true"
                        viewBox="0 0 160 90"
                        preserveAspectRatio="none"
                        className="absolute inset-0 w-full h-full pointer-events-none opacity-45"
                      >
                        <defs>
                          <pattern id={`${idPrefix}-grid`} width="16" height="15" patternUnits="userSpaceOnUse">
                            <path
                              d="M 16 0 L 0 0 0 15"
                              fill="none"
                              stroke={activeThemeMeta.swatches[2]}
                              strokeWidth="0.35"
                              strokeOpacity="0.45"
                            />
                          </pattern>
                        </defs>
                        <rect width="160" height="90" fill={`url(#${idPrefix}-grid)`} />
                        <rect
                          x="10"
                          y="10"
                          width="140"
                          height="70"
                          rx="4"
                          fill="none"
                          stroke={activeThemeMeta.swatches[3]}
                          strokeWidth="0.5"
                          strokeDasharray="3 2"
                          strokeOpacity="0.55"
                        />
                      </svg>
                    )}

                    {/* Draggable Pins */}
                    {canvasMode === 'L1'
                      ? selectedWorld.places.map((pl) => {
                          const isDragging = draggingPin?.kind === 'place' && draggingPin.id === pl.id;
                          const px = isDragging ? draggingPin.x : clampMapCoord(pl.map_x, 6, 94, 50);
                          const py = isDragging ? draggingPin.y : clampMapCoord(pl.map_y, 6, 94, 50);
                          const isCurrent = currentPlace?.id === pl.id;
                          return (
                            <button
                              key={pl.id}
                              type="button"
                              data-testid={`world-canvas-place-pin-${pl.id}`}
                              aria-label={`拖拽调整场所 ${pl.name} 坐标，当前 X ${px}% Y ${py}%`}
                              onPointerDown={(e) => handlePinPointerDown(e, 'place', pl.id, px, py)}
                              onPointerMove={handlePinPointerMove}
                              onPointerUp={handlePinPointerUp}
                              onPointerCancel={handlePinPointerUp}
                              onKeyDown={(e) => handlePinKeyDown(e, 'place', pl.id, px, py)}
                              style={{ left: `${px}%`, top: `${py}%` }}
                              className={`touch-none absolute -translate-x-1/2 -translate-y-1/2 min-h-[36px] px-2.5 py-1 rounded-full border text-[11px] font-semibold shadow-sm flex items-center gap-1 cursor-grab active:cursor-grabbing whitespace-nowrap max-w-[140px] ${FOCUS_RING} ${
                                isCurrent
                                  ? 'bg-[#C86D4E] border-white text-white z-20 ring-2 ring-[#C86D4E]/35'
                                  : 'bg-white/95 border-[#D8CBB8] text-[#2C2520] hover:border-[#C86D4E] z-10'
                              }`}
                            >
                              {pl.id === metaHomePlaceId ? (
                                <Home className="w-3 h-3 shrink-0" aria-hidden="true" />
                              ) : (
                                <MapPin className="w-3 h-3 shrink-0" aria-hidden="true" />
                              )}
                              <span className="truncate">{pl.name}</span>
                              {isDragging && (
                                <span className="font-mono text-[10px] opacity-90">
                                  ({px},{py})
                                </span>
                              )}
                            </button>
                          );
                        })
                      : roomsOnSelectedFloor.map((rm) => {
                          const isDragging = draggingPin?.kind === 'room' && draggingPin.id === rm.id;
                          const rx = isDragging ? draggingPin.x : clampMapCoord(rm.room_x, 6, 94, 50);
                          const ry = isDragging ? draggingPin.y : clampMapCoord(rm.room_y, 6, 94, 50);
                          return (
                            <button
                              key={rm.id}
                              type="button"
                              data-testid={`world-canvas-room-pin-${rm.id}`}
                              aria-label={`拖拽调整房间 ${rm.name} 坐标，当前 X ${rx}% Y ${ry}%`}
                              onPointerDown={(e) => handlePinPointerDown(e, 'room', rm.id, rx, ry)}
                              onPointerMove={handlePinPointerMove}
                              onPointerUp={handlePinPointerUp}
                              onPointerCancel={handlePinPointerUp}
                              onKeyDown={(e) => handlePinKeyDown(e, 'room', rm.id, rx, ry)}
                              style={{ left: `${rx}%`, top: `${ry}%` }}
                              className={`touch-none absolute -translate-x-1/2 -translate-y-1/2 min-h-[36px] px-2.5 py-1 rounded-full border text-[11px] font-semibold shadow-sm flex items-center gap-1 cursor-grab active:cursor-grabbing whitespace-nowrap max-w-[140px] z-10 ${FOCUS_RING} ${
                                isDragging
                                  ? 'bg-[#5E836D] border-white text-white z-20 ring-2 ring-[#5E836D]/35'
                                  : 'bg-white/95 border-[#CFE3D6] text-[#24382C] hover:border-[#5E836D]'
                              }`}
                            >
                              <span className="truncate">{rm.name}</span>
                              {isDragging && (
                                <span className="font-mono text-[10px] opacity-90">
                                  ({rx},{ry})
                                </span>
                              )}
                            </button>
                          );
                        })}
                  </div>
                </div>

                {/* 2. Places Selector Strip + Add Place */}
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                      {selectedWorld.places.map((pl) => {
                        const active = currentPlace?.id === pl.id;
                        return (
                          <button
                            key={pl.id}
                            type="button"
                            data-testid={`world-select-place-${pl.id}`}
                            aria-pressed={active}
                            onClick={() => setSelectedPlaceId(pl.id)}
                            className={`min-h-[40px] px-3 py-1.5 rounded-xl border text-xs font-medium cursor-pointer motion-safe:transition-colors ${FOCUS_RING} ${
                              active
                                ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#A24E32] font-semibold'
                                : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#534A43] hover:bg-white'
                            }`}
                          >
                            {pl.name} ({pl.rooms.length})
                          </button>
                        );
                      })}
                    </div>

                    <button
                      type="button"
                      data-testid="world-add-place-btn"
                      onClick={() => setAddPlaceOpen((v) => !v)}
                      className={`min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] text-white text-xs font-semibold cursor-pointer shrink-0 ${FOCUS_RING}`}
                    >
                      <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>新增场所</span>
                    </button>
                  </div>

                  {/* Inline New Place Form */}
                  {addPlaceOpen && (
                    <div className="rounded-2xl bg-[#FAF7F2] border border-[#DFD2C0] p-4 space-y-3">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[#2C2520]">新增场所</span>
                        <button
                          type="button"
                          aria-label="关闭新增场所表单"
                          onClick={() => setAddPlaceOpen(false)}
                          className={`p-1 rounded-lg text-[#6E6259] hover:bg-[#EFE8DC] cursor-pointer ${FOCUS_RING}`}
                        >
                          <X className="w-4 h-4" aria-hidden="true" />
                        </button>
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        <input
                          type="text"
                          data-testid="world-new-place-name"
                          value={newPlaceName}
                          onChange={(e) => setNewPlaceName(e.target.value)}
                          placeholder="场所名称（如：海角书店 / 观星塔）*"
                          className={INPUT_CLS}
                        />
                        <select
                          value={newPlaceCategory}
                          onChange={(e) => setNewPlaceCategory(e.target.value)}
                          className={INPUT_CLS}
                        >
                          {PLACE_CATEGORY_OPTIONS.map((c) => (
                            <option key={c.value} value={c.value}>
                              {c.label}
                            </option>
                          ))}
                        </select>
                      </div>
                      <textarea
                        rows={2}
                        value={newPlaceDesc}
                        onChange={(e) => setNewPlaceDesc(e.target.value)}
                        placeholder="场所环境与氛围描写（可选）…"
                        className={TEXTAREA_CLS}
                      />
                      <div className="flex justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => setAddPlaceOpen(false)}
                          className={`min-h-[40px] px-3.5 py-1.5 rounded-xl bg-white border border-[#E2D6C5] text-xs text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                        >
                          取消
                        </button>
                        <button
                          type="button"
                          data-testid="world-new-place-submit"
                          disabled={creatingPlace}
                          onClick={() => void handleCreatePlace()}
                          className={`min-h-[40px] inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                        >
                          {creatingPlace ? (
                            <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                          ) : (
                            <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                          )}
                          <span>创建场所</span>
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Selected Place Editor + Floors + Rooms */}
                  {currentPlace && placeDraft && (
                    <div className="space-y-4">
                      {/* Place Meta Card */}
                      <div className="rounded-2xl bg-[#FCFBF8] border border-[#E8E0D5] p-4 space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            <span className="text-sm font-bold text-[#2C2520] truncate">
                              场所：{currentPlace.name}
                            </span>
                            <span className="text-[10px] font-mono text-[#8C7F74]">
                              {currentPlace.id}
                            </span>
                            <span className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E4DACB] text-[10px] text-[#6E6259]">
                              {getPlaceCategoryLabel(currentPlace.category)}
                            </span>
                          </div>
                          <div className="flex items-center gap-2 shrink-0">
                            <button
                              type="button"
                              data-testid={`world-delete-place-${currentPlace.id}`}
                              disabled={selectedWorld.places.length <= 1}
                              onClick={() => setConfirmAction({ kind: 'delete-place', place: currentPlace })}
                              className={`min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] hover:border-[#F3C4C1] text-xs font-medium text-[#A63530] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer ${FOCUS_RING}`}
                            >
                              <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                              <span>删除场所</span>
                            </button>
                            <button
                              type="button"
                              data-testid={`world-save-place-${currentPlace.id}`}
                              disabled={savingPlace}
                              onClick={() => void handleSavePlace()}
                              className={`min-h-[40px] inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                            >
                              {savingPlace ? (
                                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                              ) : (
                                <Save className="w-3.5 h-3.5" aria-hidden="true" />
                              )}
                              <span>保存场所</span>
                            </button>
                          </div>
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5">
                          <div className="sm:col-span-5 min-w-0">
                            <label className="block text-[11px] text-[#6E6259] mb-1">场所名称</label>
                            <input
                              type="text"
                              value={placeDraft.name}
                              onChange={(e) => setPlaceDraft((d) => (d ? { ...d, name: e.target.value } : d))}
                              className={INPUT_CLS}
                            />
                          </div>
                          <div className="sm:col-span-3 min-w-0">
                            <label className="block text-[11px] text-[#6E6259] mb-1">场所分类</label>
                            <select
                              value={placeDraft.category}
                              onChange={(e) =>
                                setPlaceDraft((d) => (d ? { ...d, category: e.target.value } : d))
                              }
                              className={INPUT_CLS}
                            >
                              {PLACE_CATEGORY_OPTIONS.map((c) => (
                                <option key={c.value} value={c.value}>
                                  {c.label}
                                </option>
                              ))}
                            </select>
                          </div>
                          <div className="sm:col-span-2 min-w-0">
                            <label className="block text-[11px] text-[#6E6259] mb-1">总览 X (%)</label>
                            <input
                              type="number"
                              min={0}
                              max={100}
                              value={placeDraft.map_x}
                              onChange={(e) =>
                                setPlaceDraft((d) =>
                                  d ? { ...d, map_x: clampMapCoord(e.target.value, 0, 100, 50) } : d,
                                )
                              }
                              className={`${INPUT_CLS} font-mono text-xs`}
                            />
                          </div>
                          <div className="sm:col-span-2 min-w-0">
                            <label className="block text-[11px] text-[#6E6259] mb-1">总览 Y (%)</label>
                            <input
                              type="number"
                              min={0}
                              max={100}
                              value={placeDraft.map_y}
                              onChange={(e) =>
                                setPlaceDraft((d) =>
                                  d ? { ...d, map_y: clampMapCoord(e.target.value, 0, 100, 50) } : d,
                                )
                              }
                              className={`${INPUT_CLS} font-mono text-xs`}
                            />
                          </div>
                        </div>

                        <div>
                          <label className="block text-[11px] text-[#6E6259] mb-1">场所描述</label>
                          <textarea
                            rows={2}
                            value={placeDraft.description}
                            onChange={(e) =>
                              setPlaceDraft((d) => (d ? { ...d, description: e.target.value } : d))
                            }
                            className={TEXTAREA_CLS}
                          />
                        </div>

                        <div>
                          <label className="block text-[11px] text-[#6E6259] mb-1">
                            场所封面英文生图提示词（cover_prompt）
                          </label>
                          <input
                            type="text"
                            spellCheck={false}
                            value={placeDraft.cover_prompt}
                            onChange={(e) =>
                              setPlaceDraft((d) => (d ? { ...d, cover_prompt: e.target.value } : d))
                            }
                            placeholder="no humans, exterior architectural view..."
                            className={`${INPUT_CLS} font-mono text-xs`}
                          />
                        </div>
                      </div>

                      {/* Floors Manager */}
                      <div className="rounded-2xl bg-[#FCFBF8] border border-[#E8E0D5] p-4 space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="text-xs font-semibold text-[#2C2520] flex items-center gap-1.5">
                            <Layers className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
                            <span>楼层管理（支持增删改排与每层平面图 Prompt）</span>
                          </div>
                          <button
                            type="button"
                            data-testid="world-save-floors-btn"
                            disabled={savingFloors}
                            onClick={() => void handleSaveFloors()}
                            className={`min-h-[40px] inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                          >
                            {savingFloors ? (
                              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                            ) : (
                              <Save className="w-3.5 h-3.5" aria-hidden="true" />
                            )}
                            <span>保存楼层配置</span>
                          </button>
                        </div>

                        <div className="space-y-2">
                          {floorDrafts.map((fl, idx) => (
                            <div
                              key={fl.id}
                              className="rounded-xl bg-white border border-[#EAE1D3] p-3 space-y-2"
                            >
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="px-2 py-1 rounded-lg bg-[#FAF7F2] border border-[#E4DACB] font-mono text-xs text-[#534A43] shrink-0">
                                  {fl.id}
                                </span>
                                <input
                                  type="text"
                                  aria-label={`楼层 ${fl.id} 名称`}
                                  value={fl.name}
                                  onChange={(e) =>
                                    setFloorDrafts((prev) =>
                                      prev.map((item, i) =>
                                        i === idx ? { ...item, name: e.target.value } : item,
                                      ),
                                    )
                                  }
                                  className="flex-1 min-w-[120px] min-h-[40px] px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                />
                                <div className="flex items-center gap-1 shrink-0">
                                  <button
                                    type="button"
                                    disabled={idx === 0}
                                    aria-label={`上移楼层 ${fl.name}`}
                                    onClick={() => handleMoveFloorDraft(idx, -1)}
                                    className={`min-w-[38px] min-h-[38px] inline-flex items-center justify-center rounded-lg bg-[#FAF7F2] hover:bg-[#EFE8DC] border border-[#E4DACB] text-[#534A43] disabled:opacity-35 cursor-pointer ${FOCUS_RING}`}
                                  >
                                    <ArrowUp className="w-3.5 h-3.5" aria-hidden="true" />
                                  </button>
                                  <button
                                    type="button"
                                    disabled={idx === floorDrafts.length - 1}
                                    aria-label={`下移楼层 ${fl.name}`}
                                    onClick={() => handleMoveFloorDraft(idx, 1)}
                                    className={`min-w-[38px] min-h-[38px] inline-flex items-center justify-center rounded-lg bg-[#FAF7F2] hover:bg-[#EFE8DC] border border-[#E4DACB] text-[#534A43] disabled:opacity-35 cursor-pointer ${FOCUS_RING}`}
                                  >
                                    <ArrowDown className="w-3.5 h-3.5" aria-hidden="true" />
                                  </button>
                                  <button
                                    type="button"
                                    disabled={floorDrafts.length <= 1}
                                    aria-label={`删除楼层 ${fl.name}`}
                                    onClick={() => handleRemoveFloorDraft(idx)}
                                    className={`min-w-[38px] min-h-[38px] inline-flex items-center justify-center rounded-lg bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-[#A63530] disabled:opacity-35 cursor-pointer ${FOCUS_RING}`}
                                  >
                                    <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                                  </button>
                                </div>
                              </div>
                              <input
                                type="text"
                                spellCheck={false}
                                aria-label={`楼层 ${fl.name} 平面图生图 Prompt`}
                                value={fl.floorplan_prompt}
                                onChange={(e) =>
                                  setFloorDrafts((prev) =>
                                    prev.map((item, i) =>
                                      i === idx ? { ...item, floorplan_prompt: e.target.value } : item,
                                    ),
                                  )
                                }
                                placeholder="英文平面图提示词（如：no humans, 2D top-down architectural cutaway floorplan...）"
                                className="w-full min-h-[38px] px-3 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] font-mono text-[11px] text-[#2C2520] focus:border-[#5E836D] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#4D6E5A]"
                              />
                            </div>
                          ))}
                        </div>

                        <div className="flex flex-wrap items-center gap-2 pt-1">
                          <input
                            type="text"
                            value={newFloorId}
                            onChange={(e) => setNewFloorId(e.target.value)}
                            placeholder="楼层 ID（如 2f / b1）"
                            className="w-36 min-h-[40px] px-3 py-1.5 rounded-xl bg-white border border-[#E4DACB] font-mono text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                          />
                          <input
                            type="text"
                            value={newFloorName}
                            onChange={(e) => setNewFloorName(e.target.value)}
                            placeholder="楼层展示名（如 二楼 / 地下密室）"
                            className="flex-1 min-w-[160px] min-h-[40px] px-3 py-1.5 rounded-xl bg-white border border-[#E4DACB] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                          />
                          <button
                            type="button"
                            onClick={handleAddFloorDraft}
                            className={`min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                          >
                            <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>添加楼层</span>
                          </button>
                        </div>
                      </div>

                      {/* Rooms CRUD */}
                      <div className="space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <h4 className="text-xs font-semibold text-[#2C2520]">
                              「{currentPlace.name}」房间列表（{currentPlace.rooms.length}）
                            </h4>
                            {floorDrafts.length > 1 && (
                              <select
                                aria-label="按楼层筛选房间"
                                value={roomFilterFloorId}
                                onChange={(e) => setRoomFilterFloorId(e.target.value)}
                                className="min-h-[36px] px-2.5 py-1 rounded-xl bg-[#FAF7F2] border border-[#E4DACB] text-xs text-[#534A43] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                              >
                                <option value="all">全部楼层</option>
                                {floorDrafts.map((fl) => (
                                  <option key={fl.id} value={fl.id}>
                                    {fl.name} ({fl.id})
                                  </option>
                                ))}
                              </select>
                            )}
                          </div>

                          <button
                            type="button"
                            data-testid="world-add-room-btn"
                            onClick={() => setAddRoomOpen((v) => !v)}
                            className={`min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#EEF5F0] hover:bg-[#E1EFE6] border border-[#CFE3D6] text-xs font-semibold text-[#355A44] cursor-pointer ${FOCUS_RING}`}
                          >
                            <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>新增房间</span>
                          </button>
                        </div>

                        {addRoomOpen && (
                          <div className="rounded-2xl bg-[#FAF7F2] border border-[#CFE3D6] p-4 space-y-3">
                            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                              <input
                                type="text"
                                data-testid="world-new-room-name"
                                value={newRoomName}
                                onChange={(e) => setNewRoomName(e.target.value)}
                                placeholder="新房间名称 *"
                                className={INPUT_CLS}
                              />
                              <select
                                value={newRoomFloorId}
                                onChange={(e) => setNewRoomFloorId(e.target.value)}
                                className={INPUT_CLS}
                              >
                                {floorDrafts.map((fl) => (
                                  <option key={fl.id} value={fl.id}>
                                    {fl.name} ({fl.id})
                                  </option>
                                ))}
                              </select>
                              <select
                                value={newRoomRole}
                                onChange={(e) => {
                                  const nextRole = e.target.value as RoomRole;
                                  setNewRoomRole(nextRole);
                                  if (nextRole === 'private_excluded') setNewRoomExcluded(true);
                                }}
                                className={INPUT_CLS}
                              >
                                {ROOM_ROLE_OPTIONS.map((opt) => (
                                  <option key={opt.value} value={opt.value}>
                                    {opt.label}
                                  </option>
                                ))}
                              </select>
                            </div>
                            <textarea
                              rows={2}
                              value={newRoomDesc}
                              onChange={(e) => setNewRoomDesc(e.target.value)}
                              placeholder="房间陈设与氛围描写（进入当面聊天立即可见）…"
                              className={TEXTAREA_CLS}
                            />
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <label className="inline-flex items-center gap-2 text-xs text-[#534A43] cursor-pointer min-h-[36px]">
                                <input
                                  type="checkbox"
                                  checked={newRoomExcluded}
                                  onChange={(e) => setNewRoomExcluded(e.target.checked)}
                                  className="w-4 h-4 accent-[#C86D4E]"
                                />
                                <span>禁止自动排班（仅邀约进入）</span>
                              </label>
                              <div className="flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => setAddRoomOpen(false)}
                                  className={`min-h-[40px] px-3 py-1.5 rounded-xl bg-white border border-[#E2D6C5] text-xs text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                                >
                                  取消
                                </button>
                                <button
                                  type="button"
                                  data-testid="world-new-room-submit"
                                  disabled={creatingRoom}
                                  onClick={() => void handleCreateRoom()}
                                  className={`min-h-[40px] inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                                >
                                  {creatingRoom ? (
                                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                                  ) : (
                                    <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                                  )}
                                  <span>创建房间</span>
                                </button>
                              </div>
                            </div>
                          </div>
                        )}

                        <div className="space-y-3">
                          {filteredPlaceRooms.map((room) => {
                            const draft = roomDrafts[room.id] ?? buildRoomDraft(room, floorDrafts[0]?.id ?? '1f');
                            const roleMeta = getRoomRoleMeta(draft.room_role);
                            const savingThis = savingRoomId === room.id;

                            return (
                              <div
                                key={room.id}
                                data-testid={`world-room-card-${room.id}`}
                                className="rounded-2xl bg-[#FCFBF8] border border-[#EAE1D3] p-3.5 sm:p-4 space-y-3"
                              >
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex flex-wrap items-center gap-2 min-w-0">
                                    <span className="text-xs font-bold text-[#2C2520]">{room.name}</span>
                                    <span className="text-[10px] font-mono text-[#8C7F74]">{room.id}</span>
                                    <span className="px-2 py-0.5 rounded-full bg-white border border-[#E4DACB] text-[10px] text-[#534A43]">
                                      {roleMeta.shortLabel}
                                    </span>
                                    {draft.auto_schedule_excluded && (
                                      <span className="px-2 py-0.5 rounded-full bg-[#FDF0EF] border border-[#F3C4C1] text-[10px] text-[#A63530]">
                                        禁排
                                      </span>
                                    )}
                                  </div>

                                  <div className="flex items-center gap-1.5 shrink-0">
                                    <button
                                      type="button"
                                      data-testid={`world-delete-room-${room.id}`}
                                      aria-label={`删除房间 ${room.name}`}
                                      onClick={() =>
                                        setConfirmAction({ kind: 'delete-room', place: currentPlace, room })
                                      }
                                      className={`min-h-[38px] min-w-[38px] inline-flex items-center justify-center px-2 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] hover:border-[#F3C4C1] text-[#A63530] cursor-pointer ${FOCUS_RING}`}
                                    >
                                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                                    </button>
                                    <button
                                      type="button"
                                      data-testid={`world-save-room-${room.id}`}
                                      disabled={savingThis}
                                      onClick={() => void handleSaveRoom(room)}
                                      className={`min-h-[38px] inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                                    >
                                      {savingThis ? (
                                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                                      ) : (
                                        <Save className="w-3.5 h-3.5" aria-hidden="true" />
                                      )}
                                      <span>保存房间</span>
                                    </button>
                                  </div>
                                </div>

                                <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5">
                                  <div className="sm:col-span-4 min-w-0">
                                    <label className="block text-[11px] text-[#6E6259] mb-1">房间名称</label>
                                    <input
                                      type="text"
                                      value={draft.name}
                                      onChange={(e) =>
                                        setRoomDrafts((prev) => ({
                                          ...prev,
                                          [room.id]: { ...draft, name: e.target.value },
                                        }))
                                      }
                                      className={INPUT_CLS}
                                    />
                                  </div>
                                  <div className="sm:col-span-3 min-w-0">
                                    <label className="block text-[11px] text-[#6E6259] mb-1">所属楼层</label>
                                    <select
                                      value={draft.floor_id}
                                      onChange={(e) =>
                                        setRoomDrafts((prev) => ({
                                          ...prev,
                                          [room.id]: { ...draft, floor_id: e.target.value },
                                        }))
                                      }
                                      className={INPUT_CLS}
                                    >
                                      {floorDrafts.map((fl) => (
                                        <option key={fl.id} value={fl.id}>
                                          {fl.name} ({fl.id})
                                        </option>
                                      ))}
                                    </select>
                                  </div>
                                  <div className="sm:col-span-5 min-w-0">
                                    <label className="block text-[11px] text-[#6E6259] mb-1">
                                      语义角色（room_role）
                                    </label>
                                    <select
                                      value={draft.room_role}
                                      onChange={(e) => {
                                        const nextRole = e.target.value as RoomRole;
                                        setRoomDrafts((prev) => ({
                                          ...prev,
                                          [room.id]: {
                                            ...draft,
                                            room_role: nextRole,
                                            auto_schedule_excluded:
                                              nextRole === 'private_excluded'
                                                ? true
                                                : draft.auto_schedule_excluded,
                                          },
                                        }));
                                      }}
                                      className={INPUT_CLS}
                                    >
                                      {ROOM_ROLE_OPTIONS.map((opt) => (
                                        <option key={opt.value} value={opt.value}>
                                          {opt.label}
                                        </option>
                                      ))}
                                    </select>
                                  </div>
                                </div>

                                <div className="flex flex-wrap items-center justify-between gap-2.5 text-xs">
                                  <label className="min-h-[36px] inline-flex items-center gap-2 text-[#534A43] cursor-pointer">
                                    <input
                                      type="checkbox"
                                      role="switch"
                                      aria-checked={draft.auto_schedule_excluded}
                                      checked={draft.auto_schedule_excluded}
                                      onChange={(e) =>
                                        setRoomDrafts((prev) => ({
                                          ...prev,
                                          [room.id]: {
                                            ...draft,
                                            auto_schedule_excluded: e.target.checked,
                                          },
                                        }))
                                      }
                                      className="w-4 h-4 accent-[#C86D4E]"
                                    />
                                    <span>禁止自动排班（仅邀约进入）</span>
                                  </label>

                                  <div className="flex items-center gap-2 text-[11px] text-[#6E6259]">
                                    <span>平面坐标:</span>
                                    <input
                                      type="number"
                                      min={0}
                                      max={100}
                                      aria-label={`${room.name} X 坐标`}
                                      value={draft.room_x}
                                      onChange={(e) =>
                                        setRoomDrafts((prev) => ({
                                          ...prev,
                                          [room.id]: {
                                            ...draft,
                                            room_x: clampMapCoord(e.target.value, 0, 100, 50),
                                          },
                                        }))
                                      }
                                      className="w-16 min-h-[36px] px-2 py-1 rounded-lg bg-white border border-[#E4DACB] font-mono text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                    />
                                    <input
                                      type="number"
                                      min={0}
                                      max={100}
                                      aria-label={`${room.name} Y 坐标`}
                                      value={draft.room_y}
                                      onChange={(e) =>
                                        setRoomDrafts((prev) => ({
                                          ...prev,
                                          [room.id]: {
                                            ...draft,
                                            room_y: clampMapCoord(e.target.value, 0, 100, 50),
                                          },
                                        }))
                                      }
                                      className="w-16 min-h-[36px] px-2 py-1 rounded-lg bg-white border border-[#E4DACB] font-mono text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                    />
                                  </div>
                                </div>

                                <div>
                                  <label className="block text-[11px] text-[#6E6259] mb-1">
                                    房间环境描述（注入实时场景上下文）
                                  </label>
                                  <textarea
                                    rows={2}
                                    data-testid={`world-room-desc-${room.id}`}
                                    value={draft.description}
                                    onChange={(e) =>
                                      setRoomDrafts((prev) => ({
                                        ...prev,
                                        [room.id]: { ...draft, description: e.target.value },
                                      }))
                                    }
                                    placeholder="描述这个房间的光线、陈设、气味与细节…"
                                    className={TEXTAREA_CLS}
                                  />
                                </div>

                                <div>
                                  <label className="block text-[11px] text-[#6E6259] mb-0.5">
                                    房间固定场景英文提示词 (bg_prompt)
                                  </label>
                                  <p className="text-[11px] text-[#7C7066] leading-relaxed mb-1.5">
                                    用于生成房间底图，并自动作为聊天「场景画 / 自拍」的固定装潢场景锚点（聊天生图时会自动忽略 no humans 等空镜词）
                                  </p>
                                  <input
                                    type="text"
                                    spellCheck={false}
                                    value={draft.bg_prompt}
                                    onChange={(e) =>
                                      setRoomDrafts((prev) => ({
                                        ...prev,
                                        [room.id]: { ...draft, bg_prompt: e.target.value },
                                      }))
                                    }
                                    placeholder="no humans, cozy interior scene..."
                                    className={`${INPUT_CLS} font-mono text-xs`}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
          </section>

          {/* ================================================================= */}
          {/* SECTION C2: ASSET STUDIO & BATCH AI GENERATION WORKSPACE          */}
          {/* ================================================================= */}
          <section
            ref={assetStudioRef}
            data-testid="world-asset-studio-section"
            className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
          >
            <div className="pb-3 border-b border-[#F2ECE3]">
              <h3 className="text-sm sm:text-base font-semibold text-[#2C2520] flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                <span>底图与 AI 生图工作室</span>
              </h3>
              <p className="text-xs text-[#6E6259] mt-0.5">
                管理世界总览昼/夜图、楼层平面图与房间背景图，支持本地上传、单张 AI 重画或一键后台批量生图
              </p>
            </div>

            <div className="space-y-5">
                {/* Batch AI Asset Generation Card */}
                {!imageGenChecked ? (
                  <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-4 flex items-center gap-2 text-xs text-[#6E6259]">
                    <Loader2 className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                    <span>正在检查生图引擎配置…</span>
                  </div>
                ) : imageGenReady ? (
                  <div className="rounded-2xl bg-[#FAF7F2] border border-[#E4DACB] p-4 space-y-3.5">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                      <div className="min-w-0">
                        <h4 className="text-xs sm:text-sm font-semibold text-[#2C2520] flex items-center gap-1.5">
                          <Wand2 className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                          <span>一键后台批量生图（串行队列 · 单张失败不中断）</span>
                        </h4>
                        <p className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed">
                          自动使用本世界的 `visual_style_prompt` 与横图防人物参数，成图永久落盘至本世界隔离目录
                        </p>
                      </div>
                      <button
                        type="button"
                        data-testid="world-batch-gen-btn"
                        disabled={startingBatch || isJobRunning(assetJob)}
                        onClick={() => void handleStartBatchGenerate()}
                        className={`min-h-[44px] inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer shrink-0 ${FOCUS_RING}`}
                      >
                        {startingBatch || isJobRunning(assetJob) ? (
                          <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                        ) : (
                          <Sparkles className="w-4 h-4" aria-hidden="true" />
                        )}
                        <span>{isJobRunning(assetJob) ? '批量绘制进行中…' : '一键后台批量生图'}</span>
                      </button>
                    </div>

                    <div className="flex flex-wrap items-center gap-3 text-xs text-[#534A43]">
                      <label className="inline-flex items-center gap-1.5 min-h-[36px] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={batchIncludeOverview}
                          onChange={(e) => setBatchIncludeOverview(e.target.checked)}
                          className="w-4 h-4 accent-[#C86D4E]"
                        />
                        <span>总览昼/夜图</span>
                      </label>
                      <label className="inline-flex items-center gap-1.5 min-h-[36px] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={batchIncludeFloorplans}
                          onChange={(e) => setBatchIncludeFloorplans(e.target.checked)}
                          className="w-4 h-4 accent-[#C86D4E]"
                        />
                        <span>楼层平面图</span>
                      </label>
                      <label className="inline-flex items-center gap-1.5 min-h-[36px] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={batchIncludeRooms}
                          onChange={(e) => setBatchIncludeRooms(e.target.checked)}
                          className="w-4 h-4 accent-[#C86D4E]"
                        />
                        <span>房间背景图</span>
                      </label>
                      <label className="inline-flex items-center gap-1.5 min-h-[36px] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={batchOverwrite}
                          onChange={(e) => setBatchOverwrite(e.target.checked)}
                          className="w-4 h-4 accent-[#C86D4E]"
                        />
                        <span>覆盖已有底图</span>
                      </label>
                    </div>

                    {/* Live Progress & Item List */}
                    {assetJob && (
                      <div
                        data-testid="world-batch-job-status"
                        className="rounded-xl bg-white border border-[#E6DDD0] p-3.5 space-y-3"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                          <span className="font-semibold text-[#2C2520]">
                            已完成 {assetJob.processed} / 总计 {assetJob.total}
                            {assetJob.succeeded > 0 ? ` · 成功 ${assetJob.succeeded}` : ''}
                            {assetJob.failed > 0 ? ` · 失败 ${assetJob.failed}` : ''}
                            {assetJob.skipped > 0 ? ` · 跳过已有 ${assetJob.skipped}` : ''}
                          </span>
                          <div className="flex items-center gap-2">
                            <span className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E4DACB] text-[10px] font-medium text-[#534A43]">
                              {assetJob.status === 'running'
                                ? '绘制中'
                                : assetJob.status === 'pending'
                                  ? '排队中'
                                  : assetJob.status === 'completed'
                                    ? '已完成'
                                    : assetJob.status === 'cancelled'
                                      ? '已取消'
                                      : '失败'}
                            </span>
                            {isJobRunning(assetJob) && (
                              <button
                                type="button"
                                disabled={cancellingBatch}
                                onClick={() => void handleCancelBatchJob()}
                                className={`min-h-[36px] px-2.5 py-1 rounded-lg bg-[#FDF0EF] hover:bg-[#FADBD8] border border-[#F3C4C1] text-[11px] font-medium text-[#A63530] cursor-pointer ${FOCUS_RING}`}
                              >
                                {cancellingBatch ? '取消中…' : '取消任务'}
                              </button>
                            )}
                          </div>
                        </div>

                        <div
                          role="progressbar"
                          aria-valuenow={batchProgressPct}
                          aria-valuemin={0}
                          aria-valuemax={100}
                          className="h-2 w-full rounded-full bg-[#EFE8DC] overflow-hidden"
                        >
                          <div
                            className="h-full bg-[#5E836D] motion-safe:transition-all duration-300"
                            style={{ width: `${batchProgressPct}%` }}
                          />
                        </div>

                        <div className="max-h-56 overflow-y-auto tide-thin-scrollbar space-y-1.5">
                          {assetJob.items.map((item, idx) => (
                            <div
                              key={`${item.role}-${item.target_id ?? ''}-${item.floor_id ?? ''}-${idx}`}
                              className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] text-[11px]"
                            >
                              <div className="flex items-center gap-2 min-w-0">
                                {item.asset_url ? (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setLightbox({
                                        src: buildApiUrl(item.asset_url!),
                                        alt: item.label,
                                        caption: item.prompt_used ?? item.label,
                                      })
                                    }
                                    className={`w-12 h-7 rounded overflow-hidden border border-[#E4DACB] shrink-0 cursor-zoom-in ${FOCUS_RING}`}
                                  >
                                    <img
                                      src={buildApiUrl(item.asset_url)}
                                      alt={item.label}
                                      className="w-full h-full object-cover"
                                    />
                                  </button>
                                ) : (
                                  <span className="w-2.5 h-2.5 rounded-full bg-[#D6C7B3] shrink-0" />
                                )}
                                <span className="truncate font-medium text-[#2C2520]">{item.label}</span>
                              </div>

                              <div className="flex items-center gap-1.5 shrink-0">
                                {item.status === 'succeeded' && (
                                  <span className="text-[#355A44] font-medium">已生成</span>
                                )}
                                {item.status === 'running' && (
                                  <span className="text-[#B35B3D] font-medium inline-flex items-center gap-1">
                                    <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                                    绘制中
                                  </span>
                                )}
                                {item.status === 'pending' && <span className="text-[#8C7F74]">排队中</span>}
                                {item.status === 'cancelled' && <span className="text-[#8C7F74]">已取消</span>}
                                {item.status === 'failed' && (
                                  <>
                                    <span className="text-[#A63530] max-w-[140px] truncate" title={item.error ?? ''}>
                                      {item.error || '生成失败'}
                                    </span>
                                    <button
                                      type="button"
                                      onClick={() =>
                                        void handleGenerateSingleAsset(
                                          item.role as MapAssetRole,
                                          item.label,
                                          {
                                            targetId: item.target_id ?? undefined,
                                            floorId: item.floor_id ?? undefined,
                                          },
                                        )
                                      }
                                      className={`min-h-[32px] inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-white border border-[#E4DACB] text-[10px] font-medium text-[#2C2520] cursor-pointer ${FOCUS_RING}`}
                                    >
                                      <RefreshCw className="w-3 h-3" aria-hidden="true" />
                                      <span>单张重画</span>
                                    </button>
                                  </>
                                )}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <div
                    data-testid="world-image-gen-unconfigured-tip"
                    className="rounded-2xl bg-[#FDF6E4]/75 border border-[#EFE0B8] p-4 space-y-2.5 text-xs text-[#6E5320]"
                  >
                    <div className="font-semibold text-[#5E4416] flex items-center gap-1.5">
                      <ImageIcon className="w-4 h-4 shrink-0" aria-hidden="true" />
                      <span>尚未配置生图引擎，当前已启用动态通用简图可直接游玩</span>
                    </div>
                    <p className="leading-relaxed">
                      可前往「生图引擎」配置 NovelAI / 兼容中转 / OpenAI Image 以启用一键批量画图，或一键复制提示词交外部 Agent 生成后上传。
                    </p>
                    <div className="flex flex-wrap gap-2">
                      {onGoToImageGenTab && (
                        <button
                          type="button"
                          onClick={onGoToImageGenTab}
                          className={`min-h-[40px] inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                        >
                          <ImageIcon className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>前往「生图引擎」配置</span>
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => void copyText(externalAgentPrompt, '外部 Agent 提示词')}
                        className={`min-h-[40px] inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-white hover:bg-[#FAF7F2] border border-[#E6D5A8] text-xs font-medium text-[#5E4416] cursor-pointer ${FOCUS_RING}`}
                      >
                        <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>复制外部 Agent 提示词</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* Overview Day / Night Assets + Editable Prompts */}
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-xs font-semibold text-[#2C2520]">L1 世界总览昼 / 夜底图</h4>
                    <button
                      type="button"
                      disabled={savingOverviewPrompts}
                      onClick={() => void handleSaveOverviewPrompts()}
                      className={`min-h-[38px] inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-xs font-medium text-[#534A43] disabled:opacity-50 cursor-pointer ${FOCUS_RING}`}
                    >
                      {savingOverviewPrompts ? (
                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                      ) : (
                        <Save className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>保存总览 Prompt</span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {(
                      [
                        {
                          role: 'town_bg' as const,
                          label: '白天总览底图',
                          url:
                            selectedWorld.map_config?.bg_cleared || selectedWorld.map_config?.bg_mode === 'svg'
                              ? null
                              : selectedWorld.map_config?.bg_image_url,
                          prompt: dayPromptDraft,
                          setPrompt: setDayPromptDraft,
                        },
                        {
                          role: 'town_bg_night' as const,
                          label: '夜晚总览底图',
                          url:
                            selectedWorld.map_config?.bg_cleared || selectedWorld.map_config?.bg_mode === 'svg'
                              ? null
                              : selectedWorld.map_config?.bg_night_image_url,
                          prompt: nightPromptDraft,
                          setPrompt: setNightPromptDraft,
                        },
                      ] as const
                    ).map((card) => {
                      const key = `${card.role}::`;
                      const isBusy =
                        busyAssetKey === key ||
                        busyAssetKey === 'clear:town_bg::' ||
                        busyAssetKey === 'restore:town_bg::';
                      return (
                        <div
                          key={card.role}
                          className="rounded-2xl bg-[#FCFBF8] border border-[#EAE1D3] p-3.5 space-y-2.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-[#2C2520]">{card.label}</span>
                            <span className="text-[10px] text-[#8C7F74]">推荐 1344×768 (16:9)</span>
                          </div>
                          <div className="relative aspect-video rounded-xl overflow-hidden border border-[#E4DACB] bg-[#FAF7F2] flex items-center justify-center">
                            {card.url ? (
                              <button
                                type="button"
                                onClick={() =>
                                  setLightbox({
                                    src: buildApiUrl(card.url!),
                                    alt: card.label,
                                    caption: card.prompt || card.label,
                                  })
                                }
                                className={`w-full h-full block cursor-zoom-in ${FOCUS_RING}`}
                              >
                                <img
                                  src={buildApiUrl(card.url)}
                                  alt={card.label}
                                  className="w-full h-full object-cover"
                                />
                              </button>
                            ) : (
                              <span className="text-xs text-[#8C7F74]">当前使用动态通用简图 SVG</span>
                            )}
                          </div>
                          <textarea
                            rows={2}
                            spellCheck={false}
                            aria-label={`${card.label} 英文 Prompt`}
                            value={card.prompt}
                            onChange={(e) => card.setPrompt(e.target.value)}
                            placeholder="no humans, bird's-eye view diorama map..."
                            className="w-full px-2.5 py-1.5 rounded-xl bg-white border border-[#E4DACB] font-mono text-[11px] text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                          />
                          <div className="flex flex-wrap items-center gap-1.5">
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => triggerAssetUpload({ role: card.role, label: card.label })}
                              className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-[11px] font-medium text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                            >
                              <Upload className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                              <span>上传图片</span>
                            </button>
                            <button
                              type="button"
                              disabled={isBusy || !imageGenReady}
                              title={!imageGenReady ? '请先在「生图引擎」配置生图后端' : undefined}
                              onClick={() =>
                                void handleGenerateSingleAsset(card.role, card.label, {
                                  prompt: card.prompt,
                                })
                              }
                              className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-[#FCEEE8] hover:bg-[#F7DFD3] border border-[#E8BFA9] text-[11px] font-semibold text-[#A24E32] disabled:opacity-45 cursor-pointer ${FOCUS_RING}`}
                            >
                              {isBusy ? (
                                <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                              ) : (
                                <Wand2 className="w-3 h-3" aria-hidden="true" />
                              )}
                              <span>AI 生成/重画</span>
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                void copyText(
                                  card.prompt.trim() ||
                                    `no humans, masterpiece, best quality, ${metaVisualStyle || activeThemeMeta.defaultVisualStyle}, bird's-eye view top-down diorama map of ${selectedWorld.name}, no text, no labels, no watermark, no ui`,
                                  `${card.label} Prompt`,
                                )
                              }
                              className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-[11px] text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                            >
                              <Copy className="w-3 h-3" aria-hidden="true" />
                              <span>复制 Prompt</span>
                            </button>
                            <button
                              type="button"
                              disabled={isBusy || !worldDetailReady}
                              onClick={() => requestClearAsset(card.role, '总览昼夜底图')}
                              className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-[11px] text-[#A63530] cursor-pointer ${FOCUS_RING}`}
                            >
                              <Trash2 className="w-3 h-3" aria-hidden="true" />
                              <span>清空昼夜底图</span>
                            </button>
                            {isBuiltinTideTown && card.role === 'town_bg' && (
                              <button
                                type="button"
                                disabled={isBusy || !worldDetailReady}
                                onClick={() => requestRestorePresetAsset('town_bg', '潮汐小镇总览')}
                                className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-[#EEF5F0] hover:bg-[#E1EFE6] border border-[#CFE3D6] text-[11px] font-medium text-[#355A44] cursor-pointer ${FOCUS_RING}`}
                              >
                                <RotateCcw className="w-3 h-3" aria-hidden="true" />
                                <span>恢复预设</span>
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Per-Place Floorplans & Room Backgrounds */}
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-xs font-semibold text-[#2C2520]">
                      L2 楼层平面图与房间背景图
                    </h4>
                    <div className="flex flex-wrap gap-1.5">
                      {selectedWorld.places.map((pl) => (
                        <button
                          key={pl.id}
                          type="button"
                          aria-pressed={currentPlace?.id === pl.id}
                          onClick={() => setSelectedPlaceId(pl.id)}
                          className={`min-h-[36px] px-2.5 py-1 rounded-xl border text-[11px] font-medium cursor-pointer ${FOCUS_RING} ${
                            currentPlace?.id === pl.id
                              ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#A24E32] font-semibold'
                              : 'bg-[#FAF7F2] border-[#E4DACB] text-[#534A43]'
                          }`}
                        >
                          {pl.name}
                        </button>
                      ))}
                    </div>
                  </div>

                  {currentPlace && (
                    <div className="space-y-4">
                      {/* Floorplans */}
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        {(currentPlace.floors ?? [{ id: '1f', name: '一楼', sort_order: 1, image_url: null, has_preset: false, bg_mode: 'svg' as const }]).map(
                          (fl) => {
                            const key = `place_floorplan:${currentPlace.id}:${fl.id}`;
                            const isBusy =
                              busyAssetKey === key ||
                              busyAssetKey === `restore:place_floorplan:${currentPlace.id}:${fl.id}`;
                            const imgUrl = fl.bg_cleared || fl.bg_mode === 'svg' ? null : fl.image_url;
                            const flPrompt = fl.floorplan_prompt ?? '';
                            return (
                              <div
                                key={fl.id}
                                className="rounded-2xl bg-[#FCFBF8] border border-[#EAE1D3] p-3.5 space-y-2.5"
                              >
                                <div className="flex items-center justify-between gap-2 text-xs">
                                  <span className="font-semibold text-[#2C2520]">
                                    平面图 · {currentPlace.name} · {fl.name} ({fl.id})
                                  </span>
                                </div>
                                <div className="relative aspect-video rounded-xl overflow-hidden border border-[#E4DACB] bg-[#FAF7F2] flex items-center justify-center">
                                  {imgUrl ? (
                                    <button
                                      type="button"
                                      onClick={() =>
                                        setLightbox({
                                          src: buildApiUrl(imgUrl),
                                          alt: `${currentPlace.name} ${fl.name}平面图`,
                                          caption: flPrompt || `${currentPlace.name} · ${fl.name}`,
                                        })
                                      }
                                      className={`w-full h-full block cursor-zoom-in ${FOCUS_RING}`}
                                    >
                                      <img
                                        src={buildApiUrl(imgUrl)}
                                        alt={`${currentPlace.name} ${fl.name}平面图`}
                                        className="w-full h-full object-cover"
                                      />
                                    </button>
                                  ) : (
                                    <span className="text-xs text-[#8C7F74]">动态平面简图 SVG</span>
                                  )}
                                </div>
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <button
                                    type="button"
                                    disabled={isBusy}
                                    onClick={() =>
                                      triggerAssetUpload({
                                        role: 'place_floorplan',
                                        targetId: currentPlace.id,
                                        floorId: fl.id,
                                        label: `${currentPlace.name} · ${fl.name}平面图`,
                                      })
                                    }
                                    className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-[11px] text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                                  >
                                    <Upload className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                                    <span>上传</span>
                                  </button>
                                  <button
                                    type="button"
                                    disabled={isBusy || !imageGenReady}
                                    onClick={() =>
                                      void handleGenerateSingleAsset(
                                        'place_floorplan',
                                        `${currentPlace.name} · ${fl.name}平面图`,
                                        { targetId: currentPlace.id, floorId: fl.id, prompt: flPrompt },
                                      )
                                    }
                                    className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-[#FCEEE8] hover:bg-[#F7DFD3] border border-[#E8BFA9] text-[11px] font-semibold text-[#A24E32] disabled:opacity-45 cursor-pointer ${FOCUS_RING}`}
                                  >
                                    {isBusy ? (
                                      <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                                    ) : (
                                      <Wand2 className="w-3 h-3" aria-hidden="true" />
                                    )}
                                    <span>AI 重画</span>
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() =>
                                      void copyText(
                                        flPrompt.trim() ||
                                          `no humans, 2D top-down architectural cutaway floorplan of ${currentPlace.name} ${fl.id}, ${metaVisualStyle || activeThemeMeta.defaultVisualStyle}, no text, no labels, no watermark, no ui`,
                                        '楼层平面图 Prompt',
                                      )
                                    }
                                    className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-[11px] text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                                  >
                                    <Copy className="w-3 h-3" aria-hidden="true" />
                                    <span>复制 Prompt</span>
                                  </button>
                                  <button
                                    type="button"
                                    disabled={isBusy || !worldDetailReady}
                                    onClick={() =>
                                      requestClearAsset(
                                        'place_floorplan',
                                        `${currentPlace.name} · ${fl.name}平面图`,
                                        { targetId: currentPlace.id, floorId: fl.id },
                                      )
                                    }
                                    className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-[11px] text-[#A63530] cursor-pointer ${FOCUS_RING}`}
                                  >
                                    <Trash2 className="w-3 h-3" aria-hidden="true" />
                                    <span>清除</span>
                                  </button>
                                  {isBuiltinTideTown && fl.has_preset && (
                                    <button
                                      type="button"
                                      disabled={isBusy || !worldDetailReady}
                                      onClick={() =>
                                        requestRestorePresetAsset(
                                          'place_floorplan',
                                          `${currentPlace.name} · ${fl.name}平面图`,
                                          { targetId: currentPlace.id, floorId: fl.id },
                                        )
                                      }
                                      className={`min-h-[38px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-[#EEF5F0] hover:bg-[#E1EFE6] border border-[#CFE3D6] text-[11px] text-[#355A44] cursor-pointer ${FOCUS_RING}`}
                                    >
                                      <RotateCcw className="w-3 h-3" aria-hidden="true" />
                                      <span>恢复预设</span>
                                    </button>
                                  )}
                                </div>
                              </div>
                            );
                          },
                        )}
                      </div>

                      {/* Room Backgrounds */}
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                        {currentPlace.rooms.map((rm) => {
                          const key = `room_bg:${rm.id}:`;
                          const isBusy = busyAssetKey === key;
                          const rmPrompt = rm.bg_prompt ?? '';
                          return (
                            <div
                              key={rm.id}
                              className="rounded-2xl bg-[#FCFBF8] border border-[#EAE1D3] p-3 space-y-2"
                            >
                              <div className="flex items-center justify-between gap-2 text-xs">
                                <span className="font-semibold text-[#2C2520] truncate">{rm.name}</span>
                                <span className="text-[10px] font-mono text-[#8C7F74] shrink-0">
                                  {rm.floor_id || '1f'}
                                </span>
                              </div>
                              <div className="relative aspect-[3/2] rounded-xl overflow-hidden border border-[#E4DACB] bg-[#FAF7F2] flex items-center justify-center">
                                {rm.bg_image_url ? (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setLightbox({
                                        src: buildApiUrl(rm.bg_image_url!),
                                        alt: `${rm.name}背景图`,
                                        caption: rmPrompt || rm.name,
                                      })
                                    }
                                    className={`w-full h-full block cursor-zoom-in group ${FOCUS_RING}`}
                                  >
                                    <img
                                      src={buildApiUrl(rm.bg_image_url)}
                                      alt={`${rm.name}背景图`}
                                      className="w-full h-full object-cover"
                                    />
                                    <span className="absolute bottom-1.5 right-1.5 px-1.5 py-0.5 rounded bg-black/55 text-white text-[10px] inline-flex items-center gap-0.5">
                                      <Eye className="w-3 h-3" aria-hidden="true" />
                                      <span>大图</span>
                                    </span>
                                  </button>
                                ) : (
                                  <span className="text-[11px] text-[#8C7F74]">未设置房间背景图</span>
                                )}
                              </div>
                              <div className="flex flex-wrap items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() =>
                                    triggerAssetUpload({
                                      role: 'room_bg',
                                      targetId: rm.id,
                                      label: `${rm.name}背景图`,
                                    })
                                  }
                                  className={`min-h-[36px] inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-[11px] text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                                >
                                  <Upload className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                                  <span>上传</span>
                                </button>
                                <button
                                  type="button"
                                  disabled={isBusy || !imageGenReady}
                                  onClick={() =>
                                    void handleGenerateSingleAsset('room_bg', `${rm.name}背景图`, {
                                      targetId: rm.id,
                                      prompt: rmPrompt,
                                    })
                                  }
                                  className={`min-h-[36px] inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#FCEEE8] hover:bg-[#F7DFD3] border border-[#E8BFA9] text-[11px] font-semibold text-[#A24E32] disabled:opacity-45 cursor-pointer ${FOCUS_RING}`}
                                >
                                  {isBusy ? (
                                    <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                                  ) : (
                                    <Wand2 className="w-3 h-3" aria-hidden="true" />
                                  )}
                                  <span>AI 画图</span>
                                </button>
                                <button
                                  type="button"
                                  onClick={() =>
                                    void copyText(
                                      rmPrompt.trim() ||
                                        `no humans, masterpiece, best quality, ${metaVisualStyle || activeThemeMeta.defaultVisualStyle}, interior scene of ${rm.name}, wide landscape view, no text, no labels, no watermark, no ui`,
                                      `${rm.name} Prompt`,
                                    )
                                  }
                                  className={`min-h-[36px] inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-[11px] text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                                >
                                  <Copy className="w-3 h-3" aria-hidden="true" />
                                  <span>Prompt</span>
                                </button>
                                {rm.bg_image_url && (
                                  <button
                                    type="button"
                                    disabled={isBusy}
                                    onClick={() =>
                                      void handleClearAsset('room_bg', `${rm.name}背景图`, {
                                        targetId: rm.id,
                                      })
                                    }
                                    className={`min-h-[36px] inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-[11px] text-[#A63530] cursor-pointer ${FOCUS_RING}`}
                                  >
                                    <Trash2 className="w-3 h-3" aria-hidden="true" />
                                    <span>清除</span>
                                  </button>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              </div>
          </section>
        </>
      ) : null}

      {/* Create / Import New World 3-Step Modal Wizard */}
      <WorldWizardDialog
        open={wizardOpen}
        onClose={() => setWizardOpen(false)}
        onGoToImageGenTab={onGoToImageGenTab}
        onWorldCreated={(world, activated) => {
          void fetchWorldList(world.id);
          if (activated) {
            setActiveWorldId(world.id);
          }
          setSelectedWorldId(world.id);
        }}
      />

      {/* Unified ConfirmDialog for World Activate / Delete & Place/Room Delete */}
      <ConfirmDialog
        open={confirmAction !== null}
        title={
          confirmAction?.kind === 'activate-world'
            ? `切换到世界「${confirmAction.world.name}」`
            : confirmAction?.kind === 'delete-world'
              ? `删除世界「${confirmAction.world.name}」`
              : confirmAction?.kind === 'delete-place'
                ? `删除场所「${confirmAction.place.name}」`
                : confirmAction?.kind === 'delete-room'
                  ? `删除房间「${confirmAction.room.name}」`
                  : '确认操作'
        }
        description={
          confirmAction?.kind === 'activate-world'
            ? `确定切换至「${confirmAction.world.name}」吗？系统将完整保留旧世界的历史记录、世界书与角色房间档案，并重新编排今日未锁定日程以适配新世界地图。`
            : confirmAction?.kind === 'delete-world'
              ? `确定永久删除自定义世界「${confirmAction.world.name}」及其专属底图资产吗？此操作无法撤销。`
              : confirmAction?.kind === 'delete-place'
                ? `确定删除场所「${confirmAction.place.name}」及其下的所有房间吗？`
                : confirmAction?.kind === 'delete-room'
                  ? `确定删除房间「${confirmAction.room.name}」吗？`
                  : ''
        }
        confirmLabel={confirmAction?.kind === 'activate-world' ? '确认切换' : '确认删除'}
        cancelLabel="取消"
        danger={confirmAction?.kind !== 'activate-world'}
        busy={confirmBusy}
        testId="world-confirm-dialog"
        confirmTestId="world-confirm-ok-btn"
        cancelTestId="world-confirm-cancel-btn"
        onCancel={() => setConfirmAction(null)}
        onConfirm={() => void executeConfirmAction()}
      />

      {/* Destructive cleanup of custom / AI generated town bg & floorplan files (never window.confirm) */}
      <dialog
        ref={destroyAssetDialogRef}
        data-testid="world-bg-destructive-confirm-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={destroyAssetTitleId}
        aria-describedby={destroyAssetDescId}
        onCancel={(e) => {
          e.preventDefault();
          if (!destroyAssetBusy) setDestroyAssetConfirm(null);
        }}
        {...({ closedby: destroyAssetBusy ? 'none' : 'any' } as Record<string, string>)}
        className="tide-confirm-dialog"
      >
        {destroyAssetConfirm && (
          <div className="p-5 sm:p-6 space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-start gap-3 min-w-0">
                <div className="w-9 h-9 rounded-2xl flex items-center justify-center shrink-0 border bg-[#FDF0EF] border-[#F3C4C1] text-[#A63530]">
                  <Trash2 className="w-4 h-4" aria-hidden="true" />
                </div>
                <div className="min-w-0 space-y-1">
                  <h2
                    id={destroyAssetTitleId}
                    className="text-sm sm:text-base font-bold text-[#2C2520] break-words"
                  >
                    {DESTROY_ASSET_CONFIRM_COPY[destroyAssetConfirm.kind].title}
                  </h2>
                  <p
                    id={destroyAssetDescId}
                    className="text-xs text-[#5C5148] leading-relaxed break-words"
                  >
                    {DESTROY_ASSET_CONFIRM_COPY[destroyAssetConfirm.kind].description}
                  </p>
                  <p className="text-[11px] text-[#8C7F74] break-words">
                    所属世界：{destroyAssetConfirm.worldName}
                  </p>
                  <p className="text-[11px] text-[#8C7F74] break-words">
                    目标：{destroyAssetConfirm.label}
                  </p>
                </div>
              </div>
              <button
                type="button"
                disabled={destroyAssetBusy}
                onClick={() => setDestroyAssetConfirm(null)}
                aria-label="关闭确认框"
                className={`min-w-7 min-h-7 inline-flex items-center justify-center p-1.5 rounded-lg text-[#8C7F74] hover:bg-[#F4EFE6] hover:text-[#2C2520] disabled:opacity-50 shrink-0 cursor-pointer ${FOCUS_RING}`}
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>
            <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
              <button
                type="button"
                data-testid="world-bg-confirm-cancel-btn"
                autoFocus
                disabled={destroyAssetBusy}
                onClick={() => setDestroyAssetConfirm(null)}
                className={`px-3.5 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-xs font-medium text-[#534A43] disabled:opacity-50 transition-colors cursor-pointer ${FOCUS_RING}`}
              >
                取消
              </button>
              <button
                type="button"
                data-testid="world-bg-confirm-proceed-btn"
                disabled={destroyAssetBusy}
                onClick={() => void runDestroyAssetConfirm()}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-white text-xs font-semibold shadow-xs disabled:opacity-60 transition-colors cursor-pointer bg-[#A63530] hover:bg-[#8E2A26] ${FOCUS_RING}`}
              >
                {destroyAssetBusy && <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />}
                <span>{DESTROY_ASSET_CONFIRM_COPY[destroyAssetConfirm.kind].confirmLabel}</span>
              </button>
            </div>
          </div>
        )}
      </dialog>

      <ImageLightbox
        src={lightbox?.src ?? null}
        alt={lightbox?.alt ?? ''}
        caption={lightbox?.caption}
        onClose={() => setLightbox(null)}
      />
    </div>
  );
}
