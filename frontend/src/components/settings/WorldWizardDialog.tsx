import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type SyntheticEvent,
} from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  FileJson,
  FileUp,
  Image as ImageIcon,
  Layers,
  Loader2,
  MapPin,
  Palette,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wand2,
  X,
} from 'lucide-react';
import { buildApiUrl, getApiBase } from '../../lib/api';
import { imageGenApi } from '../../lib/imageGenApi';
import type {
  RoomRole,
  WorldAssetJob,
  WorldDetail,
  WorldImportResult,
  WorldPackDraft,
  WorldPackFloor,
  WorldPackPlace,
  WorldPackRoom,
  WorldThemeKey,
} from '../../lib/types';
import { normalizeWorldAssetJob, worldApi } from '../../lib/worldApi';
import {
  RECOMMENDED_WORLD_PROMPT_CHARS,
  WORLD_CONCEPT_PRESETS,
  WORLD_PACK_FORMAT,
  WORLD_PACK_SCHEMA_VERSION,
  buildExternalAgentPromptTemplate,
  clampMapCoord,
  createStarterWorldPack,
  isImageGenConfigReady,
  sanitizeWorldSlug,
  summarizeWorldPack,
  validateWorldPackClient,
  type WorldPackValidationIssue,
} from '../../lib/worldPackHelpers';
import {
  PLACE_CATEGORY_OPTIONS,
  ROOM_ROLE_OPTIONS,
  WORLD_THEMES,
  resolveWorldThemeKey,
} from '../../lib/worldThemes';
import { townWs } from '../../lib/ws';
import { useAppStore } from '../../stores/appStore';

export interface WorldWizardDialogProps {
  open: boolean;
  onClose: () => void;
  onWorldCreated?: (world: WorldDetail, activated: boolean) => void;
  onGoToImageGenTab?: () => void;
}

type WizardStep = 1 | 2 | 3;
type CreateMode = 'ai' | 'import' | 'starter';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_CLS =
  'w-full min-h-[44px] px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';
const TEXTAREA_CLS =
  'w-full px-3 py-2.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] placeholder:text-[#9C8F84] leading-relaxed resize-y focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';

function normalizeDraftForEditing(raw: WorldPackDraft): WorldPackDraft {
  const themeKey = resolveWorldThemeKey(raw.world?.theme_key);
  const places: WorldPackPlace[] = (Array.isArray(raw.places) ? raw.places : []).map((pl, pIdx) => {
    const floors: WorldPackFloor[] =
      Array.isArray(pl.floors) && pl.floors.length > 0
        ? pl.floors.map((fl, fIdx) => ({
            id: fl.id || `${fIdx + 1}f`,
            name: fl.name || `${fIdx + 1}楼`,
            sort_order: fl.sort_order ?? fIdx + 1,
            floorplan_asset: fl.floorplan_asset ?? null,
            floorplan_prompt: fl.floorplan_prompt ?? '',
          }))
        : [{ id: '1f', name: '一楼', sort_order: 1, floorplan_asset: null, floorplan_prompt: '' }];

    const defaultFloorId = floors[0]?.id ?? '1f';
    const rooms: WorldPackRoom[] = (Array.isArray(pl.rooms) ? pl.rooms : []).map((rm, rIdx) => {
      const role = (rm.room_role ?? 'general') as RoomRole;
      return {
        id: rm.id || `${pl.id || `place_${pIdx + 1}`}_room_${rIdx + 1}`,
        floor_id: rm.floor_id && floors.some((f) => f.id === rm.floor_id) ? rm.floor_id : defaultFloorId,
        name: rm.name || `房间 ${rIdx + 1}`,
        description: rm.description ?? '',
        room_role: role,
        auto_schedule_excluded: role === 'private_excluded' ? true : Boolean(rm.auto_schedule_excluded),
        room_x: clampMapCoord(rm.room_x, 0, 100, 50),
        room_y: clampMapCoord(rm.room_y, 0, 100, 50),
        icon: rm.icon ?? null,
        sort_order: rm.sort_order ?? rIdx + 1,
        enabled: rm.enabled !== false,
        bg_asset: rm.bg_asset ?? null,
        bg_prompt: rm.bg_prompt ?? '',
      };
    });

    return {
      id: pl.id || `place_${pIdx + 1}`,
      name: pl.name || `场所 ${pIdx + 1}`,
      description: pl.description ?? '',
      category: pl.category || (pIdx === 0 ? 'residential' : 'public'),
      map_x: clampMapCoord(pl.map_x, 0, 100, 50),
      map_y: clampMapCoord(pl.map_y, 0, 100, 50),
      icon: pl.icon ?? null,
      sort_order: pl.sort_order ?? pIdx + 1,
      enabled: pl.enabled !== false,
      cover_asset: pl.cover_asset ?? null,
      cover_prompt: pl.cover_prompt ?? '',
      floors,
      rooms,
    };
  });

  return {
    format: WORLD_PACK_FORMAT,
    schema_version: WORLD_PACK_SCHEMA_VERSION,
    world: {
      id: raw.world?.id || `world_${Date.now().toString(36).slice(-5)}`,
      name: raw.world?.name || '我的新世界',
      badge_char: raw.world?.badge_char || (raw.world?.name || '世').slice(0, 1),
      subtitle: raw.world?.subtitle ?? '',
      genre_style: raw.world?.genre_style ?? themeKey,
      theme_key: themeKey,
      world_prompt: raw.world?.world_prompt ?? '',
      visual_style_prompt: raw.world?.visual_style_prompt ?? '',
      map_negative_prompt: raw.world?.map_negative_prompt ?? '',
      home_place_id: raw.world?.home_place_id ?? places[0]?.id ?? null,
      default_spawn_room_id:
        raw.world?.default_spawn_room_id ?? places[0]?.rooms[0]?.id ?? null,
      user_bedroom_room_id: raw.world?.user_bedroom_room_id ?? null,
      time_of_day_override: raw.world?.time_of_day_override ?? null,
      rules: raw.world?.rules ?? {},
    },
    overview: {
      day_asset: raw.overview?.day_asset ?? null,
      night_asset: raw.overview?.night_asset ?? null,
      day_prompt: raw.overview?.day_prompt ?? '',
      night_prompt: raw.overview?.night_prompt ?? '',
    },
    places,
    worldbook_entries: Array.isArray(raw.worldbook_entries) ? raw.worldbook_entries : [],
  };
}

function isJobActive(job: WorldAssetJob | null): boolean {
  return Boolean(job && (job.status === 'pending' || job.status === 'running'));
}

export function WorldWizardDialog({
  open,
  onClose,
  onWorldCreated,
  onGoToImageGenTab,
}: WorldWizardDialogProps) {
  const navigate = useNavigate();
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const loadWorlds = useAppStore((s) => s.loadWorlds);
  const setActiveWorld = useAppStore((s) => s.setActiveWorld);
  const loadBootstrap = useAppStore((s) => s.loadBootstrap);
  const refreshWorld = useAppStore((s) => s.refreshWorld);

  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const stepHeadingRef = useRef<HTMLHeadingElement | null>(null);
  const importFileInputRef = useRef<HTMLInputElement | null>(null);
  const closingByPropRef = useRef(false);
  const busyRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const idPrefix = useId();
  const titleId = `${idPrefix}-title`;

  const [step, setStep] = useState<WizardStep>(1);
  const [mode, setMode] = useState<CreateMode>('ai');

  // Mode A: AI Planner state
  const [aiConcept, setAiConcept] = useState('');
  const [aiThemeKey, setAiThemeKey] = useState<WorldThemeKey>('warm_paper');
  const [aiStyleHint, setAiStyleHint] = useState('');
  const [aiPlaceCount, setAiPlaceCount] = useState(4);
  const [planningAi, setPlanningAi] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  // Mode B: Import pack state
  const [importFile, setImportFile] = useState<File | null>(null);
  const [importJsonText, setImportJsonText] = useState('');
  const [importDragActive, setImportDragActive] = useState(false);
  const [dryRunning, setDryRunning] = useState(false);
  const [dryRunResult, setDryRunResult] = useState<WorldImportResult | null>(null);
  const [importClientErrors, setImportClientErrors] = useState<WorldPackValidationIssue[]>([]);
  const [importSourceKind, setImportSourceKind] = useState<'draft' | 'zip'>('draft');

  // Mode C: Starter template state
  const [starterName, setStarterName] = useState('');
  const [starterBadge, setStarterBadge] = useState('');
  const [starterTheme, setStarterTheme] = useState<WorldThemeKey>('warm_paper');
  const [starterWorldPrompt, setStarterWorldPrompt] = useState('');
  const [starterHomeName, setStarterHomeName] = useState('主居所');
  const [starterPublicName, setStarterPublicName] = useState('中心广场');

  // Step 2: Editable Draft
  const [draft, setDraft] = useState<WorldPackDraft | null>(null);
  const [expandedPlaceIds, setExpandedPlaceIds] = useState<Record<string, boolean>>({});
  const [expandedPrompts, setExpandedPrompts] = useState<Record<string, boolean>>({});
  const [step2Errors, setStep2Errors] = useState<WorldPackValidationIssue[]>([]);

  // Step 3: Commit & Asset Generation
  const [activateOnCreate, setActivateOnCreate] = useState(true);
  const [creatingWorld, setCreatingWorld] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [createdWorld, setCreatedWorld] = useState<WorldDetail | null>(null);
  const [createdActivated, setCreatedActivated] = useState(false);
  const [imageGenChecked, setImageGenChecked] = useState(false);
  const [imageGenReady, setImageGenReady] = useState(false);
  const [assetJob, setAssetJob] = useState<WorldAssetJob | null>(null);
  const [startingBatchGen, setStartingBatchGen] = useState(false);
  const [cancellingJob, setCancellingJob] = useState(false);
  const [retryingItemIdx, setRetryingItemIdx] = useState<number | null>(null);

  const busy = planningAi || dryRunning || creatingWorld;
  busyRef.current = busy;

  const resetWizardState = useCallback(() => {
    setStep(1);
    setMode('ai');
    setAiConcept('');
    setAiThemeKey('warm_paper');
    setAiStyleHint('');
    setAiPlaceCount(4);
    setPlanningAi(false);
    setAiError(null);
    setImportFile(null);
    setImportJsonText('');
    setImportDragActive(false);
    setDryRunning(false);
    setDryRunResult(null);
    setImportClientErrors([]);
    setImportSourceKind('draft');
    setStarterName('');
    setStarterBadge('');
    setStarterTheme('warm_paper');
    setStarterWorldPrompt('');
    setStarterHomeName('主居所');
    setStarterPublicName('中心广场');
    setDraft(null);
    setExpandedPlaceIds({});
    setExpandedPrompts({});
    setStep2Errors([]);
    setActivateOnCreate(true);
    setCreatingWorld(false);
    setCreateError(null);
    setCreatedWorld(null);
    setCreatedActivated(false);
    setAssetJob(null);
    setStartingBatchGen(false);
    setCancellingJob(false);
    setRetryingItemIdx(null);
  }, []);

  // Open / close native modal <dialog>
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      resetWizardState();
      dialog.showModal();
    } else if (!open && dialog.open) {
      closingByPropRef.current = true;
      dialog.close('');
    }
  }, [open, resetWizardState]);

  // Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || typeof HTMLDialogElement === 'undefined' || 'closedBy' in HTMLDialogElement.prototype) {
      return;
    }
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = dialog.open && !busyRef.current && isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (dialog.open && !busyRef.current && pressedOutside && isOutside(e)) {
        dialog.close('');
      }
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  // Probe image-gen readiness when wizard opens
  useEffect(() => {
    if (!open) return;
    let active = true;
    setImageGenChecked(false);
    void imageGenApi
      .getConfig()
      .then((cfg) => {
        if (!active) return;
        setImageGenReady(isImageGenConfigReady(cfg));
        setImageGenChecked(true);
      })
      .catch(() => {
        if (!active) return;
        setImageGenReady(false);
        setImageGenChecked(true);
      });
    return () => {
      active = false;
    };
  }, [open]);

  // Move keyboard focus to new step heading when step changes
  useEffect(() => {
    if (!open) return;
    const raf = window.requestAnimationFrame(() => {
      stepHeadingRef.current?.focus();
    });
    return () => window.cancelAnimationFrame(raf);
  }, [open, step]);

  // Subscribe to WS world.asset_job_update + poll fallback while Step 3 batch job is running
  useEffect(() => {
    if (!open || !createdWorld) return;
    const wid = createdWorld.id;
    const unsub = townWs.subscribeTypes(['world.asset_job_update'], (msg) => {
      const payload = (msg.payload ?? msg) as Record<string, unknown>;
      if (String(payload.world_id ?? '') !== wid) return;
      setAssetJob(normalizeWorldAssetJob(payload));
    });
    return () => {
      unsub();
    };
  }, [open, createdWorld]);

  const createdWorldId = createdWorld?.id ?? null;
  const activeAssetJobId = assetJob?.job_id ?? null;
  const isAssetJobActive = isJobActive(assetJob);

  useEffect(() => {
    if (!open || !createdWorldId || !activeAssetJobId || !isAssetJobActive) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void worldApi
        .getAssetJob(createdWorldId, activeAssetJobId)
        .then((nextJob) => {
          if (!cancelled) setAssetJob(nextJob);
        })
        .catch(() => {
          // ignore transient poll failures
        });
    }, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, createdWorldId, activeAssetJobId, isAssetJobActive]);

  const handleDialogCancel = (e: SyntheticEvent<HTMLDialogElement>) => {
    if (busyRef.current) {
      e.preventDefault();
    }
  };

  const handleDialogClose = () => {
    const dialog = dialogRef.current;
    if (dialog) dialog.returnValue = '';
    if (closingByPropRef.current) {
      closingByPropRef.current = false;
      return;
    }
    onCloseRef.current();
  };

  const requestClose = () => {
    if (busyRef.current) return;
    dialogRef.current?.close('');
  };

  const enterStep2WithDraft = (nextDraft: WorldPackDraft) => {
    const normalized = normalizeDraftForEditing(nextDraft);
    setDraft(normalized);
    setImportSourceKind('draft');
    setStep2Errors([]);
    const initialExpanded: Record<string, boolean> = {};
    if (normalized.places[0]) {
      initialExpanded[normalized.places[0].id] = true;
    }
    setExpandedPlaceIds(initialExpanded);
    setStep(2);
  };

  // --- Mode A: AI Plan ---
  const handleRunAiPlan = async () => {
    const concept = aiConcept.trim();
    if (!concept) {
      setAiError('请先输入你的世界观想法，或点击上方灵感胶囊快速填入');
      return;
    }
    setPlanningAi(true);
    setAiError(null);
    try {
      const planned = await worldApi.aiPlanWorld({
        concept,
        theme_key: aiThemeKey,
        visual_style_hint: aiStyleHint.trim() || undefined,
        place_count: aiPlaceCount,
        language: 'zh',
      });
      pushToast({ type: 'success', message: `AI 已生成「${planned.world?.name || '新世界'}」方案，可微调后创建` });
      enterStep2WithDraft(planned);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'AI 规划世界失败，请检查模型配置后重试';
      setAiError(msg);
      pushApiError(err, 'AI 生成世界方案失败');
    } finally {
      setPlanningAi(false);
    }
  };

  // --- Mode B: Import File / JSON ---
  const handleImportFileSelected = async (file: File | null) => {
    setDryRunResult(null);
    setImportClientErrors([]);
    if (!file) {
      setImportFile(null);
      return;
    }
    const lowerName = file.name.toLowerCase();
    if (!lowerName.endsWith('.json') && !lowerName.endsWith('.zip')) {
      setImportClientErrors([{ path: 'file', message: '仅支持上传 .json 或 .zip 格式的地图包文件' }]);
      return;
    }
    setImportFile(file);
    if (lowerName.endsWith('.json')) {
      try {
        const text = await file.text();
        setImportJsonText(text);
        const check = validateWorldPackClient(text);
        setImportClientErrors(check.errors);
      } catch {
        setImportClientErrors([{ path: 'file', message: '读取 JSON 文件内容失败' }]);
      }
    }
  };

  const handleFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    e.target.value = '';
    void handleImportFileSelected(file);
  };

  const handleDropZoneDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setImportDragActive(false);
    const file = e.dataTransfer.files?.[0] ?? null;
    if (file) {
      void handleImportFileSelected(file);
    }
  };

  const isSelectedZipFile = Boolean(importFile && importFile.name.toLowerCase().endsWith('.zip'));

  const handleDryRunImport = async () => {
    setDryRunResult(null);
    setImportClientErrors([]);

    if (isSelectedZipFile && importFile) {
      setDryRunning(true);
      try {
        const res = await worldApi.importWorldFile(importFile, { dry_run: true });
        setDryRunResult(res);
        if (res.valid) {
          pushToast({ type: 'success', message: 'ZIP 地图包预检通过，可直接导入创建' });
        }
      } catch (err) {
        pushApiError(err, 'ZIP 地图包预检失败');
      } finally {
        setDryRunning(false);
      }
      return;
    }

    const rawText = importJsonText.trim();
    if (!rawText) {
      setImportClientErrors([{ path: '$', message: '请先选择 .json / .zip 文件，或粘贴 JSON 地图包内容' }]);
      return;
    }
    const clientCheck = validateWorldPackClient(rawText);
    if (!clientCheck.valid || !clientCheck.parsed) {
      setImportClientErrors(clientCheck.errors);
      return;
    }

    setDryRunning(true);
    try {
      const res = await worldApi.importWorldJson(clientCheck.parsed as unknown as WorldPackDraft, {
        dry_run: true,
      });
      setDryRunResult(res);
      if (res.valid) {
        pushToast({ type: 'success', message: 'JSON 地图包服务端预检通过' });
      }
    } catch (err) {
      pushApiError(err, 'JSON 地图包预检失败');
    } finally {
      setDryRunning(false);
    }
  };

  const handleProceedFromImport = (goToStep2: boolean) => {
    if (isSelectedZipFile && importFile) {
      setImportSourceKind('zip');
      setDraft(null);
      setCreateError(null);
      setStep(3);
      return;
    }
    const check = validateWorldPackClient(importJsonText);
    if (!check.valid || !check.parsed) {
      setImportClientErrors(check.errors);
      return;
    }
    const normalized = normalizeDraftForEditing(check.parsed as unknown as WorldPackDraft);
    if (goToStep2) {
      enterStep2WithDraft(normalized);
    } else {
      setDraft(normalized);
      setImportSourceKind('draft');
      setCreateError(null);
      setStep(3);
    }
  };

  // --- Mode C: Starter Template ---
  const handleCreateStarterDraft = () => {
    const name = starterName.trim() || '我的新世界';
    const starter = createStarterWorldPack({
      name,
      badgeChar: starterBadge.trim() || undefined,
      themeKey: starterTheme,
      worldPrompt: starterWorldPrompt,
      homePlaceName: starterHomeName.trim() || '主居所',
      publicPlaceName: starterPublicName.trim() || '中心广场',
    });
    enterStep2WithDraft(starter as unknown as WorldPackDraft);
  };

  // --- Step 2 Draft Mutators ---
  const updateDraftWorld = (patch: Partial<WorldPackDraft['world']>) => {
    setDraft((prev) => (prev ? { ...prev, world: { ...prev.world, ...patch } } : prev));
  };

  const updateDraftOverview = (patch: Partial<NonNullable<WorldPackDraft['overview']>>) => {
    setDraft((prev) =>
      prev ? { ...prev, overview: { ...(prev.overview ?? {}), ...patch } } : prev,
    );
  };

  const updatePlaceAt = (placeIdx: number, updater: (p: WorldPackPlace) => WorldPackPlace) => {
    setDraft((prev) => {
      if (!prev) return prev;
      const nextPlaces = prev.places.map((p, idx) => (idx === placeIdx ? updater(p) : p));
      return { ...prev, places: nextPlaces };
    });
  };

  const handleAddDraftPlace = () => {
    setDraft((prev) => {
      if (!prev) return prev;
      const seq = prev.places.length + 1;
      const pid = sanitizeWorldSlug(`place_${seq}_${Date.now().toString(36).slice(-3)}`, `place_${seq}`);
      const rid = `${pid}_main`;
      const nextPlace: WorldPackPlace = {
        id: pid,
        name: `新场所 ${seq}`,
        description: '',
        category: 'public',
        map_x: clampMapCoord(22 + ((seq * 19) % 58), 16, 84),
        map_y: clampMapCoord(24 + ((seq * 23) % 52), 16, 84),
        icon: 'MapPin',
        sort_order: seq,
        enabled: true,
        cover_asset: null,
        cover_prompt: '',
        floors: [{ id: '1f', name: '一楼', sort_order: 1, floorplan_asset: null, floorplan_prompt: '' }],
        rooms: [
          {
            id: rid,
            floor_id: '1f',
            name: '主空间',
            description: '',
            room_role: 'public',
            auto_schedule_excluded: false,
            room_x: 50,
            room_y: 50,
            icon: 'Sparkles',
            sort_order: 1,
            enabled: true,
            bg_asset: null,
            bg_prompt: '',
          },
        ],
      };
      setExpandedPlaceIds((exp) => ({ ...exp, [pid]: true }));
      return { ...prev, places: [...prev.places, nextPlace] };
    });
  };

  const handleRemoveDraftPlace = (placeIdx: number) => {
    setDraft((prev) => {
      if (!prev || prev.places.length <= 1) return prev;
      const removed = prev.places[placeIdx];
      const nextPlaces = prev.places.filter((_, idx) => idx !== placeIdx);
      const removedRoomIds = new Set(removed.rooms.map((r) => r.id));
      const fallbackPlaceId = nextPlaces[0]?.id ?? null;
      const fallbackRoomId = nextPlaces[0]?.rooms[0]?.id ?? null;
      return {
        ...prev,
        world: {
          ...prev.world,
          home_place_id: prev.world.home_place_id === removed.id ? fallbackPlaceId : prev.world.home_place_id,
          default_spawn_room_id:
            prev.world.default_spawn_room_id && removedRoomIds.has(prev.world.default_spawn_room_id)
              ? fallbackRoomId
              : prev.world.default_spawn_room_id,
          user_bedroom_room_id:
            prev.world.user_bedroom_room_id && removedRoomIds.has(prev.world.user_bedroom_room_id)
              ? null
              : prev.world.user_bedroom_room_id,
        },
        places: nextPlaces,
      };
    });
  };

  const handleAddDraftRoom = (placeIdx: number) => {
    updatePlaceAt(placeIdx, (place) => {
      const seq = place.rooms.length + 1;
      const floorId = place.floors?.[0]?.id ?? '1f';
      const rid = sanitizeWorldSlug(`${place.id}_r${seq}_${Date.now().toString(36).slice(-2)}`, `room_${seq}`);
      const nextRoom: WorldPackRoom = {
        id: rid,
        floor_id: floorId,
        name: `新房间 ${seq}`,
        description: '',
        room_role: place.category === 'residential' ? 'char_bedroom' : 'public',
        auto_schedule_excluded: false,
        room_x: clampMapCoord(24 + ((seq * 21) % 56), 16, 84),
        room_y: clampMapCoord(28 + ((seq * 17) % 48), 16, 84),
        icon: 'DoorOpen',
        sort_order: seq,
        enabled: true,
        bg_asset: null,
        bg_prompt: '',
      };
      return { ...place, rooms: [...place.rooms, nextRoom] };
    });
  };

  const handleRemoveDraftRoom = (placeIdx: number, roomIdx: number) => {
    setDraft((prev) => {
      if (!prev) return prev;
      const place = prev.places[placeIdx];
      if (!place || place.rooms.length <= 1) return prev;
      const removed = place.rooms[roomIdx];
      const nextRooms = place.rooms.filter((_, idx) => idx !== roomIdx);
      const nextPlaces = prev.places.map((p, idx) =>
        idx === placeIdx ? { ...p, rooms: nextRooms } : p,
      );
      const fallbackRoomId = nextRooms[0]?.id ?? nextPlaces[0]?.rooms[0]?.id ?? null;
      return {
        ...prev,
        world: {
          ...prev.world,
          default_spawn_room_id:
            prev.world.default_spawn_room_id === removed.id
              ? fallbackRoomId
              : prev.world.default_spawn_room_id,
          user_bedroom_room_id:
            prev.world.user_bedroom_room_id === removed.id ? null : prev.world.user_bedroom_room_id,
        },
        places: nextPlaces,
      };
    });
  };

  const handleAddDraftFloor = (placeIdx: number) => {
    updatePlaceAt(placeIdx, (place) => {
      const existing = place.floors ?? [{ id: '1f', name: '一楼', sort_order: 1 }];
      const nextNum = existing.length + 1;
      let candidateId = `${nextNum}f`;
      let bump = nextNum;
      const used = new Set(existing.map((f) => f.id));
      while (used.has(candidateId)) {
        bump += 1;
        candidateId = `${bump}f`;
      }
      return {
        ...place,
        floors: [
          ...existing,
          {
            id: candidateId,
            name: `${nextNum}楼`,
            sort_order: nextNum,
            floorplan_asset: null,
            floorplan_prompt: '',
          },
        ],
      };
    });
  };

  const handleRemoveDraftFloor = (placeIdx: number, floorIdx: number) => {
    updatePlaceAt(placeIdx, (place) => {
      const existing = place.floors ?? [];
      if (existing.length <= 1) return place;
      const removedId = existing[floorIdx]?.id;
      const nextFloors = existing.filter((_, idx) => idx !== floorIdx);
      const fallbackFloorId = nextFloors[0]?.id ?? '1f';
      const nextRooms = place.rooms.map((rm) =>
        rm.floor_id === removedId ? { ...rm, floor_id: fallbackFloorId } : rm,
      );
      return { ...place, floors: nextFloors, rooms: nextRooms };
    });
  };

  const handleContinueToStep3 = () => {
    if (!draft) return;
    const check = validateWorldPackClient(draft);
    if (!check.valid) {
      setStep2Errors(check.errors);
      pushToast({ type: 'error', message: `方案尚有 ${check.errors.length} 处字段需要修正` });
      return;
    }
    setStep2Errors([]);
    setCreateError(null);
    setStep(3);
  };

  // --- Step 3: Commit World & Optional Batch Image Generation ---
  const handleCommitCreateWorld = async () => {
    setCreatingWorld(true);
    setCreateError(null);
    try {
      let res: WorldImportResult;
      if (importSourceKind === 'zip' && importFile) {
        res = await worldApi.importWorldFile(importFile, {
          dry_run: false,
          activate: activateOnCreate,
        });
      } else if (draft) {
        res = await worldApi.importWorldJson(draft, {
          dry_run: false,
          activate: activateOnCreate,
        });
      } else {
        setCreateError('未找到可创建的地图包数据，请返回上一步');
        return;
      }

      if (!res.valid || !res.world) {
        const firstErr = res.errors?.[0];
        const msg = firstErr ? `${firstErr.path}: ${firstErr.message}` : '创建世界校验失败，请检查配置';
        setCreateError(msg);
        return;
      }

      const finalWorld = res.world;
      const didActivate = Boolean(res.activated ?? activateOnCreate);
      setCreatedWorld(finalWorld);
      setCreatedActivated(didActivate);

      await loadWorlds();
      if (didActivate) {
        setActiveWorld(finalWorld);
        await loadBootstrap(true);
        await refreshWorld({ immediate: true });
      }
      onWorldCreated?.(finalWorld, didActivate);
      pushToast({
        type: 'success',
        message: didActivate
          ? `世界「${finalWorld.name}」已创建并立即激活`
          : `世界「${finalWorld.name}」已创建成功`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : '创建世界失败';
      setCreateError(msg);
      pushApiError(err, '创建世界失败');
    } finally {
      setCreatingWorld(false);
    }
  };

  const handleStartBatchGen = async () => {
    if (!createdWorld) return;
    setStartingBatchGen(true);
    try {
      const job = await worldApi.startGenerateAssets(createdWorld.id, {
        include_overview: true,
        include_floorplans: true,
        include_rooms: true,
        overwrite_existing: false,
      });
      setAssetJob(job);
      if (job.total === 0) {
        pushToast({ type: 'info', message: '该世界所有底图均已齐全，无需补图' });
      } else {
        pushToast({ type: 'success', message: `已启动后台批量生图（共 ${job.total} 张）` });
      }
    } catch (err) {
      pushApiError(err, '启动批量生图失败');
    } finally {
      setStartingBatchGen(false);
    }
  };

  const handleCancelBatchGen = async () => {
    if (!createdWorld || !assetJob) return;
    setCancellingJob(true);
    try {
      const updated = await worldApi.cancelAssetJob(createdWorld.id, assetJob.job_id);
      setAssetJob(updated);
      pushToast({ type: 'info', message: '已取消剩余批量生图任务' });
    } catch (err) {
      pushApiError(err, '取消生图任务失败');
    } finally {
      setCancellingJob(false);
    }
  };

  const handleRetryJobItem = async (itemIdx: number) => {
    if (!createdWorld || !assetJob) return;
    const item = assetJob.items[itemIdx];
    if (!item) return;
    setRetryingItemIdx(itemIdx);
    try {
      const res = await worldApi.generateSingleAsset(createdWorld.id, {
        role: item.role,
        target_id: item.target_id,
        floor_id: item.floor_id,
      });
      setAssetJob((prev) => {
        if (!prev) return prev;
        const nextItems = prev.items.map((it, idx) =>
          idx === itemIdx
            ? {
                ...it,
                status: 'succeeded' as const,
                asset_id: res.asset_id,
                asset_url: res.asset_url,
                error: null,
              }
            : it,
        );
        return {
          ...prev,
          succeeded: nextItems.filter((it) => it.status === 'succeeded').length,
          failed: nextItems.filter((it) => it.status === 'failed').length,
          items: nextItems,
        };
      });
      pushToast({ type: 'success', message: `「${item.label}」单张重画成功` });
    } catch (err) {
      pushApiError(err, `重画「${item.label}」失败`);
    } finally {
      setRetryingItemIdx(null);
    }
  };

  const handleCopyExternalAgentPrompt = async () => {
    const apiBase = getApiBase() || (typeof window !== 'undefined' ? window.location.origin : '');
    const promptText = buildExternalAgentPromptTemplate(apiBase);
    try {
      await navigator.clipboard.writeText(promptText);
      pushToast({ type: 'success', message: '已复制外部 Agent 地图包提示词模板' });
    } catch {
      pushToast({ type: 'error', message: '复制失败，请检查浏览器剪贴板权限' });
    }
  };

  const handleEnterNewWorld = async () => {
    if (createdWorld && !createdActivated) {
      try {
        const res = await worldApi.activateWorld(createdWorld.id);
        setActiveWorld(res.world);
        await loadWorlds();
        await loadBootstrap(true);
        await refreshWorld({ immediate: true });
      } catch (err) {
        pushApiError(err, '切换至新世界失败');
        return;
      }
    }
    requestClose();
    navigate('/');
  };

  const draftSummary = useMemo(() => (draft ? summarizeWorldPack(draft) : null), [draft]);
  const remapCount = useMemo(() => {
    if (!dryRunResult) return 0;
    return (
      Object.keys(dryRunResult.id_remaps.places).length +
      Object.keys(dryRunResult.id_remaps.rooms).length +
      Object.keys(dryRunResult.id_remaps.worldbook_entries).length
    );
  }, [dryRunResult]);

  const stepLabels: ReadonlyArray<{ num: WizardStep; title: string }> = [
    { num: 1, title: '选择创建方式' },
    { num: 2, title: '预览与微调方案' },
    { num: 3, title: '落地、底图与激活' },
  ];

  const batchProgressPct =
    assetJob && assetJob.total > 0
      ? Math.min(100, Math.round((assetJob.processed / assetJob.total) * 100))
      : 0;

  return (
    <dialog
      ref={dialogRef}
      data-testid="world-wizard-dialog"
      aria-labelledby={titleId}
      onCancel={handleDialogCancel}
      onClose={handleDialogClose}
      {...({ closedby: busy ? 'none' : 'any' } as Record<string, string>)}
      className="tide-sheet-dialog"
    >
      {/* Header + 3-Step Stepper */}
      <div className="shrink-0 px-4 sm:px-6 pt-4 pb-3 border-b border-[#EFE8DC] bg-[#FFFDFA] space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h1 id={titleId} className="text-base sm:text-lg font-bold text-[#2C2520] flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span className="truncate">创建 / 导入新世界</span>
            </h1>
            <p className="text-xs text-[#6E6259] mt-0.5">
              支持 AI 规划、外部 Agent 地图包（JSON / ZIP）导入或手动模板创建，零图片也能立即可玩
            </p>
          </div>
          <button
            type="button"
            disabled={busy}
            aria-label="关闭新建世界向导"
            data-testid="world-wizard-close-btn"
            onClick={requestClose}
            className={`min-w-[44px] min-h-[44px] -mr-2 -mt-1 inline-flex items-center justify-center rounded-xl text-[#6E6259] hover:bg-[#F5EFE6] hover:text-[#2C2520] disabled:opacity-40 cursor-pointer shrink-0 motion-safe:transition-colors ${FOCUS_RING}`}
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        <nav aria-label="新建世界向导步骤">
          <ol className="grid grid-cols-3 gap-1.5 sm:gap-2">
            {stepLabels.map((item) => {
              const isCurrent = step === item.num;
              const isDone = step > item.num || (step === 3 && createdWorld !== null);
              return (
                <li
                  key={item.num}
                  aria-current={isCurrent ? 'step' : undefined}
                  className={`flex items-center gap-1.5 px-2.5 py-2 rounded-xl border text-xs min-w-0 ${
                    isCurrent
                      ? 'bg-[#FCEEE8] border-[#DFB5A1] text-[#A24E32] font-semibold'
                      : isDone
                        ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44] font-medium'
                        : 'bg-[#FAF7F2] border-[#ECE4D8] text-[#7D7066]'
                  }`}
                >
                  <span
                    aria-hidden="true"
                    className={`w-5 h-5 rounded-full inline-flex items-center justify-center text-[11px] font-bold shrink-0 ${
                      isCurrent
                        ? 'bg-[#C86D4E] text-white'
                        : isDone
                          ? 'bg-[#5E836D] text-white'
                          : 'bg-[#E8E0D5] text-[#6E6259]'
                    }`}
                  >
                    {isDone ? <Check className="w-3 h-3" /> : item.num}
                  </span>
                  <span className="truncate">{item.title}</span>
                </li>
              );
            })}
          </ol>
        </nav>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 min-h-0 overflow-y-auto tide-thin-scrollbar px-4 sm:px-6 py-4 space-y-4 bg-white">
        {/* ================================================================ */}
        {/* STEP 1: CHOOSE CREATION MODE                                     */}
        {/* ================================================================ */}
        {step === 1 && (
          <div data-testid="wizard-step-1" className="space-y-4">
            <h2
              ref={stepHeadingRef}
              tabIndex={-1}
              className="text-sm font-semibold text-[#2C2520] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] rounded-md"
            >
              第一步：选择世界创建方式
            </h2>

            {/* Mode Selector Cards */}
            <fieldset className="space-y-2">
              <legend className="visually-hidden">创建方式</legend>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {(
                  [
                    {
                      id: 'ai',
                      title: 'AI 一键规划',
                      badge: '推荐',
                      desc: '输入一句话灵感，自动生成完整世界与双层地图',
                      icon: Wand2,
                    },
                    {
                      id: 'import',
                      title: '导入地图包',
                      badge: 'JSON / ZIP',
                      desc: '上传或粘贴外部 Agent 生成的世界地图包',
                      icon: FileJson,
                    },
                    {
                      id: 'starter',
                      title: '空白 / 模板创建',
                      badge: '手动',
                      desc: '快速生成含主居所与公共场所的基础骨架',
                      icon: Layers,
                    },
                  ] as const
                ).map((opt) => {
                  const Icon = opt.icon;
                  const active = mode === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      data-testid={`wizard-mode-${opt.id}`}
                      aria-pressed={active}
                      onClick={() => setMode(opt.id)}
                      className={`min-h-[44px] p-3 rounded-2xl border text-left space-y-1 cursor-pointer motion-safe:transition-colors ${FOCUS_RING} ${
                        active
                          ? 'bg-[#FCEEE8]/70 border-[#C86D4E] ring-1 ring-[#C86D4E]/15'
                          : 'bg-[#FAF7F2] border-[#E8E0D5] hover:bg-white hover:border-[#D9C7B4]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
                          <Icon className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                          <span>{opt.title}</span>
                        </span>
                        <span className="px-1.5 py-0.5 rounded-md bg-white/90 border border-[#E8E0D5] text-[10px] font-medium text-[#6E6259] shrink-0">
                          {opt.badge}
                        </span>
                      </div>
                      <p className="text-[11px] text-[#6E6259] leading-relaxed">{opt.desc}</p>
                    </button>
                  );
                })}
              </div>
            </fieldset>

            {/* MODE A: AI ONE-CLICK PLANNER */}
            {mode === 'ai' && (
              <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-4 space-y-4">
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label
                      htmlFor={`${idPrefix}-ai-concept`}
                      className="text-xs font-semibold text-[#2C2520]"
                    >
                      描述你想要的世界观与生活场景 *
                    </label>
                    <span className="text-[11px] text-[#8C7F74]">点下方灵感胶囊一键试玩</span>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {WORLD_CONCEPT_PRESETS.map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        data-testid={`wizard-preset-${preset.id}`}
                        onClick={() => {
                          setAiConcept(preset.concept);
                          setAiThemeKey(preset.theme_key);
                          setAiStyleHint(preset.visual_style_hint);
                          setAiPlaceCount(preset.place_count);
                          setAiError(null);
                        }}
                        className={`min-h-[36px] px-3 py-1.5 rounded-full bg-white hover:bg-[#FCEEE8] border border-[#E4DACB] hover:border-[#DFB5A1] text-[11px] font-medium text-[#534A43] hover:text-[#A24E32] cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
                      >
                        ✦ {preset.label}
                      </button>
                    ))}
                  </div>
                  <textarea
                    id={`${idPrefix}-ai-concept`}
                    rows={4}
                    data-testid="wizard-ai-concept-input"
                    value={aiConcept}
                    onChange={(e) => {
                      setAiConcept(e.target.value);
                      if (aiError) setAiError(null);
                    }}
                    placeholder="例如：一座浮在云海之上的星轨学园，大家同住常春藤宿舍楼，白天去观星塔和紫藤茶亭散步闲谈，氛围温柔宁静…"
                    className={TEXTAREA_CLS}
                  />
                </div>

                {/* 5-theme selector */}
                <div className="space-y-2">
                  <span className="block text-xs font-semibold text-[#2C2520]">
                    视觉风格皮肤（5 选 1）
                  </span>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                    {WORLD_THEMES.map((theme) => {
                      const selected = aiThemeKey === theme.key;
                      return (
                        <button
                          key={theme.key}
                          type="button"
                          aria-pressed={selected}
                          onClick={() => setAiThemeKey(theme.key)}
                          className={`min-h-[44px] p-2.5 rounded-xl border text-left space-y-1 cursor-pointer motion-safe:transition-colors ${FOCUS_RING} ${
                            selected
                              ? 'bg-white border-[#C86D4E] ring-1 ring-[#C86D4E]/15'
                              : 'bg-white/70 border-[#E8E0D5] hover:bg-white'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-[#2C2520]">{theme.name}</span>
                            <span className="inline-flex items-center gap-1" aria-hidden="true">
                              {theme.swatches.map((hex, i) => (
                                <span
                                  key={i}
                                  className="w-3 h-3 rounded-full border border-black/15"
                                  style={{ backgroundColor: hex }}
                                />
                              ))}
                            </span>
                          </div>
                          <p className="text-[11px] text-[#6E6259] line-clamp-1">{theme.tagline}</p>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div className="sm:col-span-2 min-w-0">
                    <label
                      htmlFor={`${idPrefix}-ai-style`}
                      className="block text-xs font-medium text-[#6E6259] mb-1"
                    >
                      补充生图画风标签（英文，可选）
                    </label>
                    <input
                      id={`${idPrefix}-ai-style`}
                      type="text"
                      value={aiStyleHint}
                      onChange={(e) => setAiStyleHint(e.target.value)}
                      placeholder="例如：studio ghibli watercolor, warm lantern glow"
                      className={`${INPUT_CLS} font-mono text-xs`}
                    />
                  </div>
                  <div className="min-w-0">
                    <label
                      htmlFor={`${idPrefix}-ai-places`}
                      className="block text-xs font-medium text-[#6E6259] mb-1"
                    >
                      规划场所数量（3~6）
                    </label>
                    <select
                      id={`${idPrefix}-ai-places`}
                      value={aiPlaceCount}
                      onChange={(e) => setAiPlaceCount(Number(e.target.value) || 4)}
                      className={INPUT_CLS}
                    >
                      {[3, 4, 5, 6].map((cnt) => (
                        <option key={cnt} value={cnt}>
                          {cnt} 处场所（含主居所）
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {aiError && (
                  <div
                    role="alert"
                    className="rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] px-3 py-2.5 text-xs text-[#A63530] flex items-start gap-2"
                  >
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                    <span className="break-words">{aiError}</span>
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <p className="text-[11px] text-[#7C7066]">
                    使用当前已配置的模型路由规划结构与英文生图提示词，通常耗时 8~20 秒
                  </p>
                  <button
                    type="button"
                    data-testid="wizard-ai-plan-btn"
                    disabled={planningAi}
                    aria-busy={planningAi || undefined}
                    onClick={() => void handleRunAiPlan()}
                    className={`min-h-[44px] inline-flex items-center justify-center gap-2 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
                  >
                    {planningAi ? (
                      <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <Wand2 className="w-4 h-4" aria-hidden="true" />
                    )}
                    <span>{planningAi ? 'AI 正在构思世界…' : 'AI 生成世界方案'}</span>
                  </button>
                </div>
              </div>
            )}

            {/* MODE B: IMPORT WORLD PACK (JSON / ZIP) */}
            {mode === 'import' && (
              <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-4 space-y-4">
                {/* File Dropzone */}
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setImportDragActive(true);
                  }}
                  onDragLeave={() => setImportDragActive(false)}
                  onDrop={handleDropZoneDrop}
                  className={`rounded-2xl border-2 border-dashed p-4 text-center space-y-2 motion-safe:transition-colors ${
                    importDragActive
                      ? 'border-[#C86D4E] bg-[#FCEEE8]/60'
                      : 'border-[#DFD2C0] bg-white/80'
                  }`}
                >
                  <input
                    ref={importFileInputRef}
                    type="file"
                    accept=".json,.zip,application/json,application/zip"
                    data-testid="wizard-import-file-input"
                    onChange={handleFileInputChange}
                    className="visually-hidden"
                    id={`${idPrefix}-import-file`}
                  />
                  <FileUp className="w-6 h-6 text-[#C86D4E] mx-auto" aria-hidden="true" />
                  <div className="text-xs font-semibold text-[#2C2520]">
                    拖拽 `.json` 或含图 `.zip` 地图包到此处，或点击选择文件
                  </div>
                  <p className="text-[11px] text-[#7C7066]">
                    支持 `tide-town-world-pack` v1 规范；ZIP 内支持 `manifest.json` + `assets/*`（最大 64 MiB）
                  </p>
                  <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                    <button
                      type="button"
                      onClick={() => importFileInputRef.current?.click()}
                      className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#DFD2C0] text-xs font-semibold text-[#2C2520] cursor-pointer ${FOCUS_RING}`}
                    >
                      <FileUp className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                      <span>{importFile ? '重新选择文件' : '选择 JSON / ZIP 文件'}</span>
                    </button>
                    {importFile && (
                      <button
                        type="button"
                        onClick={() => {
                          setImportFile(null);
                          setDryRunResult(null);
                        }}
                        className={`min-h-[44px] inline-flex items-center gap-1 px-3 py-2 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-xs text-[#A63530] cursor-pointer ${FOCUS_RING}`}
                      >
                        <X className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>清除文件</span>
                      </button>
                    )}
                  </div>
                  {importFile && (
                    <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-[#EEF5F0] border border-[#CFE3D6] text-xs text-[#355A44]">
                      <Check className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span className="font-mono truncate max-w-[220px]">{importFile.name}</span>
                      <span className="text-[11px] opacity-80">
                        ({(importFile.size / 1024).toFixed(1)} KB)
                      </span>
                    </div>
                  )}
                </div>

                {/* Or Paste JSON Text */}
                {!isSelectedZipFile && (
                  <div className="space-y-1.5">
                    <label
                      htmlFor={`${idPrefix}-import-json`}
                      className="block text-xs font-semibold text-[#2C2520]"
                    >
                      或直接粘贴外部 Agent 生成的 JSON 文本
                    </label>
                    <textarea
                      id={`${idPrefix}-import-json`}
                      rows={5}
                      data-testid="wizard-import-json-input"
                      spellCheck={false}
                      value={importJsonText}
                      onChange={(e) => {
                        setImportJsonText(e.target.value);
                        setDryRunResult(null);
                        if (importClientErrors.length > 0) setImportClientErrors([]);
                      }}
                      placeholder='{ "format": "tide-town-world-pack", "schema_version": 1, "world": { ... }, "places": [ ... ] }'
                      className={`${TEXTAREA_CLS} font-mono text-xs`}
                    />
                  </div>
                )}

                {/* Dry-run action */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <button
                    type="button"
                    data-testid="wizard-dry-run-btn"
                    disabled={dryRunning}
                    aria-busy={dryRunning || undefined}
                    onClick={() => void handleDryRunImport()}
                    className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
                  >
                    {dryRunning ? (
                      <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <ShieldCheck className="w-4 h-4" aria-hidden="true" />
                    )}
                    <span>{dryRunning ? '正在预检校验…' : '预检校验（dry_run）'}</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => void handleCopyExternalAgentPrompt()}
                    className={`min-h-[44px] inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                  >
                    <Copy className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                    <span>复制外部 Agent 提示词</span>
                  </button>
                </div>

                {/* Client Quick Errors */}
                {importClientErrors.length > 0 && (
                  <div
                    role="alert"
                    data-testid="wizard-import-errors"
                    className="rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] p-3 space-y-1.5"
                  >
                    <div className="text-xs font-semibold text-[#A63530] flex items-center gap-1.5">
                      <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                      <span>发现 {importClientErrors.length} 处格式问题</span>
                    </div>
                    <ul className="space-y-1 text-[11px] text-[#8E2A26] max-h-40 overflow-y-auto">
                      {importClientErrors.map((err, idx) => (
                        <li key={idx} className="break-words">
                          <code className="font-mono bg-white/80 px-1 py-0.5 rounded mr-1.5">
                            {err.path}
                          </code>
                          <span>{err.message}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Server Dry-run Result */}
                {dryRunResult && (
                  <div
                    role={dryRunResult.valid ? 'status' : 'alert'}
                    data-testid="wizard-dry-run-result"
                    className={`rounded-2xl border p-3.5 space-y-2.5 ${
                      dryRunResult.valid
                        ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#284735]'
                        : 'bg-[#FDF0EF] border-[#F3C4C1] text-[#8E2A26]'
                    }`}
                  >
                    {dryRunResult.valid ? (
                      <>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="text-xs font-semibold flex items-center gap-1.5">
                            <CheckCircle2 className="w-4 h-4 text-[#355A44] shrink-0" aria-hidden="true" />
                            <span>
                              预检通过：「{dryRunResult.summary.world_name}」({dryRunResult.summary.world_id})
                            </span>
                          </div>
                          <span className="px-2 py-0.5 rounded-full bg-white/80 text-[11px] font-medium">
                            {dryRunResult.summary.theme_key}
                          </span>
                        </div>
                        {dryRunResult.overwrites_active_world && (
                          <div role="alert" data-testid="wizard-overwrite-warning" className="rounded-xl border border-amber-300 bg-amber-50 px-3 py-2.5 text-xs leading-relaxed text-amber-950">
                            <strong>正在覆盖当前使用中的世界：</strong>{(dryRunResult.removed_room_ids?.length ?? 0) === 0
                              ? '所有现有房间 ID 均保留，今日日程与角色位置将无损保留。'
                              : <>保留房间内的日程与角色位置会无损保留；仅已删除的 {dryRunResult.removed_room_ids?.length ?? 0} 个房间关联的 {dryRunResult.affected_schedule_slot_count ?? 0} 条未锁定日程会被清理、{dryRunResult.affected_character_count ?? 0} 位滞留角色将迁回出生点（已锁定日程不受影响）。</>}
                          </div>
                        )}
                        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-center">
                          {[
                            { label: '场所', val: dryRunResult.summary.place_count },
                            { label: '楼层', val: dryRunResult.summary.floor_count },
                            { label: '房间', val: dryRunResult.summary.room_count },
                            { label: '内嵌图片', val: dryRunResult.summary.asset_count },
                            { label: '世界书词条', val: dryRunResult.summary.worldbook_count },
                          ].map((stat) => (
                            <div
                              key={stat.label}
                              className="rounded-xl bg-white/85 border border-[#D4E6DA] px-2 py-1.5"
                            >
                              <div className="text-sm font-bold text-[#2C2520]">{stat.val}</div>
                              <div className="text-[10px] text-[#5C6B61]">{stat.label}</div>
                            </div>
                          ))}
                        </div>
                        {remapCount > 0 && (
                          <div className="rounded-xl bg-white/80 border border-[#D4E6DA] px-3 py-2 text-[11px] text-[#355A44] space-y-1">
                            <div className="font-semibold">
                              已自动安全重映射 {remapCount} 个跨世界冲突 ID（零覆写风险）：
                            </div>
                            <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                              {Object.entries(dryRunResult.id_remaps.places).map(([k, v]) => (
                                <span key={`p-${k}`} className="px-1.5 py-0.5 rounded bg-[#EEF5F0]">
                                  场所 {k} → {v}
                                </span>
                              ))}
                              {Object.entries(dryRunResult.id_remaps.rooms).map(([k, v]) => (
                                <span key={`r-${k}`} className="px-1.5 py-0.5 rounded bg-[#EEF5F0]">
                                  房间 {k} → {v}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                        {dryRunResult.warnings.length > 0 && (
                          <ul className="text-[11px] text-[#8A5A1A] bg-[#FDF6E4] border border-[#EFE0B8] rounded-xl px-3 py-2 space-y-0.5">
                            {dryRunResult.warnings.map((w, i) => (
                              <li key={i}>提示（{w.path}）：{w.message}</li>
                            ))}
                          </ul>
                        )}
                        <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
                          {!isSelectedZipFile && (
                            <button
                              type="button"
                              onClick={() => handleProceedFromImport(true)}
                              className={`min-h-[44px] inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#CFE3D6] text-xs font-semibold text-[#2C2520] cursor-pointer ${FOCUS_RING}`}
                            >
                              <span>进入微调预览</span>
                              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                            </button>
                          )}
                          <button
                            type="button"
                            data-testid="wizard-import-proceed-btn"
                            onClick={() => handleProceedFromImport(false)}
                            className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                          >
                            <span>直接进入导入确认</span>
                            <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      </>
                    ) : (
                      <div className="space-y-1.5">
                        <div className="text-xs font-semibold flex items-center gap-1.5">
                          <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                          <span>服务端预检未通过（共 {dryRunResult.errors?.length ?? 0} 项错误）</span>
                        </div>
                        <ul className="space-y-1 text-[11px] max-h-40 overflow-y-auto">
                          {(dryRunResult.errors ?? []).map((err, idx) => (
                            <li key={idx} className="break-words">
                              <code className="font-mono bg-white/80 px-1 py-0.5 rounded mr-1.5">
                                {err.path}
                              </code>
                              <span>{err.message}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* MODE C: BLANK / STARTER TEMPLATE */}
            {mode === 'starter' && (
              <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-4 space-y-3.5">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div className="sm:col-span-2 min-w-0">
                    <label
                      htmlFor={`${idPrefix}-starter-name`}
                      className="block text-xs font-medium text-[#6E6259] mb-1"
                    >
                      世界名称 *
                    </label>
                    <input
                      id={`${idPrefix}-starter-name`}
                      type="text"
                      maxLength={64}
                      data-testid="wizard-starter-name-input"
                      value={starterName}
                      onChange={(e) => setStarterName(e.target.value)}
                      placeholder="例如：晴空学园 / 暮雾洋馆 / 赛博港城"
                      className={INPUT_CLS}
                    />
                  </div>
                  <div className="min-w-0">
                    <label
                      htmlFor={`${idPrefix}-starter-badge`}
                      className="block text-xs font-medium text-[#6E6259] mb-1"
                    >
                      徽章单字（可选）
                    </label>
                    <input
                      id={`${idPrefix}-starter-badge`}
                      type="text"
                      maxLength={2}
                      value={starterBadge}
                      onChange={(e) => setStarterBadge(e.target.value)}
                      placeholder="自动取首字"
                      className={INPUT_CLS}
                    />
                  </div>
                </div>

                <div className="space-y-1.5">
                  <span className="block text-xs font-medium text-[#6E6259]">视觉皮肤</span>
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                    {WORLD_THEMES.map((theme) => {
                      const active = starterTheme === theme.key;
                      return (
                        <button
                          key={theme.key}
                          type="button"
                          aria-pressed={active}
                          onClick={() => setStarterTheme(theme.key)}
                          className={`min-h-[44px] px-2.5 py-2 rounded-xl border text-left space-y-1 cursor-pointer ${FOCUS_RING} ${
                            active
                              ? 'bg-white border-[#C86D4E] ring-1 ring-[#C86D4E]/15'
                              : 'bg-white/70 border-[#E8E0D5] hover:bg-white'
                          }`}
                        >
                          <div className="text-xs font-semibold text-[#2C2520] truncate">
                            {theme.name}
                          </div>
                          <div className="flex items-center gap-1" aria-hidden="true">
                            {theme.swatches.map((hex, i) => (
                              <span
                                key={i}
                                className="w-2.5 h-2.5 rounded-full border border-black/15"
                                style={{ backgroundColor: hex }}
                              />
                            ))}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="min-w-0">
                    <label
                      htmlFor={`${idPrefix}-starter-home`}
                      className="block text-xs font-medium text-[#6E6259] mb-1"
                    >
                      初始主居所名称（自带客厅 + 主角/角色卧室）
                    </label>
                    <input
                      id={`${idPrefix}-starter-home`}
                      type="text"
                      maxLength={64}
                      value={starterHomeName}
                      onChange={(e) => setStarterHomeName(e.target.value)}
                      className={INPUT_CLS}
                    />
                  </div>
                  <div className="min-w-0">
                    <label
                      htmlFor={`${idPrefix}-starter-pub`}
                      className="block text-xs font-medium text-[#6E6259] mb-1"
                    >
                      初始公共场所名称
                    </label>
                    <input
                      id={`${idPrefix}-starter-pub`}
                      type="text"
                      maxLength={64}
                      value={starterPublicName}
                      onChange={(e) => setStarterPublicName(e.target.value)}
                      className={INPUT_CLS}
                    />
                  </div>
                </div>

                <div>
                  <label
                    htmlFor={`${idPrefix}-starter-prompt`}
                    className="block text-xs font-medium text-[#6E6259] mb-1"
                  >
                    世界观核心设定（可选，留空自动填充通用模板）
                  </label>
                  <textarea
                    id={`${idPrefix}-starter-prompt`}
                    rows={3}
                    value={starterWorldPrompt}
                    onChange={(e) => setStarterWorldPrompt(e.target.value)}
                    placeholder="描述这个世界的风貌、基调与日常氛围（建议 300~1000 字）…"
                    className={TEXTAREA_CLS}
                  />
                </div>

                <div className="flex justify-end">
                  <button
                    type="button"
                    data-testid="wizard-starter-next-btn"
                    onClick={handleCreateStarterDraft}
                    className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                  >
                    <span>生成初始模板并微调</span>
                    <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ================================================================ */}
        {/* STEP 2: PREVIEW & FINE-TUNE DRAFT                                */}
        {/* ================================================================ */}
        {step === 2 && draft && (
          <div data-testid="wizard-step-2" className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2
                ref={stepHeadingRef}
                tabIndex={-1}
                className="text-sm font-semibold text-[#2C2520] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] rounded-md"
              >
                第二步：预览与微调世界方案
              </h2>
              {draftSummary && (
                <span className="text-[11px] text-[#6E6259] bg-[#FAF7F2] border border-[#E8E0D5] px-2.5 py-1 rounded-full">
                  {draftSummary.places} 处场所 · {draftSummary.floors} 个楼层 · {draftSummary.rooms} 间房间
                </span>
              )}
            </div>

            {step2Errors.length > 0 && (
              <div
                role="alert"
                className="rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] p-3 space-y-1 text-xs text-[#A63530]"
              >
                <div className="font-semibold flex items-center gap-1.5">
                  <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>请修正以下 {step2Errors.length} 处字段：</span>
                </div>
                <ul className="space-y-0.5 text-[11px]">
                  {step2Errors.map((err, i) => (
                    <li key={i}>
                      <code className="font-mono mr-1">{err.path}</code>
                      {err.message}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* World Metadata */}
            <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-4 space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-12 gap-3">
                <div className="sm:col-span-5 min-w-0">
                  <label htmlFor={`${idPrefix}-d-name`} className="block text-xs font-medium text-[#6E6259] mb-1">
                    世界名称 *
                  </label>
                  <input
                    id={`${idPrefix}-d-name`}
                    type="text"
                    maxLength={64}
                    value={draft.world.name}
                    onChange={(e) => updateDraftWorld({ name: e.target.value })}
                    className={INPUT_CLS}
                  />
                </div>
                <div className="sm:col-span-2 min-w-0">
                  <label htmlFor={`${idPrefix}-d-badge`} className="block text-xs font-medium text-[#6E6259] mb-1">
                    徽章字
                  </label>
                  <input
                    id={`${idPrefix}-d-badge`}
                    type="text"
                    maxLength={2}
                    value={draft.world.badge_char ?? ''}
                    onChange={(e) => updateDraftWorld({ badge_char: e.target.value })}
                    className={INPUT_CLS}
                  />
                </div>
                <div className="sm:col-span-5 min-w-0">
                  <label htmlFor={`${idPrefix}-d-id`} className="block text-xs font-medium text-[#6E6259] mb-1">
                    世界标识 ID（英文 slug）*
                  </label>
                  <input
                    id={`${idPrefix}-d-id`}
                    type="text"
                    maxLength={64}
                    value={draft.world.id}
                    onChange={(e) => updateDraftWorld({ id: e.target.value })}
                    className={`${INPUT_CLS} font-mono text-xs`}
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="min-w-0">
                  <label htmlFor={`${idPrefix}-d-sub`} className="block text-xs font-medium text-[#6E6259] mb-1">
                    副标题
                  </label>
                  <input
                    id={`${idPrefix}-d-sub`}
                    type="text"
                    maxLength={120}
                    value={draft.world.subtitle ?? ''}
                    onChange={(e) => updateDraftWorld({ subtitle: e.target.value })}
                    className={INPUT_CLS}
                  />
                </div>
                <div className="min-w-0">
                  <label htmlFor={`${idPrefix}-d-theme`} className="block text-xs font-medium text-[#6E6259] mb-1">
                    视觉主题皮肤
                  </label>
                  <select
                    id={`${idPrefix}-d-theme`}
                    value={resolveWorldThemeKey(draft.world.theme_key)}
                    onChange={(e) => updateDraftWorld({ theme_key: e.target.value as WorldThemeKey })}
                    className={INPUT_CLS}
                  >
                    {WORLD_THEMES.map((t) => (
                      <option key={t.key} value={t.key}>
                        {t.name} ({t.key})
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between gap-2 mb-1">
                  <label htmlFor={`${idPrefix}-d-prompt`} className="text-xs font-medium text-[#6E6259]">
                    世界观设定（world_prompt）
                  </label>
                  <span
                    className={`text-[11px] font-mono tabular-nums ${
                      (draft.world.world_prompt ?? '').length > RECOMMENDED_WORLD_PROMPT_CHARS
                        ? 'text-[#A85D16] font-semibold'
                        : 'text-[#8C7F74]'
                    }`}
                  >
                    {(draft.world.world_prompt ?? '').length} / {RECOMMENDED_WORLD_PROMPT_CHARS} 建议字数
                  </span>
                </div>
                <textarea
                  id={`${idPrefix}-d-prompt`}
                  rows={4}
                  value={draft.world.world_prompt ?? ''}
                  onChange={(e) => updateDraftWorld({ world_prompt: e.target.value })}
                  className={TEXTAREA_CLS}
                />
              </div>

              <div>
                <label htmlFor={`${idPrefix}-d-vstyle`} className="block text-xs font-medium text-[#6E6259] mb-1">
                  全局生图画风标签（visual_style_prompt，英文）
                </label>
                <input
                  id={`${idPrefix}-d-vstyle`}
                  type="text"
                  value={draft.world.visual_style_prompt ?? ''}
                  onChange={(e) => updateDraftWorld({ visual_style_prompt: e.target.value })}
                  className={`${INPUT_CLS} font-mono text-xs`}
                />
              </div>

              {/* Collapsible overview prompts */}
              <div className="border-t border-[#E8DFD1] pt-2.5">
                <button
                  type="button"
                  aria-expanded={Boolean(expandedPrompts.__overview)}
                  onClick={() =>
                    setExpandedPrompts((p) => ({ ...p, __overview: !p.__overview }))
                  }
                  className={`min-h-[36px] inline-flex items-center gap-1.5 text-xs font-medium text-[#6E6259] hover:text-[#2C2520] cursor-pointer rounded-lg px-1 ${FOCUS_RING}`}
                >
                  <Palette className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                  <span>总览图英文生图提示词与负面词（可选展开）</span>
                  {expandedPrompts.__overview ? (
                    <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                </button>
                {expandedPrompts.__overview && (
                  <div className="mt-2.5 space-y-2.5">
                    <div>
                      <label htmlFor={`${idPrefix}-d-dayp`} className="block text-[11px] text-[#6E6259] mb-1">
                        白天总览图 Prompt（day_prompt）
                      </label>
                      <textarea
                        id={`${idPrefix}-d-dayp`}
                        rows={2}
                        spellCheck={false}
                        value={draft.overview?.day_prompt ?? ''}
                        onChange={(e) => updateDraftOverview({ day_prompt: e.target.value })}
                        className={`${TEXTAREA_CLS} font-mono text-xs`}
                      />
                    </div>
                    <div>
                      <label htmlFor={`${idPrefix}-d-nightp`} className="block text-[11px] text-[#6E6259] mb-1">
                        夜间总览图 Prompt（night_prompt）
                      </label>
                      <textarea
                        id={`${idPrefix}-d-nightp`}
                        rows={2}
                        spellCheck={false}
                        value={draft.overview?.night_prompt ?? ''}
                        onChange={(e) => updateDraftOverview({ night_prompt: e.target.value })}
                        className={`${TEXTAREA_CLS} font-mono text-xs`}
                      />
                    </div>
                    <div>
                      <label htmlFor={`${idPrefix}-d-neg`} className="block text-[11px] text-[#6E6259] mb-1">
                        地图附加负面词（map_negative_prompt）
                      </label>
                      <input
                        id={`${idPrefix}-d-neg`}
                        type="text"
                        spellCheck={false}
                        value={draft.world.map_negative_prompt ?? ''}
                        onChange={(e) => updateDraftWorld({ map_negative_prompt: e.target.value })}
                        className={`${INPUT_CLS} font-mono text-xs`}
                      />
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Places & Rooms Editor */}
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-[#2C2520] flex items-center gap-1.5">
                  <MapPin className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
                  <span>场所、楼层与房间结构（{draft.places.length} 处场所）</span>
                </h3>
                <button
                  type="button"
                  onClick={handleAddDraftPlace}
                  className={`min-h-[40px] inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] text-white text-xs font-medium cursor-pointer ${FOCUS_RING}`}
                >
                  <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>新增场所</span>
                </button>
              </div>

              {draft.places.map((place, pIdx) => {
                const isOpen = Boolean(expandedPlaceIds[place.id]);
                const floors = place.floors ?? [{ id: '1f', name: '一楼', sort_order: 1 }];
                return (
                  <div
                    key={`${place.id}-${pIdx}`}
                    className="rounded-2xl border border-[#E6DDD0] bg-[#FCFBF8] overflow-hidden"
                  >
                    <div className="flex items-center justify-between gap-2 px-3.5 py-2.5 bg-[#FAF7F2]">
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() =>
                          setExpandedPlaceIds((prev) => ({ ...prev, [place.id]: !prev[place.id] }))
                        }
                        className={`flex-1 min-w-0 min-h-[40px] flex items-center gap-2 text-left cursor-pointer rounded-lg ${FOCUS_RING}`}
                      >
                        <span className="text-xs font-semibold text-[#2C2520] truncate">
                          {place.name || place.id}
                        </span>
                        <span className="text-[10px] font-mono text-[#8C7F74] shrink-0">
                          ({place.rooms.length} 房 · {floors.length} 层)
                        </span>
                        {draft.world.home_place_id === place.id && (
                          <span className="px-1.5 py-0.5 rounded bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-medium shrink-0">
                            主居所
                          </span>
                        )}
                        {isOpen ? (
                          <ChevronUp className="w-4 h-4 text-[#8C7F74] ml-auto shrink-0" aria-hidden="true" />
                        ) : (
                          <ChevronDown className="w-4 h-4 text-[#8C7F74] ml-auto shrink-0" aria-hidden="true" />
                        )}
                      </button>

                      {draft.places.length > 1 && (
                        <button
                          type="button"
                          aria-label={`删除场所 ${place.name}`}
                          onClick={() => handleRemoveDraftPlace(pIdx)}
                          className={`min-w-[40px] min-h-[40px] inline-flex items-center justify-center rounded-xl text-[#A63530] hover:bg-[#FDF0EF] cursor-pointer shrink-0 ${FOCUS_RING}`}
                        >
                          <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                        </button>
                      )}
                    </div>

                    {isOpen && (
                      <div className="p-3.5 space-y-3 border-t border-[#EFE8DC] bg-white">
                        <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5">
                          <div className="sm:col-span-5 min-w-0">
                            <label className="block text-[11px] text-[#6E6259] mb-1">场所名称</label>
                            <input
                              type="text"
                              value={place.name}
                              onChange={(e) =>
                                updatePlaceAt(pIdx, (p) => ({ ...p, name: e.target.value }))
                              }
                              className={INPUT_CLS}
                            />
                          </div>
                          <div className="sm:col-span-3 min-w-0">
                            <label className="block text-[11px] text-[#6E6259] mb-1">分类</label>
                            <select
                              value={place.category ?? 'public'}
                              onChange={(e) =>
                                updatePlaceAt(pIdx, (p) => ({ ...p, category: e.target.value }))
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
                            <label className="block text-[11px] text-[#6E6259] mb-1">X (%)</label>
                            <input
                              type="number"
                              min={0}
                              max={100}
                              value={place.map_x ?? 50}
                              onChange={(e) =>
                                updatePlaceAt(pIdx, (p) => ({
                                  ...p,
                                  map_x: clampMapCoord(e.target.value, 0, 100, 50),
                                }))
                              }
                              className={`${INPUT_CLS} font-mono text-xs`}
                            />
                          </div>
                          <div className="sm:col-span-2 min-w-0">
                            <label className="block text-[11px] text-[#6E6259] mb-1">Y (%)</label>
                            <input
                              type="number"
                              min={0}
                              max={100}
                              value={place.map_y ?? 50}
                              onChange={(e) =>
                                updatePlaceAt(pIdx, (p) => ({
                                  ...p,
                                  map_y: clampMapCoord(e.target.value, 0, 100, 50),
                                }))
                              }
                              className={`${INPUT_CLS} font-mono text-xs`}
                            />
                          </div>
                        </div>

                        <div>
                          <label className="block text-[11px] text-[#6E6259] mb-1">场所描述</label>
                          <textarea
                            rows={2}
                            value={place.description ?? ''}
                            onChange={(e) =>
                              updatePlaceAt(pIdx, (p) => ({ ...p, description: e.target.value }))
                            }
                            className={TEXTAREA_CLS}
                          />
                        </div>

                        {/* Floors strip */}
                        <div className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] p-2.5 space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[11px] font-semibold text-[#534A43]">
                              楼层（{floors.length}）
                            </span>
                            <button
                              type="button"
                              onClick={() => handleAddDraftFloor(pIdx)}
                              className={`min-h-[32px] inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-[11px] font-medium text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                            >
                              <Plus className="w-3 h-3" aria-hidden="true" />
                              <span>加一层</span>
                            </button>
                          </div>
                          <div className="space-y-1.5">
                            {floors.map((fl, fIdx) => (
                              <div key={fl.id} className="flex flex-wrap items-center gap-2">
                                <span className="px-2 py-1 rounded-lg bg-white border border-[#E4DACB] text-[11px] font-mono text-[#6E6259] shrink-0">
                                  {fl.id}
                                </span>
                                <input
                                  type="text"
                                  aria-label={`${place.name} 楼层 ${fl.id} 名称`}
                                  value={fl.name}
                                  onChange={(e) =>
                                    updatePlaceAt(pIdx, (p) => ({
                                      ...p,
                                      floors: (p.floors ?? []).map((item, idx) =>
                                        idx === fIdx ? { ...item, name: e.target.value } : item,
                                      ),
                                    }))
                                  }
                                  className="flex-1 min-w-[120px] min-h-[36px] px-2.5 py-1 rounded-lg bg-white border border-[#E4DACB] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                />
                                {floors.length > 1 && (
                                  <button
                                    type="button"
                                    aria-label={`删除楼层 ${fl.name}`}
                                    onClick={() => handleRemoveDraftFloor(pIdx, fIdx)}
                                    className={`min-w-[36px] min-h-[36px] inline-flex items-center justify-center rounded-lg text-[#A63530] hover:bg-[#FDF0EF] cursor-pointer ${FOCUS_RING}`}
                                  >
                                    <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                                  </button>
                                )}
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Rooms list */}
                        <div className="space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[11px] font-semibold text-[#534A43]">
                              房间列表（{place.rooms.length}）
                            </span>
                            <button
                              type="button"
                              onClick={() => handleAddDraftRoom(pIdx)}
                              className={`min-h-[36px] inline-flex items-center gap-1 px-2.5 py-1 rounded-xl bg-[#EEF5F0] hover:bg-[#E1EFE6] border border-[#CFE3D6] text-[11px] font-semibold text-[#355A44] cursor-pointer ${FOCUS_RING}`}
                            >
                              <Plus className="w-3 h-3" aria-hidden="true" />
                              <span>新增房间</span>
                            </button>
                          </div>

                          {place.rooms.map((room, rIdx) => {
                            const promptKey = `${place.id}:${room.id}`;
                            const showPrompt = Boolean(expandedPrompts[promptKey]);
                            return (
                              <div
                                key={`${room.id}-${rIdx}`}
                                className="rounded-xl bg-[#FAF7F2] border border-[#ECE4D8] p-3 space-y-2.5"
                              >
                                <div className="grid grid-cols-1 sm:grid-cols-12 gap-2">
                                  <div className="sm:col-span-4 min-w-0">
                                    <label className="block text-[10px] text-[#6E6259] mb-0.5">房间名</label>
                                    <input
                                      type="text"
                                      value={room.name}
                                      onChange={(e) =>
                                        updatePlaceAt(pIdx, (p) => ({
                                          ...p,
                                          rooms: p.rooms.map((rm, idx) =>
                                            idx === rIdx ? { ...rm, name: e.target.value } : rm,
                                          ),
                                        }))
                                      }
                                      className="w-full min-h-[40px] px-2.5 py-1.5 rounded-xl bg-white border border-[#E4DACB] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                    />
                                  </div>
                                  <div className="sm:col-span-3 min-w-0">
                                    <label className="block text-[10px] text-[#6E6259] mb-0.5">楼层</label>
                                    <select
                                      value={room.floor_id ?? floors[0]?.id ?? '1f'}
                                      onChange={(e) =>
                                        updatePlaceAt(pIdx, (p) => ({
                                          ...p,
                                          rooms: p.rooms.map((rm, idx) =>
                                            idx === rIdx ? { ...rm, floor_id: e.target.value } : rm,
                                          ),
                                        }))
                                      }
                                      className="w-full min-h-[40px] px-2 py-1.5 rounded-xl bg-white border border-[#E4DACB] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                    >
                                      {floors.map((fl) => (
                                        <option key={fl.id} value={fl.id}>
                                          {fl.name} ({fl.id})
                                        </option>
                                      ))}
                                    </select>
                                  </div>
                                  <div className="sm:col-span-4 min-w-0">
                                    <label className="block text-[10px] text-[#6E6259] mb-0.5">
                                      语义角色（room_role）
                                    </label>
                                    <select
                                      value={room.room_role ?? 'general'}
                                      onChange={(e) => {
                                        const nextRole = e.target.value as RoomRole;
                                        updatePlaceAt(pIdx, (p) => ({
                                          ...p,
                                          rooms: p.rooms.map((rm, idx) =>
                                            idx === rIdx
                                              ? {
                                                  ...rm,
                                                  room_role: nextRole,
                                                  auto_schedule_excluded:
                                                    nextRole === 'private_excluded'
                                                      ? true
                                                      : rm.auto_schedule_excluded,
                                                }
                                              : rm,
                                          ),
                                        }));
                                      }}
                                      className="w-full min-h-[40px] px-2 py-1.5 rounded-xl bg-white border border-[#E4DACB] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                    >
                                      {ROOM_ROLE_OPTIONS.map((opt) => (
                                        <option key={opt.value} value={opt.value}>
                                          {opt.label}
                                        </option>
                                      ))}
                                    </select>
                                  </div>
                                  <div className="sm:col-span-1 flex items-end justify-end">
                                    {place.rooms.length > 1 && (
                                      <button
                                        type="button"
                                        aria-label={`删除房间 ${room.name}`}
                                        onClick={() => handleRemoveDraftRoom(pIdx, rIdx)}
                                        className={`min-w-[40px] min-h-[40px] inline-flex items-center justify-center rounded-xl text-[#A63530] hover:bg-[#FDF0EF] cursor-pointer ${FOCUS_RING}`}
                                      >
                                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                                      </button>
                                    )}
                                  </div>
                                </div>

                                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                                  <label className="inline-flex items-center gap-2 text-[#534A43] cursor-pointer min-h-[32px]">
                                    <input
                                      type="checkbox"
                                      checked={Boolean(room.auto_schedule_excluded)}
                                      onChange={(e) =>
                                        updatePlaceAt(pIdx, (p) => ({
                                          ...p,
                                          rooms: p.rooms.map((rm, idx) =>
                                            idx === rIdx
                                              ? { ...rm, auto_schedule_excluded: e.target.checked }
                                              : rm,
                                          ),
                                        }))
                                      }
                                      className="w-4 h-4 accent-[#C86D4E]"
                                    />
                                    <span>禁止自动排班（仅邀约进入）</span>
                                  </label>

                                  <div className="flex items-center gap-2">
                                    <span className="text-[#8C7F74]">坐标:</span>
                                    <input
                                      type="number"
                                      min={0}
                                      max={100}
                                      aria-label={`${room.name} X 坐标`}
                                      value={room.room_x ?? 50}
                                      onChange={(e) =>
                                        updatePlaceAt(pIdx, (p) => ({
                                          ...p,
                                          rooms: p.rooms.map((rm, idx) =>
                                            idx === rIdx
                                              ? { ...rm, room_x: clampMapCoord(e.target.value, 0, 100, 50) }
                                              : rm,
                                          ),
                                        }))
                                      }
                                      className="w-16 px-2 py-1 rounded-lg bg-white border border-[#E4DACB] font-mono text-[11px] text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                    />
                                    <input
                                      type="number"
                                      min={0}
                                      max={100}
                                      aria-label={`${room.name} Y 坐标`}
                                      value={room.room_y ?? 50}
                                      onChange={(e) =>
                                        updatePlaceAt(pIdx, (p) => ({
                                          ...p,
                                          rooms: p.rooms.map((rm, idx) =>
                                            idx === rIdx
                                              ? { ...rm, room_y: clampMapCoord(e.target.value, 0, 100, 50) }
                                              : rm,
                                          ),
                                        }))
                                      }
                                      className="w-16 px-2 py-1 rounded-lg bg-white border border-[#E4DACB] font-mono text-[11px] text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                    />
                                  </div>
                                </div>

                                <textarea
                                  rows={2}
                                  aria-label={`${room.name} 环境描述`}
                                  placeholder="房间环境与陈设描述…"
                                  value={room.description ?? ''}
                                  onChange={(e) =>
                                    updatePlaceAt(pIdx, (p) => ({
                                      ...p,
                                      rooms: p.rooms.map((rm, idx) =>
                                        idx === rIdx ? { ...rm, description: e.target.value } : rm,
                                      ),
                                    }))
                                  }
                                  className="w-full px-2.5 py-1.5 rounded-xl bg-white border border-[#E4DACB] text-xs text-[#2C2520] leading-relaxed focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                />

                                <div>
                                  <button
                                    type="button"
                                    aria-expanded={showPrompt}
                                    onClick={() =>
                                      setExpandedPrompts((prev) => ({
                                        ...prev,
                                        [promptKey]: !prev[promptKey],
                                      }))
                                    }
                                    className={`text-[11px] font-medium text-[#6E6259] hover:text-[#2C2520] inline-flex items-center gap-1 cursor-pointer rounded ${FOCUS_RING}`}
                                  >
                                    <span>房间固定场景英文提示词 (bg_prompt)</span>
                                    {showPrompt ? (
                                      <ChevronUp className="w-3 h-3" aria-hidden="true" />
                                    ) : (
                                      <ChevronDown className="w-3 h-3" aria-hidden="true" />
                                    )}
                                  </button>
                                  <p className="text-[11px] text-[#7C7066] leading-relaxed mt-0.5">
                                    用于生成房间底图，并自动作为聊天「场景画 / 自拍」的固定装潢场景锚点（聊天生图时会自动忽略 no humans 等空镜词）
                                  </p>
                                  {showPrompt && (
                                    <textarea
                                      rows={2}
                                      spellCheck={false}
                                      value={room.bg_prompt ?? ''}
                                      onChange={(e) =>
                                        updatePlaceAt(pIdx, (p) => ({
                                          ...p,
                                          rooms: p.rooms.map((rm, idx) =>
                                            idx === rIdx ? { ...rm, bg_prompt: e.target.value } : rm,
                                          ),
                                        }))
                                      }
                                      placeholder="no humans, masterpiece, best quality, ..."
                                      className="mt-1.5 w-full px-2.5 py-1.5 rounded-xl bg-white border border-[#E4DACB] font-mono text-[11px] text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                    />
                                  )}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* ================================================================ */}
        {/* STEP 3: LANDING, OPTIONAL BATCH ASSET GEN & ACTIVATE             */}
        {/* ================================================================ */}
        {step === 3 && (
          <div data-testid="wizard-step-3" className="space-y-4">
            <h2
              ref={stepHeadingRef}
              tabIndex={-1}
              className="text-sm font-semibold text-[#2C2520] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] rounded-md"
            >
              {createdWorld ? '第三步：世界已就绪，按需补全底图或立即进入' : '第三步：确认落地创建新世界'}
            </h2>

            {!createdWorld ? (
              <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-4 space-y-4">
                <div className="space-y-1">
                  <div className="text-sm font-bold text-[#2C2520]">
                    {importSourceKind === 'zip'
                      ? dryRunResult?.summary.world_name || importFile?.name || 'ZIP 地图包'
                      : draft?.world.name || '我的新世界'}
                  </div>
                  <p className="text-xs text-[#6E6259]">
                    {importSourceKind === 'zip'
                      ? `即将导入 ZIP 地图包：${dryRunResult?.summary.place_count ?? '?'} 处场所 · ${dryRunResult?.summary.room_count ?? '?'} 间房间 · ${dryRunResult?.summary.asset_count ?? 0} 张内嵌图片`
                      : `即将创建「${draft?.world.id}」：${draftSummary?.places ?? 0} 处场所 · ${draftSummary?.floors ?? 0} 个楼层 · ${draftSummary?.rooms ?? 0} 间房间 · ${draftSummary?.worldbookEntries ?? 0} 条世界书`}
                  </p>
                </div>

                {dryRunResult?.overwrites_active_world && (
                  <div role="alert" data-testid="wizard-overwrite-confirmation" className="rounded-xl border border-amber-300 bg-amber-50 px-3 py-2.5 text-xs leading-relaxed text-amber-950">
                    <strong>正在覆盖当前使用中的世界：</strong>{(dryRunResult.removed_room_ids?.length ?? 0) === 0
                      ? '所有现有房间 ID 均保留，今日日程与角色位置将无损保留。'
                      : <>保留房间内的日程与角色位置会无损保留；仅已删除的 {dryRunResult.removed_room_ids?.length ?? 0} 个房间关联的 {dryRunResult.affected_schedule_slot_count ?? 0} 条未锁定日程会被清理、{dryRunResult.affected_character_count ?? 0} 位滞留角色将迁回出生点（已锁定日程不受影响）。</>}
                  </div>
                )}
                <label className="min-h-[44px] flex items-start gap-3 p-3 rounded-xl bg-white border border-[#E6DDD0] cursor-pointer">
                  <input
                    type="checkbox"
                    data-testid="wizard-activate-checkbox"
                    checked={activateOnCreate}
                    onChange={(e) => setActivateOnCreate(e.target.checked)}
                    className="w-4 h-4 mt-0.5 accent-[#C86D4E] shrink-0"
                  />
                  <div className="text-xs">
                    <div className="font-semibold text-[#2C2520]">创建后立即切换到此世界</div>
                    <p className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed">
                      会完整保留旧世界的聊天记录、世界书与角色房间档案，并按新世界重新编排今日未锁定日程
                    </p>
                  </div>
                </label>

                {createError && (
                  <div
                    role="alert"
                    className="rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] px-3 py-2.5 text-xs text-[#A63530] flex items-start gap-2"
                  >
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                    <span className="break-words">{createError}</span>
                  </div>
                )}

                <div className="flex justify-end">
                  <button
                    type="button"
                    data-testid="wizard-confirm-create-btn"
                    disabled={creatingWorld}
                    aria-busy={creatingWorld || undefined}
                    onClick={() => void handleCommitCreateWorld()}
                    className={`min-h-[44px] inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
                  >
                    {creatingWorld ? (
                      <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <Check className="w-4 h-4" aria-hidden="true" />
                    )}
                    <span>{creatingWorld ? '正在写入世界数据…' : '确认创建世界'}</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                <div
                  role="status"
                  className="rounded-2xl bg-[#EEF5F0] border border-[#CFE3D6] p-4 flex items-start gap-3"
                >
                  <CheckCircle2 className="w-5 h-5 text-[#355A44] shrink-0 mt-0.5" aria-hidden="true" />
                  <div className="text-xs text-[#284735] space-y-1 min-w-0">
                    <div className="font-bold text-sm">
                      世界「{createdWorld.name}」已落地完成！
                    </div>
                    <p className="leading-relaxed">
                      包含 {createdWorld.place_count} 处场所与 {createdWorld.room_count} 间房间
                      {createdActivated ? '，当前已切换为活跃世界。' : '，可随时在世界列表中切换进入。'}
                    </p>
                  </div>
                </div>

                {/* Image Gen Follow-up */}
                {!imageGenChecked ? (
                  <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-4 flex items-center gap-2 text-xs text-[#6E6259]">
                    <Loader2 className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                    <span>正在检测生图引擎状态…</span>
                  </div>
                ) : imageGenReady ? (
                  <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-4 space-y-3">
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-[#2C2520] flex items-center gap-1.5">
                          <ImageIcon className="w-4 h-4 text-[#C86D4E]" aria-hidden="true" />
                          <span>可选：一键后台绘制全部缺失底图</span>
                        </div>
                        <p className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed">
                          串行绘制总览昼/夜图、楼层平面图与房间背景图，单张失败不中断；也可先用动态通用简图进入游玩。
                        </p>
                      </div>
                      {!assetJob && (
                        <button
                          type="button"
                          data-testid="wizard-batch-gen-btn"
                          disabled={startingBatchGen}
                          onClick={() => void handleStartBatchGen()}
                          className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer shrink-0 ${FOCUS_RING}`}
                        >
                          {startingBatchGen ? (
                            <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                          ) : (
                            <Sparkles className="w-4 h-4" aria-hidden="true" />
                          )}
                          <span>一键后台生成全部底图</span>
                        </button>
                      )}
                    </div>

                    {assetJob && (
                      <div className="space-y-3 rounded-xl bg-white border border-[#E6DDD0] p-3">
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                          <span className="font-semibold text-[#2C2520]">
                            进度：已完成 {assetJob.processed} / 总计 {assetJob.total}
                            {assetJob.failed > 0 ? `（失败 ${assetJob.failed}）` : ''}
                          </span>
                          <div className="flex items-center gap-2">
                            <span className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E4DACB] text-[10px] font-medium text-[#6E6259]">
                              {assetJob.status === 'running'
                                ? '绘制中'
                                : assetJob.status === 'pending'
                                  ? '排队中'
                                  : assetJob.status === 'completed'
                                    ? '已完成'
                                    : assetJob.status === 'cancelled'
                                      ? '已取消'
                                      : '部分/全部失败'}
                            </span>
                            {isJobActive(assetJob) && (
                              <button
                                type="button"
                                disabled={cancellingJob}
                                onClick={() => void handleCancelBatchGen()}
                                className={`min-h-[36px] px-2.5 py-1 rounded-lg bg-[#FDF0EF] hover:bg-[#FADBD8] border border-[#F3C4C1] text-[11px] font-medium text-[#A63530] cursor-pointer ${FOCUS_RING}`}
                              >
                                {cancellingJob ? '取消中…' : '取消任务'}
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

                        {assetJob.current_item && isJobActive(assetJob) && (
                          <p className="text-[11px] text-[#6E6259] flex items-center gap-1.5">
                            <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                            <span>正在绘制：{assetJob.current_item.label}</span>
                          </p>
                        )}

                        <div className="max-h-48 overflow-y-auto tide-thin-scrollbar space-y-1.5">
                          {assetJob.items.map((item, idx) => (
                            <div
                              key={`${item.role}-${item.target_id ?? ''}-${item.floor_id ?? ''}-${idx}`}
                              className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-[#FAF7F2] border border-[#EFE8DC] text-[11px]"
                            >
                              <div className="flex items-center gap-2 min-w-0">
                                {item.asset_url ? (
                                  <img
                                    src={buildApiUrl(item.asset_url)}
                                    alt={item.label}
                                    className="w-10 h-6 rounded object-cover border border-[#E4DACB] shrink-0"
                                  />
                                ) : (
                                  <span className="w-2 h-2 rounded-full bg-[#D4C5B3] shrink-0" />
                                )}
                                <span className="truncate text-[#2C2520] font-medium">{item.label}</span>
                              </div>
                              <div className="flex items-center gap-1.5 shrink-0">
                                {item.status === 'succeeded' && (
                                  <span className="text-[#355A44] font-medium">已生成</span>
                                )}
                                {item.status === 'running' && (
                                  <span className="text-[#B35B3D] font-medium">绘制中…</span>
                                )}
                                {item.status === 'pending' && (
                                  <span className="text-[#8C7F74]">等待中</span>
                                )}
                                {item.status === 'cancelled' && (
                                  <span className="text-[#8C7F74]">已取消</span>
                                )}
                                {item.status === 'failed' && (
                                  <>
                                    <span className="text-[#A63530] max-w-[140px] truncate" title={item.error ?? ''}>
                                      {item.error || '失败'}
                                    </span>
                                    <button
                                      type="button"
                                      disabled={retryingItemIdx === idx}
                                      onClick={() => void handleRetryJobItem(idx)}
                                      className={`min-h-[32px] inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-white border border-[#E4DACB] text-[10px] font-medium text-[#2C2520] cursor-pointer ${FOCUS_RING}`}
                                    >
                                      <RefreshCw
                                        className={`w-3 h-3 ${retryingItemIdx === idx ? 'motion-safe:animate-spin' : ''}`}
                                        aria-hidden="true"
                                      />
                                      <span>重画</span>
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
                  <div className="rounded-2xl bg-[#FDF6E4]/70 border border-[#EFE0B8] p-4 space-y-2.5 text-xs text-[#6E5320]">
                    <div className="font-semibold text-[#5E4416]">
                      动态通用简图已就绪，现在就能直接进入游玩！
                    </div>
                    <p className="leading-relaxed">
                      当前尚未配置生图引擎，前端会自动渲染与「{createdWorld.name}」皮肤配色一致的动态交互简图。你随时可前往「生图引擎」配置，或一键复制提示词交由外部 Agent 补图。
                    </p>
                    <div className="flex flex-wrap gap-2 pt-1">
                      <button
                        type="button"
                        onClick={() => void handleCopyExternalAgentPrompt()}
                        className={`min-h-[40px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#FAF7F2] border border-[#E6D5A8] text-xs font-medium text-[#5E4416] cursor-pointer ${FOCUS_RING}`}
                      >
                        <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>复制外部 Agent 提示词</span>
                      </button>
                      {onGoToImageGenTab && (
                        <button
                          type="button"
                          onClick={() => {
                            requestClose();
                            onGoToImageGenTab();
                          }}
                          className={`min-h-[40px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#FAF7F2] border border-[#E6D5A8] text-xs font-medium text-[#5E4416] cursor-pointer ${FOCUS_RING}`}
                        >
                          <ImageIcon className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>前往配置生图引擎</span>
                        </button>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Sticky Bottom Action Bar (safe-area aware) */}
      <div className="shrink-0 px-4 sm:px-6 py-3 pb-[max(0.75rem,var(--sab))] border-t border-[#EFE8DC] bg-[#FFFDFA] flex flex-wrap items-center justify-between gap-2">
        <div>
          {step === 2 && (
            <button
              type="button"
              onClick={() => setStep(1)}
              className={`min-h-[44px] inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING}`}
            >
              <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
              <span>上一步</span>
            </button>
          )}
          {step === 3 && !createdWorld && (
            <button
              type="button"
              disabled={creatingWorld}
              onClick={() => setStep(importSourceKind === 'zip' ? 1 : 2)}
              className={`min-h-[44px] inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-xs font-medium text-[#534A43] disabled:opacity-50 cursor-pointer ${FOCUS_RING}`}
            >
              <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
              <span>返回修改</span>
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 ml-auto">
          {step === 1 && (
            <button
              type="button"
              disabled={busy}
              onClick={requestClose}
              className={`min-h-[44px] px-4 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-xs font-medium text-[#534A43] disabled:opacity-50 cursor-pointer ${FOCUS_RING}`}
            >
              取消
            </button>
          )}

          {step === 2 && (
            <button
              type="button"
              data-testid="wizard-step2-next-btn"
              onClick={handleContinueToStep3}
              className={`min-h-[44px] inline-flex items-center gap-1.5 px-5 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
            >
              <span>下一步：落地与激活</span>
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          )}

          {step === 3 && createdWorld && (
            <>
              <button
                type="button"
                onClick={requestClose}
                className={`min-h-[44px] px-3.5 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING}`}
              >
                留在设置页
              </button>
              <button
                type="button"
                data-testid="wizard-enter-world-btn"
                onClick={() => void handleEnterNewWorld()}
                className={`min-h-[44px] inline-flex items-center gap-1.5 px-5 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
              >
                <span>
                  {isJobActive(assetJob)
                    ? '先去逛新世界，后台继续画'
                    : imageGenReady && !assetJob
                      ? '暂不画图，进入我的新世界'
                      : '进入我的新世界'}
                </span>
                <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </>
          )}
        </div>
      </div>
    </dialog>
  );
}
