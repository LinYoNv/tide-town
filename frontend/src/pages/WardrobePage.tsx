import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
} from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  CloudSun,
  Edit3,
  Eye,
  Heart,
  ImagePlus,
  Loader2,
  Lock,
  Plus,
  RefreshCw,
  Search,
  Shirt,
  Sparkles,
  Star,
  Tag,
  Trash2,
  Unlock,
  Wand2,
  X,
} from 'lucide-react';
import { ImageLightbox } from '../components/ImageLightbox';
import { StorybookAvatar } from '../components/TownMapSvg';
import { ApiError } from '../lib/api';
import { imageGenApi, type ConfiguredImageGenBackends } from '../lib/imageGenApi';
import type {
  CurrentOutfit,
  OutfitLog,
  WardrobeCategory,
  WardrobeImageStyle,
  WardrobeItem,
  WardrobeStarterCandidate,
} from '../lib/types';
import {
  OUTFIT_SOURCE_META,
  WARDROBE_CATEGORIES,
  WARDROBE_CATEGORY_META,
  WARDROBE_ITEM_SOURCE_META,
  WARDROBE_SEASON_OPTIONS,
  type WardrobeRefImageStyle,
  batchCreateWardrobeItems,
  createWardrobeItem,
  deleteWardrobeItem,
  generateStarterWardrobe,
  generateWardrobeTryon,
  getCurrentOutfit,
  getWardrobeCategoryMeta,
  listWardrobeItems,
  recognizeOutfitImage,
  resolveWardrobeImageUrl,
  setOutfitLock,
  updateTownWeather,
  updateWardrobeItem,
  uploadWardrobeAsset,
  wardrobeApi,
  wearOutfit,
} from '../lib/wardrobeApi';
import { FreeDressingPanel } from './FreeDressingPanel';
import { townWs } from '../lib/ws';
import { wearState, changeLabel } from '../lib/wearState';
import { useAppStore } from '../stores/appStore';

export type WardrobeRefGenBackend = 'nai_native' | 'gpt_image' | 'moss_image';

type ConfiguredBackendsState = ConfiguredImageGenBackends & {
  moss_image?: boolean;
};

type ImageGenConfigCompat = {
  active_backend?: string;
  configured_backends?: {
    nai_native?: boolean;
    sta1n?: boolean;
    gpt_image?: boolean;
    moss_image?: boolean;
  };
  moss_image?: { has_api_key?: boolean };
};

const WARDROBE_BACKEND_FULL_LABEL: Record<WardrobeRefGenBackend, string> = {
  nai_native: 'NAI',
  moss_image: 'MOSS Image',
  gpt_image: 'GPT Image',
};

const WARDROBE_BACKEND_SHORT_LABEL: Record<WardrobeRefGenBackend, string> = {
  nai_native: 'NAI',
  moss_image: 'MOSS',
  gpt_image: 'GPT',
};

function pickDefaultWardrobeRefBackend(
  configured: { nai_native: boolean; moss_image?: boolean; gpt_image: boolean },
  activeBackend?: string | null,
): WardrobeRefGenBackend {
  if (activeBackend === 'nai_native' && configured.nai_native) return 'nai_native';
  if (activeBackend === 'moss_image' && configured.moss_image) return 'moss_image';
  if (activeBackend === 'gpt_image' && configured.gpt_image) return 'gpt_image';
  if (configured.nai_native) return 'nai_native';
  if (configured.moss_image) return 'moss_image';
  if (configured.gpt_image) return 'gpt_image';
  return 'nai_native';
}

const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_FOCUS_CLS =
  'focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';
const BADGE_FOCUS_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';

interface LightboxState {
  src: string;
  alt?: string;
  caption?: string;
}

interface StarterDraft extends WardrobeStarterCandidate {
  _selected: boolean;
}

interface ItemFormState {
  editingId: string | null;
  name: string;
  category: WardrobeCategory;
  description: string;
  visual_tags: string;
  seasons: string[];
  weatherTagsText: string;
  is_favorite: boolean;
  image_asset_id: string | null;
  image_etag: string | null;
  image_url: string | null;
  image_style: WardrobeImageStyle;
}

interface CustomOutfitFormState {
  name: string;
  category: WardrobeCategory;
  description: string;
  accessories_text: string;
  state_note: string;
  visual_tags: string;
  locked_by_user: boolean;
}

const SEASON_SHORT_MAP: Record<string, string> = {
  spring: '春',
  summer: '夏',
  autumn: '秋',
  winter: '冬',
};

const ALLOWED_REF_IMAGE_MIMES = new Set([
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/gif',
]);

const MIME_TO_EXT: Record<string, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
};

function getDefaultRefImageStyle(category: string | null | undefined): WardrobeRefImageStyle {
  return category === 'accessory' ? 'item_display' : 'character_tryon';
}

function isEditableTextElement(el: Element | null): boolean {
  if (!el || !(el instanceof HTMLElement)) return false;
  if (el.isContentEditable) return true;
  if (el instanceof HTMLTextAreaElement) return !el.readOnly && !el.disabled;
  if (el instanceof HTMLInputElement) {
    if (el.readOnly || el.disabled) return false;
    const nonTextTypes = new Set([
      'button',
      'checkbox',
      'color',
      'file',
      'hidden',
      'image',
      'radio',
      'range',
      'reset',
      'submit',
    ]);
    return !nonTextTypes.has((el.type || 'text').toLowerCase());
  }
  return false;
}

function extractClipboardImageFile(clipboardData: DataTransfer | null): File | null {
  if (!clipboardData) return null;
  let found: File | null = null;
  if (clipboardData.items) {
    for (let i = 0; i < clipboardData.items.length; i += 1) {
      const item = clipboardData.items[i];
      if (item && item.kind === 'file' && item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          found = file;
          break;
        }
      }
    }
  }
  if (!found && clipboardData.files) {
    for (let i = 0; i < clipboardData.files.length; i += 1) {
      const file = clipboardData.files[i];
      if (file && file.type.startsWith('image/')) {
        found = file;
        break;
      }
    }
  }
  if (!found) return null;
  if (found.name && found.name.trim()) return found;
  const ext = MIME_TO_EXT[found.type.toLowerCase()] ?? 'png';
  return new File([found], `pasted-reference.${ext}`, { type: found.type || 'image/png' });
}

function formatTryonErrorMessage(err: unknown, charName?: string): string {
  if (err instanceof ApiError) {
    if (err.code === 'ERR_CHARACTER_REF_REQUIRED') {
      return (
        err.message ||
        `请先在角色设定中为「${charName || '该角色'}」上传或生成主立绘参考图，再生成上身定妆照。`
      );
    }
    if (
      err.code === 'ERR_IMAGE_GEN_NOT_CONFIGURED' ||
      err.code === 'ERR_IMAGE_GEN_UNSUPPORTED_BACKEND'
    ) {
      return (
        err.message ||
        '尚未配置可用的生图引擎，请先前往「设置 → 绘像生图」填写 NAI、MOSS Image 或 GPT Image 密钥。'
      );
    }
    if (err.message) return err.message;
  }
  if (err instanceof Error && err.message) return err.message;
  return '生成上身定妆照失败，请稍后重试';
}

function toValidCategory(cat: string | null | undefined): WardrobeCategory {
  if (cat && (WARDROBE_CATEGORIES as readonly string[]).includes(cat)) {
    return cat as WardrobeCategory;
  }
  return 'outdoor';
}

function parseWeatherTags(input: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const rawPart of input.split(/[,，、;\n]+/)) {
    const cleaned = rawPart.trim();
    if (cleaned && !seen.has(cleaned)) {
      seen.add(cleaned);
      out.push(cleaned);
    }
  }
  return out;
}

function splitVisualTags(tags: string): string[] {
  return tags
    .split(/[,，]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function formatLogTimestamp(iso: string): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function createEmptyItemForm(): ItemFormState {
  return {
    editingId: null,
    name: '',
    category: 'outdoor',
    description: '',
    visual_tags: '',
    seasons: [],
    weatherTagsText: '',
    is_favorite: false,
    image_asset_id: null,
    image_etag: null,
    image_url: null,
    image_style: '',
  };
}

function createItemFormFromItem(item: WardrobeItem): ItemFormState {
  return {
    editingId: item.id,
    name: item.name,
    category: toValidCategory(item.category),
    description: item.description,
    visual_tags: item.visual_tags,
    seasons: [...item.seasons],
    weatherTagsText: item.weather_tags.join('，'),
    is_favorite: item.is_favorite,
    image_asset_id: item.image_asset_id,
    image_etag: item.image_etag,
    image_url: resolveWardrobeImageUrl(item),
    image_style: item.image_style ?? '',
  };
}

function createCustomOutfitForm(outfit: CurrentOutfit | null): CustomOutfitFormState {
  return {
    name: outfit?.name ?? '',
    category: toValidCategory(outfit?.category),
    description: outfit?.description ?? '',
    accessories_text: outfit?.accessories_text ?? '',
    state_note: outfit?.state_note ?? '',
    visual_tags: outfit?.visual_tags ?? '',
    locked_by_user: Boolean(outfit?.locked_by_user),
  };
}

export interface WardrobePageProps {
  embedded?: boolean;
  selectedCharId?: string;
  /** Optional pre-fetched backend availability from parent (e.g. CharactersPage) to avoid duplicate GET /api/image-gen/config. */
  configuredBackends?: ConfiguredBackendsState | null;
  /** Optional controlled reference-image generation backend shared with parent (e.g. CharactersPage). */
  refGenBackend?: WardrobeRefGenBackend;
  /** Optional change handler invoked when user switches the reference-image generation backend. */
  onRefGenBackendChange?: (backend: WardrobeRefGenBackend) => void;
}

export function WardrobePage({
  embedded = false,
  selectedCharId: externalSelectedCharId,
  configuredBackends: externalConfiguredBackends,
  refGenBackend: externalRefGenBackend,
  onRefGenBackendChange,
}: WardrobePageProps = {}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const characters = useAppStore((s) => s.characters);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const refreshWorld = useAppStore((s) => s.refreshWorld);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);
  const worldShortName = activeWorld && !activeWorld.is_builtin ? activeWorld.name : '小镇';

  const enabledChars = useMemo(() => {
    const enabled = characters.filter((c) => c.enabled);
    return enabled.length > 0 ? enabled : characters;
  }, [characters]);

  const [internalCharId, setInternalCharId] = useState<string>('');
  const isControlled = Boolean(embedded && externalSelectedCharId !== undefined);
  const selectedCharId = isControlled ? (externalSelectedCharId ?? '') : internalCharId;
  const selectedCharIdRef = useRef<string>('');
  selectedCharIdRef.current = selectedCharId;

  // Core loaded state
  const [items, setItems] = useState<WardrobeItem[]>([]);
  const [currentOutfit, setCurrentOutfit] = useState<CurrentOutfit | null>(null);
  const currentOutfitRef = useRef<CurrentOutfit | null>(null);
  currentOutfitRef.current = currentOutfit;
  const [outfitLogs, setOutfitLogs] = useState<OutfitLog[]>([]);
  const [townWeather, setTownWeather] = useState<string>('');
  const [localDate, setLocalDate] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const reqSeqRef = useRef<number>(0);

  // Weather inline edit state
  const [editingWeather, setEditingWeather] = useState<boolean>(false);
  const [weatherDraft, setWeatherDraft] = useState<string>('');
  const [savingWeather, setSavingWeather] = useState<boolean>(false);
  const weatherInputId = useId();
  const weatherTriggerRef = useRef<HTMLButtonElement | null>(null);

  // Hero card interactive states
  const [lockingOutfit, setLockingOutfit] = useState<boolean>(false);
  const [showFullOutfitDesc, setShowFullOutfitDesc] = useState<boolean>(false);
  const [showVisualTags, setShowVisualTags] = useState<boolean>(false);
  const [showLogs, setShowLogs] = useState<boolean>(false);
  const [showCustomOutfitForm, setShowCustomOutfitForm] = useState<boolean>(false);
  const [customOutfitForm, setCustomOutfitForm] = useState<CustomOutfitFormState>(() =>
    createCustomOutfitForm(null),
  );
  const [savingCustomOutfit, setSavingCustomOutfit] = useState<boolean>(false);

  // AI starter preview states
  const [generatingStarter, setGeneratingStarter] = useState<boolean>(false);
  const [starterDrafts, setStarterDrafts] = useState<StarterDraft[] | null>(null);
  const [savingStarter, setSavingStarter] = useState<boolean>(false);

  // Add / Edit item inline form states
  const [showItemForm, setShowItemForm] = useState<boolean>(false);
  const [itemForm, setItemForm] = useState<ItemFormState>(() => createEmptyItemForm());
  const [uploadingImage, setUploadingImage] = useState<boolean>(false);
  const [recognizingImage, setRecognizingImage] = useState<boolean>(false);
  const [generatingTryon, setGeneratingTryon] = useState<boolean>(false);
  const [tryonSourceAssetId, setTryonSourceAssetId] = useState<string | null>(null);
  const [itemFormError, setItemFormError] = useState<string | null>(null);
  const [savingItem, setSavingItem] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const itemFormSectionRef = useRef<HTMLDivElement | null>(null);
  const formSessionRef = useRef<number>(0);
  const itemFormEditingIdRef = useRef<string | null>(null);
  itemFormEditingIdRef.current = itemForm.editingId;

  // Filter & search states
  const [activeCategory, setActiveCategory] = useState<'all' | WardrobeCategory>('all');
  const [favoriteOnly, setFavoriteOnly] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>('');

  // Per-card async guards & delete confirm
  const [wearingItemId, setWearingItemId] = useState<string | null>(null);
  const [togglingFavId, setTogglingFavId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingItemId, setDeletingItemId] = useState<string | null>(null);

  // Reference image & daily outfit preview generation (NAI / MOSS Image / GPT Image selector)
  const hasExternalConfiguredBackends = externalConfiguredBackends !== undefined;
  const [internalConfiguredBackends, setInternalConfiguredBackends] =
    useState<ConfiguredBackendsState | null>(null);
  const [internalActiveBackend, setInternalActiveBackend] = useState<string | null>(null);
  const configuredBackends = hasExternalConfiguredBackends
    ? externalConfiguredBackends
    : internalConfiguredBackends;
  const isRefBackendControlled = externalRefGenBackend !== undefined;
  const [internalRefGenBackend, setInternalRefGenBackend] =
    useState<WardrobeRefGenBackend>('nai_native');
  const refGenBackend: WardrobeRefGenBackend = isRefBackendControlled
    ? externalRefGenBackend
    : internalRefGenBackend;
  const userPickedRefBackendRef = useRef(false);
  const [generatingRefItemIds, setGeneratingRefItemIds] = useState<Record<string, boolean>>({});
  const [generatingFormRefBackend, setGeneratingFormRefBackend] =
    useState<WardrobeRefGenBackend | null>(null);
  const [generatingDailyPreviewCharId, setGeneratingDailyPreviewCharId] = useState<string | null>(
    null,
  );
  const refBackendLabelId = useId();

  // Image lightbox state
  const [lightbox, setLightbox] = useState<LightboxState | null>(null);

  // Fetch configured image-gen backends once in standalone mode (skip when parent passes configuredBackends prop)
  useEffect(() => {
    if (hasExternalConfiguredBackends) return;
    let cancelled = false;
    imageGenApi
      .getConfig()
      .then((cfg) => {
        if (cancelled) return;
        const cfgCompat = cfg as ImageGenConfigCompat;
        const configured: ConfiguredImageGenBackends & { moss_image: boolean } = {
          nai_native:
            cfgCompat.configured_backends?.nai_native ?? Boolean(cfg.nai_native?.has_api_key),
          sta1n: cfgCompat.configured_backends?.sta1n ?? Boolean(cfg.sta1n?.has_token),
          gpt_image:
            cfgCompat.configured_backends?.gpt_image ?? Boolean(cfg.gpt_image?.has_api_key),
          moss_image:
            cfgCompat.configured_backends?.moss_image ?? Boolean(cfgCompat.moss_image?.has_api_key),
        };
        setInternalConfiguredBackends(configured);
        setInternalActiveBackend(cfgCompat.active_backend ?? null);
      })
      .catch(() => {
        // Graceful degradation: keep default 'nai_native' without blocking wardrobe usage
      });
    return () => {
      cancelled = true;
    };
  }, [hasExternalConfiguredBackends]);

  // Sync default backend selection once configuredBackends becomes available (uncontrolled mode only)
  useEffect(() => {
    if (isRefBackendControlled || !configuredBackends || userPickedRefBackendRef.current) return;
    setInternalRefGenBackend(
      pickDefaultWardrobeRefBackend(configuredBackends, internalActiveBackend),
    );
  }, [isRefBackendControlled, configuredBackends, internalActiveBackend]);

  // Sync character selection with URL query param & available characters (standalone mode only)
  useEffect(() => {
    if (isControlled) return;
    if (enabledChars.length === 0) return;
    const queryCharId = searchParams.get('character_id');
    if (queryCharId && enabledChars.some((c) => c.id === queryCharId)) {
      if (internalCharId !== queryCharId) {
        setInternalCharId(queryCharId);
      }
      return;
    }
    if (!internalCharId || !enabledChars.some((c) => c.id === internalCharId)) {
      setInternalCharId(enabledChars[0].id);
    }
  }, [isControlled, enabledChars, searchParams, internalCharId]);

  const selectedChar = useMemo(
    () => characters.find((c) => c.id === selectedCharId) ?? null,
    [characters, selectedCharId],
  );

  const loadWardrobeData = useCallback(
    async (charId: string, silent = false) => {
      if (!charId) return;
      const reqSeq = ++reqSeqRef.current;
      if (!silent) setLoading(true);
      try {
        const [itemList, outfitRes] = await Promise.all([
          listWardrobeItems(charId),
          getCurrentOutfit(charId),
        ]);
        if (reqSeq !== reqSeqRef.current) return;
        setItems(itemList);
        setCurrentOutfit(outfitRes.current_outfit);
        setOutfitLogs(outfitRes.logs);
        setTownWeather(outfitRes.weather);
        if (outfitRes.local_date) setLocalDate(outfitRes.local_date);
      } catch (err) {
        if (reqSeq !== reqSeqRef.current) return;
        if (!silent) {
          pushApiError(err, '加载角色衣橱与当前穿搭失败');
        }
      } finally {
        if (reqSeq === reqSeqRef.current && !silent) {
          setLoading(false);
        }
      }
    },
    [pushApiError],
  );

  // Load when selected character changes and clear character-scoped transient panels
  useEffect(() => {
    if (!selectedCharId) return;
    formSessionRef.current += 1;
    setShowItemForm(false);
    setItemForm(createEmptyItemForm());
    setUploadingImage(false);
    setRecognizingImage(false);
    setGeneratingTryon(false);
    setTryonSourceAssetId(null);
    setItemFormError(null);
    setGeneratingFormRefBackend(null);
    setSavingItem(false);
    setStarterDrafts(null);
    setShowCustomOutfitForm(false);
    setShowFullOutfitDesc(false);
    setShowVisualTags(false);
    setConfirmDeleteId(null);
    void loadWardrobeData(selectedCharId, false);
  }, [selectedCharId, loadWardrobeData]);

  // Real-time WebSocket silent refresh on outfit.updated / wardrobe.updated
  useEffect(() => {
    if (!selectedCharId) return;
    return townWs.subscribeTypes(['outfit.updated', 'wardrobe.updated'], (msg) => {
      const targetCharId = typeof msg.character_id === 'string' ? msg.character_id : null;
      if (!targetCharId || targetCharId === selectedCharId) {
        void loadWardrobeData(selectedCharId, true);
      }
    });
  }, [selectedCharId, loadWardrobeData]);

  const handleSelectCharacter = (charId: string) => {
    if (isControlled || charId === selectedCharId) return;
    setInternalCharId(charId);
    if (searchParams.get('character_id')) {
      const next = new URLSearchParams(searchParams);
      next.set('character_id', charId);
      setSearchParams(next, { replace: true });
    }
  };

  // --- Weather Micro-Edit ---

  const handleOpenWeatherEdit = () => {
    setWeatherDraft(townWeather);
    setEditingWeather(true);
  };

  const handleCloseWeatherEdit = () => {
    setEditingWeather(false);
    if (typeof window !== 'undefined') {
      window.requestAnimationFrame(() => weatherTriggerRef.current?.focus());
    }
  };

  const handleSaveWeather = async () => {
    if (savingWeather) return;
    const trimmed = weatherDraft.trim();
    if (!trimmed) {
      pushToast({ type: 'error', message: '请输入今日天气描述' });
      return;
    }
    if (trimmed.length > 24) {
      pushToast({ type: 'error', message: '天气描述最多 24 个字' });
      return;
    }
    setSavingWeather(true);
    try {
      const res = await updateTownWeather(trimmed, localDate || undefined);
      setTownWeather(res.weather);
      if (res.local_date) setLocalDate(res.local_date);
      handleCloseWeatherEdit();
      pushToast({ type: 'success', message: `今日天气已更新为「${res.weather}」` });
    } catch (err) {
      pushApiError(err, '保存今日天气失败');
    } finally {
      setSavingWeather(false);
    }
  };

  // --- Hero Card Actions ---

  const handleToggleOutfitLock = async () => {
    if (!selectedCharId || lockingOutfit) return;
    const targetLocked = !Boolean(currentOutfit?.locked_by_user);
    setLockingOutfit(true);
    try {
      const updated = await setOutfitLock(selectedCharId, targetLocked, localDate || undefined);
      if (selectedCharIdRef.current !== selectedCharId) return;
      if (updated) {
        setCurrentOutfit(updated);
      } else {
        await loadWardrobeData(selectedCharId, true);
      }
      pushToast({
        type: 'success',
        message: targetLocked ? '已锁定今日穿搭，日程重生成不会覆盖' : '已解除今日穿搭锁定',
      });
      void refreshWorld();
    } catch (err) {
      pushApiError(err, '更新穿搭锁定状态失败');
    } finally {
      setLockingOutfit(false);
    }
  };

  const handleOpenCustomOutfitForm = () => {
    if (showCustomOutfitForm) {
      setShowCustomOutfitForm(false);
      return;
    }
    setCustomOutfitForm(createCustomOutfitForm(currentOutfit));
    setShowCustomOutfitForm(true);
  };

  const handleSubmitCustomOutfit = async (event: FormEvent) => {
    event.preventDefault();
    if (!selectedCharId || savingCustomOutfit) return;
    if (!customOutfitForm.description.trim() && !customOutfitForm.name.trim()) {
      pushToast({ type: 'error', message: '请至少填写穿搭名称或中文描写' });
      return;
    }
    setSavingCustomOutfit(true);
    const charId = selectedCharId;
    const isSameBaseOutfit =
      Boolean(currentOutfit?.wardrobe_item_id) &&
      customOutfitForm.name.trim() === (currentOutfit?.name ?? '').trim() &&
      customOutfitForm.description.trim() === (currentOutfit?.description ?? '').trim() &&
      customOutfitForm.category === toValidCategory(currentOutfit?.category);
    try {
      const res = await wearOutfit({
        character_id: charId,
        date: localDate || undefined,
        wardrobe_item_id: isSameBaseOutfit ? (currentOutfit?.wardrobe_item_id ?? null) : null,
        name: customOutfitForm.name,
        category: customOutfitForm.category,
        description: customOutfitForm.description,
        accessories_text: customOutfitForm.accessories_text,
        state_note: customOutfitForm.state_note,
        visual_tags: customOutfitForm.visual_tags,
        image_asset_id: isSameBaseOutfit ? (currentOutfit?.image_asset_id ?? null) : null,
        image_etag: isSameBaseOutfit ? (currentOutfit?.image_etag ?? null) : null,
        image_style: isSameBaseOutfit ? (currentOutfit?.image_style ?? '') : '',
        locked_by_user: customOutfitForm.locked_by_user,
        source: 'manual',
      });
      if (selectedCharIdRef.current !== charId) return;
      if (res.current_outfit) {
        setCurrentOutfit(res.current_outfit);
      }
      setShowCustomOutfitForm(false);
      pushToast({ type: 'success', message: '已更新今日穿搭与状态' });
      await loadWardrobeData(charId, true);
      void refreshWorld();
    } catch (err) {
      pushApiError(err, '保存自定义穿搭失败');
    } finally {
      setSavingCustomOutfit(false);
    }
  };

  // --- AI Starter Wardrobe ---

  const handleGenerateStarter = async () => {
    if (!selectedCharId || generatingStarter) return;
    const charId = selectedCharId;
    setGeneratingStarter(true);
    try {
      const res = await generateStarterWardrobe(charId);
      if (selectedCharIdRef.current !== charId) return;
      if (res.items.length === 0) {
        pushToast({ type: 'info', message: '未生成可预览的候选服饰，请稍后重试' });
        return;
      }
      setStarterDrafts(res.items.map((item) => ({ ...item, _selected: true })));
      pushToast({
        type: 'success',
        message: `已生成 ${res.items.length} 套初始衣橱预览，确认勾选后即可一键收入`,
      });
    } catch (err) {
      pushApiError(err, 'AI 生成初始衣橱失败');
    } finally {
      setGeneratingStarter(false);
    }
  };

  const selectedStarterCount = useMemo(
    () => (starterDrafts ? starterDrafts.filter((d) => d._selected).length : 0),
    [starterDrafts],
  );

  const handleToggleAllStarter = () => {
    if (!starterDrafts) return;
    const shouldSelectAll = selectedStarterCount < starterDrafts.length;
    setStarterDrafts(starterDrafts.map((d) => ({ ...d, _selected: shouldSelectAll })));
  };

  const handleUpdateStarterDraft = (
    idx: number,
    patch: Partial<StarterDraft>,
  ) => {
    setStarterDrafts((prev) =>
      prev ? prev.map((d, i) => (i === idx ? { ...d, ...patch } : d)) : prev,
    );
  };

  const handleConfirmStarterBatch = async () => {
    if (!selectedCharId || !starterDrafts || savingStarter) return;
    const chosen = starterDrafts
      .filter((d) => d._selected && (d.name.trim() || d.description.trim()))
      .map(({ _selected: _, ...rest }) => ({
        ...rest,
        name: rest.name.trim() || '推荐套装',
        description: rest.description.trim() || rest.name.trim(),
        source: rest.source || 'ai',
      }));
    if (chosen.length === 0) {
      pushToast({ type: 'error', message: '请至少勾选 1 套有效服饰' });
      return;
    }
    const charId = selectedCharId;
    setSavingStarter(true);
    try {
      const created = await batchCreateWardrobeItems(charId, chosen);
      if (selectedCharIdRef.current !== charId) return;
      setStarterDrafts(null);
      pushToast({
        type: 'success',
        message: `已将 ${created.length || chosen.length} 套服饰收入「${selectedChar?.name ?? '角色'}」的衣橱`,
      });
      await loadWardrobeData(charId, true);
    } catch (err) {
      pushApiError(err, '批量收入初始衣橱失败');
    } finally {
      setSavingStarter(false);
    }
  };

  // --- Add / Edit Item Form & Vision Recognize ---

  const scrollToItemForm = () => {
    if (typeof window !== 'undefined') {
      const prefersReducedMotion =
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      window.setTimeout(() => {
        itemFormSectionRef.current?.scrollIntoView({
          behavior: prefersReducedMotion ? 'auto' : 'smooth',
          block: 'nearest',
        });
      }, 40);
    }
  };

  const closeItemForm = () => {
    formSessionRef.current += 1;
    setShowItemForm(false);
    setItemForm(createEmptyItemForm());
    setUploadingImage(false);
    setRecognizingImage(false);
    setGeneratingTryon(false);
    setGeneratingFormRefBackend(null);
    setSavingItem(false);
    setTryonSourceAssetId(null);
    setItemFormError(null);
  };

  const handleOpenAddForm = () => {
    formSessionRef.current += 1;
    setItemForm(createEmptyItemForm());
    setUploadingImage(false);
    setRecognizingImage(false);
    setGeneratingTryon(false);
    setGeneratingFormRefBackend(null);
    setSavingItem(false);
    setTryonSourceAssetId(null);
    setItemFormError(null);
    setShowItemForm(true);
    scrollToItemForm();
  };

  const handleOpenEditForm = (item: WardrobeItem) => {
    formSessionRef.current += 1;
    setItemForm(createItemFormFromItem(item));
    setUploadingImage(false);
    setRecognizingImage(false);
    setGeneratingTryon(false);
    setGeneratingFormRefBackend(null);
    setSavingItem(false);
    setTryonSourceAssetId(
      item.image_asset_id && item.image_style !== 'character_tryon' ? item.image_asset_id : null,
    );
    setItemFormError(null);
    setShowItemForm(true);
    setConfirmDeleteId(null);
    scrollToItemForm();
  };

  const isFormImageBusy =
    uploadingImage ||
    recognizingImage ||
    generatingTryon ||
    Boolean(generatingFormRefBackend) ||
    savingItem;

  const uploadReferenceImageFile = async (file: File, fromPaste = false) => {
    if (!file || isFormImageBusy) return;
    if (file.type && !ALLOWED_REF_IMAGE_MIMES.has(file.type.toLowerCase())) {
      pushToast({ type: 'error', message: '仅支持 PNG / JPG / WEBP / GIF 格式参考图' });
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      pushToast({ type: 'error', message: '参考图不能超过 10MB' });
      return;
    }
    const charId = selectedCharId;
    const formSession = formSessionRef.current;
    setItemFormError(null);
    setUploadingImage(true);
    try {
      const uploaded = await uploadWardrobeAsset(file);
      if (selectedCharIdRef.current !== charId || formSessionRef.current !== formSession) return;
      setItemForm((prev) => ({
        ...prev,
        image_asset_id: uploaded.asset_id,
        image_etag: uploaded.etag,
        image_url: uploaded.image_url,
        image_style: '',
      }));
      setTryonSourceAssetId(uploaded.asset_id);
      pushToast({
        type: 'success',
        message: fromPaste
          ? '已粘贴参考图，可点击「识图自动填写」或「生成上身图」'
          : '参考图上传成功，可点击「识图自动填写」提取穿搭信息',
      });
    } catch (err) {
      if (selectedCharIdRef.current !== charId || formSessionRef.current !== formSession) return;
      pushApiError(err, '上传服饰参考图失败');
    } finally {
      if (formSessionRef.current === formSession) {
        setUploadingImage(false);
      }
    }
  };

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    await uploadReferenceImageFile(file, false);
  };

  const uploadRefFileRef = useRef<(file: File, fromPaste?: boolean) => Promise<void>>(
    async () => {},
  );
  uploadRefFileRef.current = uploadReferenceImageFile;
  const isFormImageBusyRef = useRef<boolean>(false);
  isFormImageBusyRef.current = isFormImageBusy;

  // Silently support Ctrl+V image pasting while the Add/Edit form is open
  useEffect(() => {
    if (!showItemForm) return;
    const handleWindowPaste = (event: ClipboardEvent) => {
      if (lightbox !== null || document.querySelector('dialog[open]')) return;
      const clipboardData = event.clipboardData;
      const imageFile = extractClipboardImageFile(clipboardData);
      if (!imageFile) return;

      const activeEl = document.activeElement;
      const plainText = clipboardData?.getData('text/plain') ?? '';
      if (isEditableTextElement(activeEl) && plainText.trim().length > 0) {
        return;
      }

      event.preventDefault();
      if (isFormImageBusyRef.current) return;
      void uploadRefFileRef.current(imageFile, true);
    };

    window.addEventListener('paste', handleWindowPaste);
    return () => {
      window.removeEventListener('paste', handleWindowPaste);
    };
  }, [showItemForm, lightbox]);

  const handleRecognizeImage = async () => {
    if (!itemForm.image_asset_id || isFormImageBusy) return;
    const charId = selectedCharId;
    const formSession = formSessionRef.current;
    setItemFormError(null);
    setRecognizingImage(true);
    try {
      const res = await recognizeOutfitImage({
        asset_id: itemForm.image_asset_id,
        character_id: charId || undefined,
        hint_text: itemForm.name.trim() || undefined,
      });
      if (selectedCharIdRef.current !== charId || formSessionRef.current !== formSession) return;
      if (!res.is_clothing) {
        pushToast({
          type: 'info',
          message: '识图判断这张图片似乎不是服饰，已保留当前表单内容，你仍可手动填写',
        });
        return;
      }
      setItemForm((prev) => ({
        ...prev,
        name: res.name || prev.name,
        category: res.category ? toValidCategory(res.category) : prev.category,
        description: res.description || prev.description,
        visual_tags: res.visual_tags || prev.visual_tags,
        seasons: res.seasons.length > 0 ? res.seasons : prev.seasons,
        weatherTagsText:
          res.weather_tags.length > 0 ? res.weather_tags.join('，') : prev.weatherTagsText,
        image_asset_id: res.asset_id ?? prev.image_asset_id,
        image_etag: res.etag ?? prev.image_etag,
        image_url: res.image_url ?? prev.image_url,
      }));
      pushToast({ type: 'success', message: '识图完成，已自动填充服饰信息，可按需微调后保存' });
    } catch (err) {
      if (selectedCharIdRef.current !== charId || formSessionRef.current !== formSession) return;
      pushApiError(err, '识图自动填写失败');
    } finally {
      if (formSessionRef.current === formSession) {
        setRecognizingImage(false);
      }
    }
  };

  const isAccessoryInForm = itemForm.category === 'accessory';
  const hasModalTryonInput = Boolean(
    itemForm.image_asset_id ||
      itemForm.name.trim() ||
      itemForm.description.trim() ||
      itemForm.visual_tags.trim(),
  );
  const canTriggerModalTryon =
    Boolean(selectedCharId) && !isAccessoryInForm && !isFormImageBusy && hasModalTryonInput;

  const handleGenerateModalTryon = async () => {
    if (!selectedCharId || isAccessoryInForm || isFormImageBusy) return;
    if (!hasModalTryonInput) {
      setItemFormError(
        '请先上传参考图，或填写服饰名称、中文穿搭描写、英文视觉标签中的任意一项后再生成上身图。',
      );
      return;
    }
    const charId = selectedCharId;
    const charName = selectedChar?.name;
    const backend = refGenBackend;
    const formSession = formSessionRef.current;
    const sourceAssetId =
      tryonSourceAssetId ??
      (itemForm.image_asset_id && itemForm.image_style !== 'character_tryon'
        ? itemForm.image_asset_id
        : null);

    setItemFormError(null);
    setGeneratingTryon(true);
    try {
      const res = await generateWardrobeTryon(charId, {
        source_image_asset_id: sourceAssetId,
        name: itemForm.name.trim() || undefined,
        description: itemForm.description.trim() || undefined,
        visual_tags: itemForm.visual_tags.trim() || undefined,
        category: itemForm.category,
        auto_recognize: true,
        backend_override: backend,
      });
      if (selectedCharIdRef.current !== charId || formSessionRef.current !== formSession) return;

      const rec = res.recognized;
      const resolvedStyle: WardrobeImageStyle = res.image_style || 'character_tryon';
      setItemForm((prev) => {
        const wasTextBlank = !prev.name.trim() && !prev.description.trim();
        const recCategory =
          rec?.is_clothing && rec.category ? toValidCategory(rec.category) : null;
        return {
          ...prev,
          image_asset_id: res.image_asset_id || prev.image_asset_id,
          image_etag: res.image_etag ?? null,
          image_url: res.image_url || prev.image_url,
          image_style: resolvedStyle,
          name: prev.name.trim() ? prev.name : rec?.is_clothing && rec.name ? rec.name : prev.name,
          category:
            wasTextBlank && recCategory && recCategory !== 'accessory'
              ? recCategory
              : prev.category,
          description: prev.description.trim()
            ? prev.description
            : rec?.is_clothing && rec.description
              ? rec.description
              : prev.description,
          visual_tags: prev.visual_tags.trim()
            ? prev.visual_tags
            : rec?.is_clothing && rec.visual_tags
              ? rec.visual_tags
              : prev.visual_tags,
          seasons:
            prev.seasons.length > 0
              ? prev.seasons
              : rec?.is_clothing && rec.seasons.length > 0
                ? rec.seasons
                : prev.seasons,
          weatherTagsText: prev.weatherTagsText.trim()
            ? prev.weatherTagsText
            : rec?.is_clothing && rec.weather_tags.length > 0
              ? rec.weather_tags.join('，')
              : prev.weatherTagsText,
        };
      });

      const usedLabel = formatBackendDisplayName(res.backend_used, backend);
      pushToast({
        type: 'success',
        message: rec?.is_clothing
          ? `已生成白底全身定妆照（${usedLabel}），并已补全服饰信息，点击保存即可入库`
          : `已生成白底全身定妆照（${usedLabel}），点击保存即可入库`,
      });
    } catch (err) {
      if (selectedCharIdRef.current === charId && formSessionRef.current === formSession) {
        setItemFormError(formatTryonErrorMessage(err, charName));
      }
    } finally {
      if (selectedCharIdRef.current === charId && formSessionRef.current === formSession) {
        setGeneratingTryon(false);
      }
    }
  };

  const handleToggleFormSeason = (season: string) => {
    setItemForm((prev) => {
      const exists = prev.seasons.includes(season);
      return {
        ...prev,
        seasons: exists
          ? prev.seasons.filter((s) => s !== season)
          : [...prev.seasons, season],
      };
    });
  };

  const handleSubmitItemForm = async (event: FormEvent) => {
    event.preventDefault();
    if (!selectedCharId || isFormImageBusy) {
      return;
    }
    if (!itemForm.name.trim()) {
      pushToast({ type: 'error', message: '请填写服饰名称' });
      return;
    }
    if (!itemForm.description.trim()) {
      pushToast({ type: 'error', message: '请填写中文穿搭描写' });
      return;
    }
    const charId = selectedCharId;
    const formSession = formSessionRef.current;
    const editingId = itemForm.editingId;
    const trimmedName = itemForm.name.trim();
    const weatherTags = parseWeatherTags(itemForm.weatherTagsText);
    setItemFormError(null);
    setSavingItem(true);
    try {
      if (editingId) {
        await updateWardrobeItem(editingId, {
          name: itemForm.name,
          category: itemForm.category,
          description: itemForm.description,
          visual_tags: itemForm.visual_tags,
          seasons: itemForm.seasons,
          weather_tags: weatherTags,
          image_asset_id: itemForm.image_asset_id,
          image_etag: itemForm.image_etag,
          image_style: itemForm.image_style,
          is_favorite: itemForm.is_favorite,
        });
        if (selectedCharIdRef.current !== charId) return;
        pushToast({ type: 'success', message: `已保存「${trimmedName}」的修改` });
      } else {
        await createWardrobeItem({
          character_id: charId,
          name: itemForm.name,
          category: itemForm.category,
          description: itemForm.description,
          visual_tags: itemForm.visual_tags,
          seasons: itemForm.seasons,
          weather_tags: weatherTags,
          image_asset_id: itemForm.image_asset_id,
          image_etag: itemForm.image_etag,
          image_style: itemForm.image_style,
          source: 'user',
          is_favorite: itemForm.is_favorite,
        });
        if (selectedCharIdRef.current !== charId) return;
        pushToast({ type: 'success', message: `已将「${trimmedName}」收入衣橱` });
      }
      const editedWornItem =
        Boolean(editingId) &&
        currentOutfitRef.current?.wardrobe_item_id === editingId;
      if (formSessionRef.current === formSession) {
        closeItemForm();
      }
      await loadWardrobeData(charId, true);
      if (editedWornItem) {
        void refreshWorld();
      }
    } catch (err) {
      if (selectedCharIdRef.current === charId && formSessionRef.current === formSession) {
        pushApiError(err, editingId ? '更新服饰失败' : '新增服饰失败');
      }
    } finally {
      if (formSessionRef.current === formSession) {
        setSavingItem(false);
      }
    }
  };

  // --- Reference Image & Daily Outfit Preview Generation ---

  const handleSelectRefBackend = (backend: WardrobeRefGenBackend) => {
    userPickedRefBackendRef.current = true;
    if (!isRefBackendControlled) {
      setInternalRefGenBackend(backend);
    }
    onRefGenBackendChange?.(backend);
  };

  const formatBackendDisplayName = (
    backendUsed: string | null | undefined,
    fallback: WardrobeRefGenBackend,
  ): string => {
    if (backendUsed === 'gpt_image') return 'GPT Image';
    if (backendUsed === 'moss_image') return 'MOSS Image';
    if (backendUsed === 'nai_native') return 'NAI';
    return WARDROBE_BACKEND_FULL_LABEL[fallback];
  };

  const handleGenerateItemRefImage = async (
    item: WardrobeItem,
    backendOverride: WardrobeRefGenBackend = refGenBackend,
  ) => {
    if (!selectedCharId || generatingRefItemIds[item.id]) return;
    const charId = selectedCharId;
    const targetStyle = getDefaultRefImageStyle(item.category);
    setGeneratingRefItemIds((prev) => ({ ...prev, [item.id]: true }));
    try {
      const res = await wardrobeApi.generateWardrobeItemReferenceImage(item.id, {
        backend_override: backendOverride,
        style: targetStyle,
      });
      if (selectedCharIdRef.current !== charId) {
        void refreshWorld();
        return;
      }
      const resolvedStyle: WardrobeImageStyle =
        res.image_style || res.item.image_style || targetStyle;
      const updatedItem: WardrobeItem = { ...res.item, image_style: resolvedStyle };
      setItems((prev) => prev.map((it) => (it.id === item.id ? updatedItem : it)));
      setItemForm((prev) =>
        prev.editingId === item.id
          ? {
              ...prev,
              image_asset_id: updatedItem.image_asset_id,
              image_etag: updatedItem.image_etag,
              image_url: resolveWardrobeImageUrl(updatedItem),
              image_style: resolvedStyle,
            }
          : prev,
      );
      if (itemFormEditingIdRef.current === item.id) {
        setTryonSourceAssetId(null);
      }
      if (currentOutfitRef.current?.wardrobe_item_id === item.id) {
        setCurrentOutfit((prev) =>
          prev && prev.wardrobe_item_id === item.id
            ? {
                ...prev,
                image_asset_id: updatedItem.image_asset_id,
                image_etag: updatedItem.image_etag,
                image_url: resolveWardrobeImageUrl(updatedItem),
                image_style: resolvedStyle,
              }
            : prev,
        );
        void loadWardrobeData(charId, true);
        void refreshWorld();
      }
      const usedLabel = formatBackendDisplayName(res.backend_used, backendOverride);
      pushToast({
        type: 'success',
        message:
          resolvedStyle === 'character_tryon'
            ? `已为「${item.name}」生成白底全身定妆照（${usedLabel}）`
            : `已为「${item.name}」生成服饰参考图（${usedLabel}）`,
      });
    } catch (err) {
      if (selectedCharIdRef.current === charId) {
        pushApiError(err, '生成服饰参考图失败');
      }
    } finally {
      setGeneratingRefItemIds((prev) => {
        if (!prev[item.id]) return prev;
        const next = { ...prev };
        delete next[item.id];
        return next;
      });
    }
  };

  const handleGenerateFormItemRefImage = async (backend: WardrobeRefGenBackend) => {
    const editingId = itemForm.editingId;
    if (!selectedCharId || !editingId || isFormImageBusy) {
      return;
    }
    const charId = selectedCharId;
    const formSession = formSessionRef.current;
    const itemName = itemForm.name.trim() || '当前服饰';
    const targetStyle = getDefaultRefImageStyle(itemForm.category);
    setItemFormError(null);
    setGeneratingFormRefBackend(backend);
    setGeneratingRefItemIds((prev) => ({ ...prev, [editingId]: true }));
    try {
      const res = await wardrobeApi.generateWardrobeItemReferenceImage(editingId, {
        backend_override: backend,
        style: targetStyle,
      });
      if (selectedCharIdRef.current !== charId) {
        void refreshWorld();
        return;
      }
      const resolvedStyle: WardrobeImageStyle =
        res.image_style || res.item.image_style || targetStyle;
      const updatedItem: WardrobeItem = { ...res.item, image_style: resolvedStyle };
      const nextUrl = resolveWardrobeImageUrl(updatedItem);
      setItemForm((prev) =>
        prev.editingId === editingId
          ? {
              ...prev,
              image_asset_id: updatedItem.image_asset_id,
              image_etag: updatedItem.image_etag,
              image_url: nextUrl,
              image_style: resolvedStyle,
            }
          : prev,
      );
      if (itemFormEditingIdRef.current === editingId) {
        setTryonSourceAssetId(null);
      }
      setItems((prev) => prev.map((it) => (it.id === editingId ? updatedItem : it)));
      if (currentOutfitRef.current?.wardrobe_item_id === editingId) {
        setCurrentOutfit((prev) =>
          prev && prev.wardrobe_item_id === editingId
            ? {
                ...prev,
                image_asset_id: updatedItem.image_asset_id,
                image_etag: updatedItem.image_etag,
                image_url: nextUrl,
                image_style: resolvedStyle,
              }
            : prev,
        );
        void loadWardrobeData(charId, true);
        void refreshWorld();
      }
      const usedLabel = formatBackendDisplayName(res.backend_used, backend);
      pushToast({
        type: 'success',
        message:
          resolvedStyle === 'character_tryon'
            ? `已为「${itemName}」生成白底全身定妆照（${usedLabel}）`
            : `已为「${itemName}」生成服饰参考图（${usedLabel}）`,
      });
    } catch (err) {
      if (selectedCharIdRef.current === charId) {
        pushApiError(err, '生成服饰参考图失败');
      }
    } finally {
      if (selectedCharIdRef.current === charId && formSessionRef.current === formSession) {
        setGeneratingFormRefBackend(null);
      }
      setGeneratingRefItemIds((prev) => {
        if (!prev[editingId]) return prev;
        const next = { ...prev };
        delete next[editingId];
        return next;
      });
    }
  };

  const handleGenerateDailyPreview = async () => {
    if (!selectedChar || generatingDailyPreviewCharId === selectedChar.id) return;
    const charId = selectedChar.id;
    const charName = selectedChar.name;
    const backend = refGenBackend;
    setGeneratingDailyPreviewCharId(charId);
    try {
      const res = await wardrobeApi.generateDailyOutfitPreview({
        character_id: charId,
        backend_override: backend,
        date: localDate || undefined,
      });
      if (selectedCharIdRef.current === charId) {
        setCurrentOutfit(res.current_outfit);
        void loadWardrobeData(charId, true);
      }
      void refreshWorld();
      const usedLabel = formatBackendDisplayName(res.backend_used, backend);
      pushToast({
        type: 'success',
        message: `已为「${charName}」生成今日穿搭预览图（${usedLabel}）`,
      });
    } catch (err) {
      if (selectedCharIdRef.current === charId) {
        pushApiError(err, '生成今日穿搭图失败');
      }
    } finally {
      setGeneratingDailyPreviewCharId((cur) => (cur === charId ? null : cur));
    }
  };

  // --- Card Actions ---

  const handleWearItem = async (item: WardrobeItem) => {
    if (!selectedCharId || wearingItemId) return;
    const charId = selectedCharId;
    setWearingItemId(item.id);
    try {
      const res = await wearOutfit({
        character_id: charId,
        date: localDate || undefined,
        wardrobe_item_id: item.id,
        source: 'manual',
      });
      if (selectedCharIdRef.current !== charId) return;
      if (res.current_outfit) {
        setCurrentOutfit(res.current_outfit);
      }
      pushToast({
        type: 'success',
        message: `${selectedChar?.name ?? '角色'}已换上「${item.name}」`,
      });
      await loadWardrobeData(charId, true);
      void refreshWorld();
    } catch (err) {
      pushApiError(err, '换装失败');
    } finally {
      setWearingItemId(null);
    }
  };

  const handleToggleFavorite = async (item: WardrobeItem) => {
    if (togglingFavId === item.id) return;
    const charId = selectedCharId;
    setTogglingFavId(item.id);
    try {
      const updated = await updateWardrobeItem(item.id, {
        is_favorite: !item.is_favorite,
      });
      if (selectedCharIdRef.current !== charId) return;
      setItems((prev) => prev.map((it) => (it.id === item.id ? updated : it)));
    } catch (err) {
      if (selectedCharIdRef.current !== charId) return;
      pushApiError(err, '更新收藏状态失败');
    } finally {
      setTogglingFavId(null);
    }
  };

  const handleConfirmDelete = async (item: WardrobeItem) => {
    if (!selectedCharId || deletingItemId) return;
    const charId = selectedCharId;
    setDeletingItemId(item.id);
    try {
      await deleteWardrobeItem(item.id);
      if (selectedCharIdRef.current !== charId) return;
      setConfirmDeleteId(null);
      if (showItemForm && itemForm.editingId === item.id) {
        closeItemForm();
      }
      pushToast({ type: 'success', message: `已从衣橱移除「${item.name}」` });
      await loadWardrobeData(charId, true);
      void refreshWorld();
    } catch (err) {
      pushApiError(err, '删除服饰失败');
    } finally {
      setDeletingItemId(null);
    }
  };

  // --- Filtered Grid Items ---

  const categoryCounts = useMemo(() => {
    const counts: Record<string, number> = { all: items.length, favorite: 0 };
    for (const cat of WARDROBE_CATEGORIES) counts[cat] = 0;
    for (const item of items) {
      if (item.is_favorite) counts.favorite += 1;
      const cat = toValidCategory(item.category);
      counts[cat] = (counts[cat] ?? 0) + 1;
    }
    return counts;
  }, [items]);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return items.filter((item) => {
      if (activeCategory !== 'all' && toValidCategory(item.category) !== activeCategory) {
        return false;
      }
      if (favoriteOnly && !item.is_favorite) {
        return false;
      }
      if (!q) return true;
      const hay = [
        item.name,
        item.description,
        item.visual_tags,
        ...item.weather_tags,
        ...item.seasons.map((s) => SEASON_SHORT_MAP[s] ?? s),
        getWardrobeCategoryMeta(item.category).label,
      ]
        .join(' ')
        .toLowerCase();
      return hay.includes(q);
    });
  }, [items, activeCategory, favoriteOnly, searchQuery]);

  const wear = wearState(currentOutfit);
  // The backend only persists `free_layers` for free-dressing outfits; keep it
  // out of the shared type since it is an optional, additive payload field.
  const hasFreeLayers = Boolean(
    (currentOutfit as { free_layers?: { pieces?: unknown } } | null | undefined)?.free_layers?.pieces,
  );
  const currentOutfitImageUrl = wear === 'worn' ? resolveWardrobeImageUrl(currentOutfit) : null;
  const currentOutfitCatMeta = getWardrobeCategoryMeta(currentOutfit?.category);
  const currentOutfitSourceMeta =
    OUTFIT_SOURCE_META[currentOutfit?.source ?? 'daily_gen'] ?? OUTFIT_SOURCE_META.daily_gen;
  const currentVisualTagList = useMemo(
    () => (currentOutfit?.visual_tags ? splitVisualTags(currentOutfit.visual_tags) : []),
    [currentOutfit?.visual_tags],
  );
  const isLocked = Boolean(currentOutfit?.locked_by_user);
  const refBackendShortLabel = WARDROBE_BACKEND_SHORT_LABEL[refGenBackend];
  const refBackendFullLabel = WARDROBE_BACKEND_FULL_LABEL[refGenBackend];
  const isGeneratingDailyPreview = Boolean(
    selectedChar && generatingDailyPreviewCharId === selectedChar.id,
  );

  const refBackendSelectorBar = !embedded ? (
    <div
      data-testid="wardrobe-ref-backend-selector"
      role="group"
      aria-labelledby={refBackendLabelId}
      className="rounded-2xl bg-[#FFFDFA] border border-[#E8E0D5] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2.5 shadow-[0_1px_6px_rgba(44,37,32,0.03)]"
    >
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        <span
          id={refBackendLabelId}
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#2C2520] shrink-0"
        >
          <Sparkles className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
          <span>参考图生图渠道</span>
        </span>

        <div className="inline-flex flex-wrap items-center gap-1.5">
          {([
            ['nai_native', 'wardrobe-ref-backend-nai', 'NAI'],
            ['moss_image', 'wardrobe-ref-backend-moss', 'MOSS Image'],
            ['gpt_image', 'wardrobe-ref-backend-gpt', 'GPT Image'],
          ] as const).map(([backendKey, testId, label]) => {
            const active = refGenBackend === backendKey;
            const isConfigured = configuredBackends
              ? (configuredBackends[backendKey] ?? null)
              : null;
            return (
              <button
                key={backendKey}
                type="button"
                data-testid={testId}
                aria-pressed={active}
                onClick={() => handleSelectRefBackend(backendKey)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border text-xs font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                  active
                    ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] shadow-2xs'
                    : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#534A43] hover:border-[#D4C5B4]'
                }`}
              >
                {active && <Check className="w-3 h-3 shrink-0" aria-hidden="true" />}
                {isConfigured !== null && (
                  <span
                    aria-hidden="true"
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      isConfigured ? 'bg-[#4B8A64]' : 'bg-[#C4A484]'
                    }`}
                  />
                )}
                <span>{label}</span>
                {isConfigured === false && (
                  <span className="px-1.5 py-0.5 rounded-md bg-[#F3ECE2] text-[#8C7F74] text-[10px] font-medium">
                    未配 Key
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </div>

      <p className="text-[11px] text-[#8C7F74]">
        服饰参考图默认生成白底全身定妆照（配饰为单品展示图），当前使用所选渠道
      </p>
    </div>
  ) : null;

  const refBackendCompactPill = embedded ? (
    <div
      data-testid="wardrobe-ref-backend-selector"
      role="group"
      aria-label="参考图生图渠道"
      className="inline-flex items-center gap-0.5 p-0.5 rounded-xl bg-[#F4EFE7] border border-[#E8E0D5] shrink-0"
    >
      <Sparkles className="w-3 h-3 text-[#C86D4E] ml-1.5 mr-0.5 shrink-0" aria-hidden="true" />
      {([
        ['nai_native', 'wardrobe-ref-backend-nai', 'NAI', 'NAI'],
        ['moss_image', 'wardrobe-ref-backend-moss', 'MOSS', 'MOSS Image'],
        ['gpt_image', 'wardrobe-ref-backend-gpt', 'GPT', 'GPT Image'],
      ] as const).map(([backendKey, testId, shortLabel, fullLabel]) => {
        const active = refGenBackend === backendKey;
        const isConfigured = configuredBackends
          ? (configuredBackends[backendKey] ?? null)
          : null;
        const statusText =
          isConfigured === null ? '' : isConfigured ? '（已配置）' : '（未配 Key）';
        return (
          <button
            key={backendKey}
            type="button"
            data-testid={testId}
            aria-pressed={active}
            title={`${fullLabel}${statusText} · 切换参考图生图渠道`}
            onClick={() => handleSelectRefBackend(backendKey)}
            className={`inline-flex items-center gap-1 px-2 py-1 min-h-7 rounded-[10px] border text-[11px] font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
              active
                ? 'bg-[#FFFDFA] border-[#E0C3B4] text-[#B35B3D] shadow-2xs'
                : 'border-transparent text-[#534A43] hover:text-[#2C2520]'
            }`}
          >
            {isConfigured !== null && (
              <span
                aria-hidden="true"
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  isConfigured ? 'bg-[#4B8A64]' : 'bg-[#C4A484]'
                }`}
              />
            )}
            <span>{shortLabel}</span>
            {isConfigured === false && (
              <span className="visually-hidden">（未配 Key）</span>
            )}
          </button>
        );
      })}
    </div>
  ) : null;

  const actionButtons = (
    <div
      className={
        embedded
          ? 'flex flex-wrap items-center gap-1.5 sm:gap-2 w-full sm:w-auto'
          : 'flex flex-wrap items-center gap-2'
      }
    >
      <button
        type="button"
        data-testid="wardrobe-generate-starter-btn"
        disabled={!selectedCharId || generatingStarter || savingStarter}
        aria-busy={generatingStarter || undefined}
        onClick={() => void handleGenerateStarter()}
        className={`inline-flex items-center gap-1.5 rounded-xl bg-[#FFFDFA] hover:bg-[#FAF7F2] border border-[#DFD2C0] hover:border-[#C86D4E] disabled:opacity-55 text-[#534A43] hover:text-[#B35B3D] text-xs font-semibold motion-safe:transition-colors whitespace-nowrap cursor-pointer ${FOCUS_RING_CLS} ${
          embedded ? 'px-2.5 sm:px-3 py-1.5 min-h-[34px]' : 'px-3 sm:px-3.5 py-2'
        }`}
      >
        {generatingStarter ? (
          <Loader2
            className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E] shrink-0"
            aria-hidden="true"
          />
        ) : (
          <Sparkles className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
        )}
        <span>
          {generatingStarter ? 'AI 生成中…' : embedded ? '生成初始衣橱' : '一键生成初始衣橱'}
        </span>
      </button>

      <button
        type="button"
        data-testid="wardrobe-add-btn"
        disabled={!selectedCharId}
        onClick={handleOpenAddForm}
        className={`inline-flex items-center gap-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold shadow-xs motion-safe:transition-colors whitespace-nowrap cursor-pointer ${FOCUS_RING_CLS} ${
          embedded ? 'px-3 py-1.5 min-h-[34px]' : 'px-3.5 sm:px-4 py-2'
        }`}
      >
        <Plus className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>新增服饰</span>
      </button>

      <button
        type="button"
        onClick={() => selectedCharId && void loadWardrobeData(selectedCharId, false)}
        disabled={loading || !selectedCharId}
        aria-label="刷新衣橱"
        aria-busy={loading || undefined}
        className={`inline-flex items-center justify-center rounded-xl bg-[#FFFDFA] border border-[#E8E0D5] hover:bg-[#FAF7F2] disabled:opacity-55 text-[#6E6259] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
          embedded ? 'min-w-[34px] min-h-[34px] p-1.5 ml-auto sm:ml-0' : 'min-w-9 min-h-9 p-2'
        }`}
      >
        <RefreshCw
          className={`w-4 h-4 ${loading ? 'motion-safe:animate-spin' : ''}`}
          aria-hidden="true"
        />
      </button>
    </div>
  );

  const weatherDisplayText = `今日天气：${townWeather || '晴朗微风'}`;

  const weatherCapsule = editingWeather ? (
    <div
      data-testid="wardrobe-weather-badge"
      className="inline-flex flex-wrap items-center gap-1.5 px-2.5 py-1.5 rounded-2xl bg-[#EEF5F7] border border-[#BFD9E3] text-xs text-[#2F5B6B] max-w-full min-w-0"
    >
      <CloudSun className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      <label htmlFor={weatherInputId} className="visually-hidden">
        今日{worldShortName}天气
      </label>
      <input
        id={weatherInputId}
        name="town_weather"
        type="text"
        data-testid="wardrobe-weather-input"
        value={weatherDraft}
        maxLength={24}
        enterKeyHint="done"
        onChange={(e) => setWeatherDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault();
            // IME-safe check (native isComposing + keyCode 229 fallback for Safari)
            if (e.nativeEvent.isComposing || e.keyCode === 229) return;
            void handleSaveWeather();
          } else if (e.key === 'Escape') {
            if (e.nativeEvent.isComposing || e.keyCode === 229) return;
            handleCloseWeatherEdit();
          }
        }}
        placeholder="如：晴朗微凉、小雨微湿"
        autoFocus
        className="w-36 sm:w-44 max-w-full px-2 py-1 rounded-lg bg-white border border-[#C9DFE8] text-xs text-[#2C2520] focus:border-[#3F5872] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3F5872]"
      />
      <button
        type="button"
        data-testid="wardrobe-weather-save-btn"
        disabled={savingWeather}
        onClick={() => void handleSaveWeather()}
        className="inline-flex items-center gap-1 px-2.5 py-1 min-h-7 rounded-lg bg-[#3F5872] hover:bg-[#32475D] disabled:opacity-55 text-white text-[11px] font-semibold cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3F5872]"
      >
        {savingWeather ? (
          <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
        ) : (
          <Check className="w-3 h-3" aria-hidden="true" />
        )}
        <span>保存</span>
      </button>
      <button
        type="button"
        disabled={savingWeather}
        onClick={handleCloseWeatherEdit}
        aria-label="取消修改天气"
        className="min-w-7 min-h-7 inline-flex items-center justify-center p-1.5 rounded-lg text-[#5C7484] hover:bg-white/70 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3F5872]"
      >
        <X className="w-3.5 h-3.5" aria-hidden="true" />
      </button>
    </div>
  ) : (
    <button
      ref={weatherTriggerRef}
      type="button"
      data-testid="wardrobe-weather-badge"
      onClick={handleOpenWeatherEdit}
      aria-label={`${weatherDisplayText}，点击微调今日${worldShortName}天气`}
      title={`点击微调今日${worldShortName}天气（最多 24 字）`}
      className="inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 min-h-[34px] rounded-full bg-[#EEF5F7] hover:bg-[#E3EFF3] border border-[#D4E6EC] text-xs font-medium text-[#2F5B6B] motion-safe:transition-colors cursor-pointer max-w-full min-w-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3F5872]"
    >
      <CloudSun className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      <span className="truncate">{weatherDisplayText}</span>
      <Edit3 className="w-3 h-3 opacity-70 shrink-0" aria-hidden="true" />
    </button>
  );

  const outfitDescriptionText = currentOutfit?.description || '暂未填写详细穿搭描写';
  const isLongOutfitDesc = outfitDescriptionText.length > 56;

  const heroActionButtons = (
    <div
      className={
        embedded
          ? 'pt-2 border-t border-[#F2ECE3] flex flex-wrap items-center gap-1.5 sm:gap-2'
          : 'flex flex-wrap items-center gap-2'
      }
    >
      <button
        type="button"
        data-testid="wardrobe-gen-daily-preview-btn"
        disabled={!selectedChar || isGeneratingDailyPreview}
        aria-busy={isGeneratingDailyPreview || undefined}
        onClick={() => void handleGenerateDailyPreview()}
        className={`inline-flex items-center gap-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white font-semibold shadow-xs motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
          embedded ? 'px-2.5 sm:px-3 py-1.5 min-h-8 text-[11px] sm:text-xs' : 'px-3 py-1.5 text-xs'
        }`}
      >
        {isGeneratingDailyPreview ? (
          <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
        ) : (
          <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        )}
        <span>
          {isGeneratingDailyPreview
            ? '穿搭图生成中…'
            : embedded
              ? `生成穿搭图（${refBackendShortLabel}）`
              : `生成今日穿搭图（${refBackendShortLabel}）`}
        </span>
      </button>

      <button
        type="button"
        data-testid="wardrobe-lock-btn"
        disabled={!selectedCharId || lockingOutfit}
        aria-pressed={isLocked}
        title={isLocked ? '点击解除今日穿搭锁定' : '锁定今日穿搭，日程重生成不会覆盖'}
        onClick={() => void handleToggleOutfitLock()}
        className={`inline-flex items-center gap-1 rounded-xl border font-semibold motion-safe:transition-colors disabled:opacity-55 cursor-pointer ${FOCUS_RING_CLS} ${
          embedded ? 'px-2 sm:px-3 py-1.5 min-h-8 text-[11px] sm:text-xs' : 'px-3 py-1.5 text-xs gap-1.5'
        } ${
          isLocked
            ? 'bg-[#3F5872] hover:bg-[#32475D] border-[#3F5872] text-white shadow-xs'
            : 'bg-white hover:bg-[#EEF2F7] border-[#E8E0D5] hover:border-[#3F5872] text-[#534A43] hover:text-[#3F5872]'
        }`}
      >
        {lockingOutfit ? (
          <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
        ) : isLocked ? (
          <Lock className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        ) : (
          <Unlock className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        )}
        <span>
          {isLocked ? (
            '已锁定'
          ) : embedded ? (
            <>
              锁定<span className="hidden sm:inline">今日穿搭</span>
            </>
          ) : (
            '锁定今日穿搭'
          )}
        </span>
      </button>

      <button
        type="button"
        data-testid="wardrobe-custom-outfit-btn"
        disabled={!selectedCharId}
        aria-expanded={showCustomOutfitForm}
        title="自定义今日穿搭、配饰与小状态"
        onClick={handleOpenCustomOutfitForm}
        className={`inline-flex items-center gap-1 rounded-xl border font-medium motion-safe:transition-colors disabled:opacity-55 cursor-pointer ${FOCUS_RING_CLS} ${
          embedded ? 'px-2 sm:px-3 py-1.5 min-h-8 text-[11px] sm:text-xs' : 'px-3 py-1.5 text-xs gap-1.5'
        } ${
          showCustomOutfitForm
            ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D]'
            : 'bg-[#FAF7F2] hover:bg-[#F3ECE2] border-[#E8E0D5] text-[#534A43]'
        }`}
      >
        <Edit3 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>
          {embedded ? (
            <>
              自定义<span className="hidden sm:inline">穿搭/状态</span>
            </>
          ) : (
            '自定义今日穿搭/状态'
          )}
        </span>
      </button>

      <button
        type="button"
        data-testid="wardrobe-logs-toggle-btn"
        aria-expanded={showLogs}
        title="展开或收起最近换装记录"
        onClick={() => setShowLogs((v) => !v)}
        className={`inline-flex items-center gap-1 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] hover:bg-[#F3ECE2] font-medium text-[#534A43] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
          embedded ? 'px-2 sm:px-3 py-1.5 min-h-8 text-[11px] sm:text-xs sm:ml-auto' : 'px-3 py-1.5 text-xs gap-1.5'
        }`}
      >
        <Clock className="w-3.5 h-3.5 text-[#8C7F74] shrink-0" aria-hidden="true" />
        <span>
          {embedded ? (
            <>
              <span className="hidden sm:inline">换装</span>记录
            </>
          ) : (
            '换装记录'
          )}
        </span>
        {outfitLogs.length > 0 && (
          <span className="px-1.5 py-0.5 rounded-full bg-white border border-[#E8E0D5] text-[10px] font-semibold text-[#6E6259]">
            {outfitLogs.length}
          </span>
        )}
        {showLogs ? (
          <ChevronUp className="w-3.5 h-3.5 text-[#8C7F74] shrink-0" aria-hidden="true" />
        ) : (
          <ChevronDown className="w-3.5 h-3.5 text-[#8C7F74] shrink-0" aria-hidden="true" />
        )}
      </button>
    </div>
  );

  return (
    <div
      data-testid="wardrobe-page"
      className={
        embedded
          ? 'space-y-3 sm:space-y-4'
          : 'max-w-5xl mx-auto w-full px-3.5 sm:px-6 py-5 sm:py-7 space-y-5'
      }
    >
      {embedded ? (
        /* Slim Embedded Wardrobe Toolbar (Weather + Compact Channel Pill + Compact Actions) */
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center justify-between sm:justify-start gap-2 w-full sm:w-auto min-w-0">
            {weatherCapsule}
            {refBackendCompactPill}
          </div>
          {actionButtons}
        </div>
      ) : (
        <>
          {/* Top Page Header & Primary Actions */}
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="flex items-center gap-2.5">
                <div className="w-9 h-9 rounded-2xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#C86D4E] flex items-center justify-center shrink-0">
                  <Shirt className="w-5 h-5" aria-hidden="true" />
                </div>
                <div className="min-w-0">
                  <h1 className="text-lg sm:text-2xl font-bold tracking-tight text-[#2C2520]">
                    衣橱与每日穿搭
                  </h1>
                  <p className="text-xs text-[#6E6259]">
                    按角色独立管理服饰与参考图，聊天换装、送新衣与今日天气会实时联动
                  </p>
                </div>
              </div>
            </div>

            {actionButtons}
          </div>

          {/* Character Switcher + Today's Weather Micro-Edit Capsule */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-nowrap items-center gap-2 overflow-x-auto no-scrollbar tide-tab-scroll py-1 px-1 -my-1 -mx-1 max-w-full">
              {enabledChars.length === 0 ? (
                <span className="text-xs text-[#8C7F74]">
                  暂无角色，请先点击上方「新增角色」添加角色。
                </span>
              ) : (
                enabledChars.map((ch) => {
                  const active = ch.id === selectedCharId;
                  return (
                    <button
                      key={ch.id}
                      type="button"
                      data-testid={`wardrobe-char-tab-${ch.id}`}
                      aria-pressed={active}
                      onClick={() => handleSelectCharacter(ch.id)}
                      className={`shrink-0 inline-flex items-center gap-2 px-3.5 py-2 rounded-2xl border text-xs font-semibold whitespace-nowrap motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
                        active
                          ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D] shadow-xs'
                          : 'bg-[#FFFDFA] border-[#E8E0D5] text-[#534A43] hover:border-[#D4C5B4]'
                      }`}
                    >
                      <StorybookAvatar char={ch} size={24} />
                      <span>{ch.name}</span>
                      {ch.room_name && (
                        <span className="text-[11px] font-normal opacity-75 hidden sm:inline">
                          · {ch.room_name}
                        </span>
                      )}
                    </button>
                  );
                })
              )}
            </div>

            {weatherCapsule}
          </div>

          {/* Reference Image Backend Selector Bar (Standalone mode only) */}
          {refBackendSelectorBar}
        </>
      )}

      {selectedCharId && (
        <FreeDressingPanel key={selectedCharId} characterId={selectedCharId} outfit={currentOutfit} onSaved={() => {
          if (selectedCharIdRef.current === selectedCharId) void loadWardrobeData(selectedCharId, true);
        }} />
      )}

      {/* Hero Card: Current Outfit */}
      <section
        data-testid="wardrobe-current-card"
        className={
          embedded
            ? 'bg-[#FFFDFA] border border-[#E8E0D5] rounded-2xl sm:rounded-3xl p-3 sm:p-4 shadow-[0_2px_12px_rgba(44,37,32,0.04)] space-y-2.5 sm:space-y-3'
            : 'bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-4 sm:p-5 shadow-[0_2px_14px_rgba(44,37,32,0.04)] space-y-4'
        }
      >
        {!embedded && (
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FCEEE8] border border-[#F3D5C8] text-[11px] font-semibold text-[#B35B3D]">
                <span className="w-1.5 h-1.5 rounded-full bg-[#C86D4E]" aria-hidden="true" />
                <span>{selectedChar ? `${selectedChar.name} · 此刻穿着` : '此刻穿着'}</span>
              </span>

              {currentOutfit && (
                <span
                  className={`inline-flex items-center px-2.5 py-1 rounded-full border text-[11px] font-medium ${currentOutfitSourceMeta.badgeCls}`}
                >
                  {currentOutfitSourceMeta.label}
                </span>
              )}

              {(currentOutfit?.local_date || localDate) && (
                <span className="text-[11px] text-[#8C7F74]">
                  {currentOutfit?.local_date || localDate}
                </span>
              )}

              {isLocked && (
                <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#EEF2F7] border border-[#D3DFEC] text-[11px] font-semibold text-[#3F5872]">
                  <Lock className="w-3 h-3" aria-hidden="true" />
                  <span>已锁定今日穿搭</span>
                </span>
              )}
            </div>

            {heroActionButtons}
          </div>
        )}

        {!loading
          && (wear === 'empty' || hasFreeLayers)
          && <div className="rounded-2xl border border-[#E8E0D5] bg-[#FAF7F2] px-4 py-3 text-xs leading-5 text-[#5C5148] [overflow-wrap:anywhere]">
          <strong className="rounded-full bg-white px-2.5 py-1 text-[#B35B3D]">
            {wear === 'empty' ? '已卸下' : wear === 'worn' ? '穿戴中' : '穿戴未知'}
          </strong>
          {wear === 'empty' && <p className="mt-2">上一套 · {currentOutfit?.name || '未命名'}（仅作记录）</p>}
          {wear === 'empty' && <p>状态 · {currentOutfit?.state_note}</p>}
          <details className="mt-2">
            <summary className="cursor-pointer list-none font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] [&::-webkit-details-marker]:hidden">穿搭解析 · 生图前预览</summary>
            <p className="mt-2">{wear === 'unknown' ? '暂无穿搭记录，可能采用默认设置。' : wear === 'empty' ? '不传入上一套服装的名称、描述、配饰及试穿图。' : '当前穿搭提供的服装标签'}</p>
            {currentOutfit && <p>{wear === 'empty' ? '排除' : '保留'} · {currentOutfit.visual_tags?.trim() || '无标签'}</p>}
            <p className="mt-2 text-[#6E6259]">仅根据当前穿搭记录推算，不是最终提示词。</p>
          </details>
        </div>}
        {/* Hero Main Outfit Body */}
        {loading && !currentOutfit && items.length === 0 ? (
          <div className="flex items-center gap-3.5 motion-safe:animate-pulse">
            <div
              className={
                embedded
                  ? 'w-[78px] h-[78px] sm:w-24 sm:h-24 rounded-xl sm:rounded-2xl bg-[#F2ECE3] shrink-0'
                  : 'w-24 h-24 rounded-2xl bg-[#F2ECE3] shrink-0'
              }
            />
            <div className="flex-1 space-y-2">
              <div className="h-4 w-36 rounded-lg bg-[#F2ECE3]" />
              <div className="h-3.5 w-full rounded-lg bg-[#F2ECE3]" />
              <div className="h-3.5 w-2/3 rounded-lg bg-[#F2ECE3]" />
            </div>
          </div>
        ) : wear === 'empty' ? null : currentOutfit ? (
          <div
            className={
              embedded
                ? 'flex flex-row gap-3 sm:gap-4 items-start'
                : 'flex flex-col sm:flex-row gap-4 items-start'
            }
          >
            {currentOutfitImageUrl ? (
              <button
                type="button"
                onClick={() =>
                  setLightbox({
                    src: currentOutfitImageUrl,
                    alt: currentOutfit.name || '当前穿搭参考图',
                    caption: [currentOutfit.name, currentOutfit.description]
                      .filter(Boolean)
                      .join(' — '),
                  })
                }
                aria-label="点击查看大图"
                className={`relative group overflow-hidden border border-[#E8E0D5] shrink-0 cursor-zoom-in shadow-xs flex items-center justify-center p-1 ${FOCUS_RING_CLS} ${
                  currentOutfit.image_style === 'character_tryon'
                    ? 'bg-[#FFFDF9]'
                    : 'bg-gradient-to-b from-[#F8F3EB] to-[#F1EAE0]'
                } ${
                  embedded
                    ? 'w-[78px] h-[78px] sm:w-24 sm:h-24 rounded-xl sm:rounded-2xl'
                    : 'w-28 h-28 sm:w-32 sm:h-32 rounded-2xl'
                }`}
              >
                <img
                  src={currentOutfitImageUrl}
                  alt={currentOutfit.name || '当前穿搭'}
                  decoding="async"
                  className="max-w-full max-h-full w-auto h-auto object-contain rounded-lg shadow-[0_1px_4px_rgba(44,37,32,0.08)] motion-safe:group-hover:scale-[1.03] motion-safe:transition-transform duration-200"
                />
                <span
                  aria-hidden="true"
                  className={`absolute rounded-lg bg-black/55 text-white text-[10px] inline-flex items-center gap-0.5 opacity-90 sm:opacity-0 sm:group-hover:opacity-100 motion-safe:transition-opacity ${
                    embedded ? 'bottom-1 right-1 p-1 sm:px-1.5 sm:py-0.5' : 'bottom-1.5 right-1.5 px-1.5 py-0.5'
                  }`}
                >
                  <Eye className="w-3 h-3" aria-hidden="true" />
                  <span className={embedded ? 'hidden sm:inline' : ''}>大图</span>
                </span>
              </button>
            ) : (
              <div
                className={`bg-[#FAF7F2] border border-dashed border-[#DFD2C0] text-[#B8A898] flex flex-col items-center justify-center gap-1 shrink-0 ${
                  embedded
                    ? 'w-[78px] h-[78px] sm:w-24 sm:h-24 rounded-xl sm:rounded-2xl'
                    : 'w-20 h-20 sm:w-24 sm:h-24 rounded-2xl'
                }`}
              >
                <Shirt className={embedded ? 'w-5 h-5' : 'w-6 h-6'} aria-hidden="true" />
                <span className="text-[10px]">{embedded ? '暂无图' : '暂无参考图'}</span>
              </div>
            )}

            <div className={embedded ? 'flex-1 min-w-0 space-y-1.5' : 'flex-1 min-w-0 space-y-2.5'}>
              {embedded && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F3D5C8] text-[10px] font-semibold text-[#B35B3D]">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#C86D4E]" aria-hidden="true" />
                    <span>此刻穿着</span>
                  </span>
                  <span
                    className={`inline-flex items-center px-2 py-0.5 rounded-full border text-[10px] font-medium ${currentOutfitSourceMeta.badgeCls}`}
                  >
                    {currentOutfitSourceMeta.label}
                  </span>
                  <span
                    className={`inline-flex items-center px-2 py-0.5 rounded-full border text-[10px] font-semibold ${currentOutfitCatMeta.badgeCls}`}
                  >
                    {currentOutfitCatMeta.label}
                  </span>
                  {isLocked && (
                    <span className="inline-flex items-center gap-0.5 px-2 py-0.5 rounded-full bg-[#EEF2F7] border border-[#D3DFEC] text-[10px] font-semibold text-[#3F5872]">
                      <Lock className="w-2.5 h-2.5" aria-hidden="true" />
                      <span>已锁定</span>
                    </span>
                  )}
                  {(currentOutfit.local_date || localDate) && (
                    <span className="hidden sm:inline text-[11px] text-[#8C7F74] ml-auto">
                      {currentOutfit.local_date || localDate}
                    </span>
                  )}
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2">
                <h2
                  className={
                    embedded
                      ? 'text-sm sm:text-base font-bold text-[#2C2520] leading-snug break-words [text-wrap:balance]'
                      : 'text-base sm:text-lg font-bold text-[#2C2520] break-words [text-wrap:balance]'
                  }
                >
                  {currentOutfit.name || '今日穿搭'}
                </h2>
                {!embedded && (
                  <span
                    className={`inline-flex items-center px-2.5 py-0.5 rounded-full border text-[11px] font-semibold ${currentOutfitCatMeta.badgeCls}`}
                  >
                    {currentOutfitCatMeta.label}
                  </span>
                )}
              </div>

              <p
                className={
                  embedded
                    ? `text-xs sm:text-[13px] text-[#433A33] leading-relaxed whitespace-pre-wrap break-words [text-wrap:pretty] ${
                        !showFullOutfitDesc && isLongOutfitDesc ? 'line-clamp-2 sm:line-clamp-3' : ''
                      }`
                    : 'text-sm text-[#433A33] leading-relaxed whitespace-pre-wrap break-words [text-wrap:pretty]'
                }
              >
                {outfitDescriptionText}
              </p>

              {(currentOutfit.accessories_text || currentOutfit.state_note) && (
                <div className="flex flex-wrap gap-1.5 pt-0.5">
                  {currentOutfit.accessories_text && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] text-[#5C5047]">
                      <Sparkles className="w-3 h-3 text-[#C86D4E] shrink-0" aria-hidden="true" />
                      <span className="font-medium text-[#8C7F74]">配饰：</span>
                      <span className="break-words">{currentOutfit.accessories_text}</span>
                    </span>
                  )}
                  {currentOutfit.state_note && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-[#EEF4F0] border border-[#CFE3D6] text-[11px] text-[#3F6B51]">
                      <Heart className="w-3 h-3 shrink-0" aria-hidden="true" />
                      <span className="font-medium">小状态：</span>
                      <span className="break-words">{currentOutfit.state_note}</span>
                    </span>
                  )}
                </div>
              )}

              {((embedded && isLongOutfitDesc) || currentVisualTagList.length > 0) && (
                <div className="pt-0.5 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                    {embedded && isLongOutfitDesc && (
                      <button
                        type="button"
                        aria-expanded={showFullOutfitDesc}
                        onClick={() => setShowFullOutfitDesc((v) => !v)}
                        className={`inline-flex items-center gap-0.5 text-[11px] font-medium text-[#B35B3D] hover:underline rounded cursor-pointer ${BADGE_FOCUS_CLS}`}
                      >
                        <span>{showFullOutfitDesc ? '收起描写' : '展开全文'}</span>
                      </button>
                    )}

                    {currentVisualTagList.length > 0 && (
                      <button
                        type="button"
                        aria-expanded={showVisualTags}
                        onClick={() => setShowVisualTags((v) => !v)}
                        className={`inline-flex items-center gap-1 text-[11px] font-medium text-[#8C7F74] hover:text-[#534A43] rounded cursor-pointer ${BADGE_FOCUS_CLS}`}
                      >
                        <Tag className="w-3 h-3 shrink-0" aria-hidden="true" />
                        <span>
                          {showVisualTags
                            ? '收起英文视觉标签'
                            : embedded
                              ? `英文标签 (${currentVisualTagList.length})`
                              : `查看英文视觉标签 (${currentVisualTagList.length})`}
                        </span>
                        {showVisualTags ? (
                          <ChevronUp className="w-3 h-3 shrink-0" aria-hidden="true" />
                        ) : (
                          <ChevronDown className="w-3 h-3 shrink-0" aria-hidden="true" />
                        )}
                      </button>
                    )}
                  </div>

                  {showVisualTags && currentVisualTagList.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {currentVisualTagList.map((tag, idx) => (
                        <span
                          key={`${tag}-${idx}`}
                          className="px-2 py-0.5 rounded-lg bg-[#FAF7F2] border border-[#ECE4D9] text-[11px] font-mono text-[#6E6259]"
                        >
                          {tag}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        ) : (
          <div
            className={
              embedded
                ? 'rounded-xl bg-[#FAF7F2] border border-dashed border-[#DFD2C0] px-3.5 py-3 flex flex-wrap items-center justify-between gap-2'
                : 'rounded-2xl bg-[#FAF7F2] border border-dashed border-[#DFD2C0] p-5 text-center space-y-2'
            }
          >
            <p className="text-xs sm:text-sm font-medium text-[#534A43]">
              {selectedChar ? `「${selectedChar.name}」今天还没有记录穿搭` : '暂未记录今日穿搭'}
            </p>
            <p className="text-[11px] sm:text-xs text-[#8C7F74]">
              可从下方衣橱选一件直接「穿上这件」，或点击「自定义」录入今日穿搭。
            </p>
          </div>
        )}

        {embedded && heroActionButtons}

        {/* Inline Custom Outfit / State Edit Panel */}
        {showCustomOutfitForm && (
          <form
            data-testid="wardrobe-custom-outfit-form"
            onSubmit={(e) => void handleSubmitCustomOutfit(e)}
            className="rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] p-4 space-y-3"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="text-xs font-semibold text-[#2C2520]">
                自定义今日穿搭 / 配饰与状态微调
              </div>
              <button
                type="button"
                onClick={() => setShowCustomOutfitForm(false)}
                className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1 rounded-lg text-[#8C7F74] hover:text-[#2C2520] hover:bg-white cursor-pointer ${FOCUS_RING_CLS}`}
                aria-label="关闭自定义穿搭表单"
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <label className="sm:col-span-2 block space-y-1">
                <span className="text-[11px] font-medium text-[#6E6259]">套装名称</span>
                <input
                  type="text"
                  value={customOutfitForm.name}
                  onChange={(e) =>
                    setCustomOutfitForm((prev) => ({ ...prev, name: e.target.value }))
                  }
                  placeholder="例如：燕麦色开衫与格纹裙"
                  className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_CLS}`}
                />
              </label>

              <label className="block space-y-1">
                <span className="text-[11px] font-medium text-[#6E6259]">分类</span>
                <select
                  value={customOutfitForm.category}
                  onChange={(e) =>
                    setCustomOutfitForm((prev) => ({
                      ...prev,
                      category: toValidCategory(e.target.value),
                    }))
                  }
                  className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_CLS}`}
                >
                  {WARDROBE_CATEGORIES.map((cat) => (
                    <option key={cat} value={cat}>
                      {WARDROBE_CATEGORY_META[cat].label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label className="block space-y-1">
              <span className="text-[11px] font-medium text-[#6E6259]">完整中文穿搭描写</span>
              <textarea
                rows={2}
                value={customOutfitForm.description}
                onChange={(e) =>
                  setCustomOutfitForm((prev) => ({ ...prev, description: e.target.value }))
                }
                placeholder="描写上装、下装/裙装、鞋袜与整体材质色彩…"
                className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] leading-relaxed ${INPUT_FOCUS_CLS}`}
              />
            </label>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="block space-y-1">
                <span className="text-[11px] font-medium text-[#6E6259]">配饰补充（可选）</span>
                <input
                  type="text"
                  value={customOutfitForm.accessories_text}
                  onChange={(e) =>
                    setCustomOutfitForm((prev) => ({
                      ...prev,
                      accessories_text: e.target.value,
                    }))
                  }
                  placeholder="例如：银色细手链、米色帆布托特包"
                  className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_CLS}`}
                />
              </label>

              <label className="block space-y-1">
                <span className="text-[11px] font-medium text-[#6E6259]">穿着小状态（可选）</span>
                <input
                  type="text"
                  value={customOutfitForm.state_note}
                  onChange={(e) =>
                    setCustomOutfitForm((prev) => ({ ...prev, state_note: e.target.value }))
                  }
                  placeholder="例如：外套搭在臂弯里、袖口微微挽起"
                  className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_CLS}`}
                />
              </label>
            </div>

            <label className="block space-y-1">
              <span className="text-[11px] font-medium text-[#6E6259]">
                英文视觉标签 visual_tags（可选）
              </span>
              <input
                type="text"
                value={customOutfitForm.visual_tags}
                onChange={(e) =>
                  setCustomOutfitForm((prev) => ({ ...prev, visual_tags: e.target.value }))
                }
                placeholder="oatmeal cardigan, plaid pleated skirt, loafers"
                className={`w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] ${INPUT_FOCUS_CLS}`}
              />
            </label>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <label className="inline-flex items-center gap-2 text-xs text-[#534A43] cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={customOutfitForm.locked_by_user}
                  onChange={(e) =>
                    setCustomOutfitForm((prev) => ({
                      ...prev,
                      locked_by_user: e.target.checked,
                    }))
                  }
                  className={`rounded border-[#D4C5B4] text-[#3F5872] focus:ring-[#3F5872] ${FOCUS_RING_CLS}`}
                />
                <span>同时锁定今日穿搭（防止日程重生成覆盖）</span>
              </label>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowCustomOutfitForm(false)}
                  className={`px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-white hover:bg-[#FAF7F2] text-xs font-medium text-[#6E6259] cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  取消
                </button>
                <button
                  type="submit"
                  disabled={savingCustomOutfit}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  {savingCustomOutfit ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <Check className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>保存穿搭</span>
                </button>
              </div>
            </div>
          </form>
        )}

        {/* Collapsible Outfit Change Logs Timeline */}
        {showLogs && (
          <div
            data-testid="wardrobe-logs-panel"
            className="pt-3 border-t border-[#F2ECE3] space-y-2.5"
          >
            <div className="text-xs font-semibold text-[#6E6259]">最近换装记录</div>
            {outfitLogs.length === 0 ? (
              <div className="text-xs text-[#9C8F84] py-2">暂无换装记录</div>
            ) : (
              <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                {outfitLogs.map((log, index) => {
                  const srcMeta =
                    OUTFIT_SOURCE_META[log.source] ?? OUTFIT_SOURCE_META.daily_gen;
                  const logImgUrl = resolveWardrobeImageUrl(log);
                  return (
                    <div
                      key={log.id}
                      className="flex items-start gap-3 p-3 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC]"
                    >
                      {logImgUrl && (
                        <button
                          type="button"
                          onClick={() =>
                            setLightbox({
                              src: logImgUrl,
                              alt: log.outfit_name || '历史穿搭',
                              caption: [log.outfit_name, log.outfit_description]
                                .filter(Boolean)
                                .join(' — '),
                            })
                          }
                          aria-label={`查看「${log.outfit_name || '历史穿搭'}」大图`}
                          className={`w-12 h-12 rounded-xl overflow-hidden border border-[#E8E0D5] bg-[#F7F1E8] p-0.5 flex items-center justify-center shrink-0 cursor-zoom-in ${FOCUS_RING_CLS}`}
                        >
                          <img
                            src={logImgUrl}
                            alt={log.outfit_name || '历史穿搭'}
                            loading="lazy"
                            decoding="async"
                            className="max-w-full max-h-full w-auto h-auto object-contain rounded-lg"
                          />
                        </button>
                      )}

                      <div className="flex-1 min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="text-xs font-semibold text-[#2C2520]">
                            {changeLabel(log, outfitLogs[index + 1])} · {log.outfit_name || '未命名'}
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${srcMeta.badgeCls}`}
                          >
                            {srcMeta.label}
                          </span>
                          {log.locked_by_user && (
                            <span className="inline-flex items-center gap-0.5 text-[10px] text-[#3F5872]">
                              <Lock className="w-2.5 h-2.5" aria-hidden="true" />
                              锁定
                            </span>
                          )}
                          <span className="text-[10px] text-[#9C8F84] ml-auto">
                            {formatLogTimestamp(log.created_at) || log.local_date}
                          </span>
                        </div>
                        <p className="text-xs text-[#5C5148] leading-relaxed break-words">
                          {log.outfit_description}
                        </p>
                        {(log.accessories_text || log.state_note) && (
                          <div className="flex flex-wrap gap-2 text-[11px] text-[#7D7065]">
                            {log.accessories_text && <span>配饰：{log.accessories_text}</span>}
                            {log.state_note && <span>状态：{log.state_note}</span>}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </section>

      {/* AI Starter Wardrobe Preview Area */}
      {starterDrafts && starterDrafts.length > 0 && (
        <section
          data-testid="wardrobe-starter-preview"
          className="bg-[#FFFDFA] border-2 border-[#E7BFA9] rounded-3xl p-4 sm:p-5 shadow-[0_4px_20px_rgba(200,109,78,0.08)] space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex items-center gap-2 min-w-0">
              <div className="w-8 h-8 rounded-xl bg-[#FCEEE8] text-[#C86D4E] flex items-center justify-center shrink-0">
                <Sparkles className="w-4 h-4" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <h2 className="text-sm font-bold text-[#2C2520]">
                  为「{selectedChar?.name ?? '角色'}」生成的初始衣橱预览
                </h2>
                <p className="text-[11px] text-[#8C7F74]">
                  勾选想保留的套装，支持直接编辑名称与穿搭描写，确认后再统一入库
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleToggleAllStarter}
                className={`px-2.5 py-1.5 min-h-8 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] hover:bg-[#F3ECE2] text-[11px] font-medium text-[#534A43] cursor-pointer ${FOCUS_RING_CLS}`}
              >
                {selectedStarterCount < starterDrafts.length ? '全选' : '取消全选'}
              </button>
              <button
                type="button"
                onClick={() => setStarterDrafts(null)}
                aria-label="关闭初始衣橱预览"
                className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-xl text-[#8C7F74] hover:text-[#2C2520] hover:bg-[#FAF7F2] cursor-pointer ${FOCUS_RING_CLS}`}
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {starterDrafts.map((draft, idx) => {
              const catMeta = getWardrobeCategoryMeta(draft.category);
              return (
                <div
                  key={idx}
                  className={`rounded-2xl border p-3.5 space-y-2.5 motion-safe:transition-colors ${
                    draft._selected
                      ? 'bg-[#FFFDF9] border-[#E4BFA9]'
                      : 'bg-[#FAF7F2]/70 border-[#E8E0D5] opacity-65'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      data-testid={`wardrobe-starter-check-${idx}`}
                      checked={draft._selected}
                      onChange={(e) =>
                        handleUpdateStarterDraft(idx, { _selected: e.target.checked })
                      }
                      className={`w-4 h-4 rounded border-[#D4C5B4] text-[#C86D4E] focus:ring-[#C86D4E] cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
                    />
                    <input
                      type="text"
                      value={draft.name}
                      onChange={(e) =>
                        handleUpdateStarterDraft(idx, { name: e.target.value })
                      }
                      aria-label={`候选服饰 ${idx + 1} 名称`}
                      className={`flex-1 min-w-0 px-2.5 py-1.5 rounded-xl bg-white border border-[#E8E0D5] text-xs font-semibold text-[#2C2520] ${INPUT_FOCUS_CLS}`}
                    />
                    <select
                      value={toValidCategory(draft.category)}
                      onChange={(e) =>
                        handleUpdateStarterDraft(idx, {
                          category: toValidCategory(e.target.value),
                        })
                      }
                      aria-label={`候选服饰 ${idx + 1} 分类`}
                      className={`px-2 py-1.5 rounded-xl border text-[11px] font-semibold ${BADGE_FOCUS_CLS} ${catMeta.badgeCls}`}
                    >
                      {WARDROBE_CATEGORIES.map((cat) => (
                        <option key={cat} value={cat}>
                          {WARDROBE_CATEGORY_META[cat].label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <textarea
                    rows={2}
                    value={draft.description}
                    onChange={(e) =>
                      handleUpdateStarterDraft(idx, { description: e.target.value })
                    }
                    aria-label={`候选服饰 ${idx + 1} 描写`}
                    className={`w-full px-2.5 py-1.5 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#433A33] leading-relaxed ${INPUT_FOCUS_CLS}`}
                  />

                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    {draft.seasons.map((s) => (
                      <span
                        key={s}
                        className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E8E0D5] text-[#6E6259]"
                      >
                        {SEASON_SHORT_MAP[s] ?? s}
                      </span>
                    ))}
                    {draft.weather_tags.map((w) => (
                      <span
                        key={w}
                        className="px-2 py-0.5 rounded-full bg-[#EEF5F7] border border-[#D4E6EC] text-[#2F5B6B]"
                      >
                        {w}
                      </span>
                    ))}
                    {draft.visual_tags && (
                      <span className="text-[10px] font-mono text-[#9C8F84] truncate max-w-full">
                        {draft.visual_tags}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1 border-t border-[#F2ECE3]">
            <span className="text-xs text-[#6E6259]">
              已选 <strong className="text-[#B35B3D]">{selectedStarterCount}</strong> /{' '}
              {starterDrafts.length} 件候选服饰
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setStarterDrafts(null)}
                disabled={savingStarter}
                className={`px-3.5 py-2 rounded-xl border border-[#E8E0D5] bg-white hover:bg-[#FAF7F2] text-xs font-medium text-[#6E6259] cursor-pointer ${FOCUS_RING_CLS}`}
              >
                暂不收入
              </button>
              <button
                type="button"
                data-testid="wardrobe-starter-confirm-btn"
                disabled={selectedStarterCount === 0 || savingStarter}
                onClick={() => void handleConfirmStarterBatch()}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold shadow-xs cursor-pointer ${FOCUS_RING_CLS}`}
              >
                {savingStarter ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Check className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>确认收入选中服饰（{selectedStarterCount} 件）</span>
              </button>
            </div>
          </div>
        </section>
      )}

      {/* Inline Add / Edit Wardrobe Item Form */}
      {showItemForm && (
        <div
          ref={itemFormSectionRef}
          data-testid="wardrobe-item-form"
          className="bg-[#FFFDFA] border-2 border-[#E7BFA9] rounded-3xl p-4 sm:p-5 shadow-[0_4px_20px_rgba(44,37,32,0.05)] space-y-4"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="w-8 h-8 rounded-xl bg-[#FCEEE8] text-[#C86D4E] flex items-center justify-center shrink-0">
                <Shirt className="w-4 h-4" aria-hidden="true" />
              </div>
              <div>
                <h2 className="text-sm font-bold text-[#2C2520]">
                  {itemForm.editingId ? '编辑服饰' : `新增服饰 · ${selectedChar?.name ?? ''}`}
                </h2>
                <p className="text-[11px] text-[#8C7F74]">
                  支持上传参考图并一键识图自动填写中英文穿搭描写
                </p>
              </div>
            </div>

            <button
              type="button"
              disabled={savingItem}
              onClick={closeItemForm}
              aria-label="关闭服饰表单"
              className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-xl text-[#8C7F74] hover:text-[#2C2520] hover:bg-[#FAF7F2] disabled:opacity-45 disabled:cursor-not-allowed motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          <form onSubmit={(e) => void handleSubmitItemForm(e)} className="space-y-4">
            {/* Reference Image Upload, AI Recognize & Try-on Bar */}
            <div className="rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] p-3.5 space-y-3">
              <div className="flex flex-col sm:flex-row items-start sm:items-center gap-3.5">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp,image/gif"
                  data-testid="wardrobe-upload-input"
                  onChange={(e) => void handleFileChange(e)}
                  className="hidden"
                />

                {itemForm.image_url ? (
                  <button
                    type="button"
                    disabled={generatingTryon}
                    onClick={() =>
                      setLightbox({
                        src: itemForm.image_url!,
                        alt: itemForm.name || '参考图预览',
                        caption: itemForm.description || itemForm.name || undefined,
                      })
                    }
                    aria-label="点击查看参考图大图"
                    className={`relative group w-24 h-24 rounded-2xl overflow-hidden border border-[#E8E0D5] p-1 flex items-center justify-center shrink-0 cursor-zoom-in disabled:cursor-wait ${
                      itemForm.image_style === 'character_tryon'
                        ? 'bg-[#FFFDF9]'
                        : 'bg-gradient-to-b from-[#F8F3EB] to-[#F1EAE0]'
                    } ${FOCUS_RING_CLS}`}
                  >
                    <img
                      src={itemForm.image_url}
                      alt="参考图预览"
                      decoding="async"
                      className="max-w-full max-h-full w-auto h-auto object-contain rounded-lg shadow-[0_1px_4px_rgba(44,37,32,0.08)] motion-safe:group-hover:scale-[1.03] motion-safe:transition-transform"
                    />
                    {itemForm.image_style === 'character_tryon' && !generatingTryon && (
                      <span
                        data-testid="wardrobe-form-badge-tryon"
                        className="absolute top-1 left-1 px-1.5 py-0.5 rounded-full bg-[#EEF4F0]/92 border border-[#CFE3D6] text-[9px] font-semibold text-[#3F6B51] shadow-2xs pointer-events-none"
                      >
                        上身定妆
                      </span>
                    )}
                    {generatingTryon ? (
                      <span className="absolute inset-0 bg-[#FFFDFA]/82 flex flex-col items-center justify-center gap-1 text-[#B35B3D] text-[10px] font-semibold">
                        <Loader2
                          className="w-4 h-4 motion-safe:animate-spin shrink-0"
                          aria-hidden="true"
                        />
                        <span>生成中…</span>
                      </span>
                    ) : (
                      <span className="absolute inset-x-0 bottom-0 py-0.5 bg-black/50 text-white text-[10px] text-center">
                        点击查看大图
                      </span>
                    )}
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={isFormImageBusy}
                    onClick={() => fileInputRef.current?.click()}
                    className={`w-24 h-24 rounded-2xl border-2 border-dashed border-[#DFD2C0] hover:border-[#C86D4E] bg-[#FFFDFA] text-[#8C7F74] hover:text-[#C86D4E] disabled:opacity-60 flex flex-col items-center justify-center gap-1 shrink-0 motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    {uploadingImage || generatingTryon ? (
                      <Loader2 className="w-5 h-5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                    ) : (
                      <ImagePlus className="w-5 h-5" aria-hidden="true" />
                    )}
                    <span className="text-[11px] font-medium">
                      {uploadingImage ? '上传中…' : generatingTryon ? '生成中…' : '上传参考图'}
                    </span>
                  </button>
                )}

                <div className="flex-1 min-w-0 space-y-2">
                  <div className="text-xs font-semibold text-[#2C2520]">服饰参考图（可选）</div>
                  <p className="text-[11px] text-[#8C7F74] leading-relaxed">
                    支持 PNG / JPG / WEBP / GIF（10MB 以内）。上传后可点「识图自动填写」，AI 会自动忽略截图黑边、水印与模特脸并提取服饰细节。
                  </p>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={isFormImageBusy}
                      onClick={() => fileInputRef.current?.click()}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-xs font-medium text-[#534A43] disabled:opacity-55 motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      {uploadingImage ? (
                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                      ) : (
                        <ImagePlus className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                      )}
                      <span>{itemForm.image_url ? '替换图片' : '选择图片'}</span>
                    </button>

                    {itemForm.image_url && (
                      <button
                        type="button"
                        disabled={isFormImageBusy}
                        onClick={() => {
                          setItemForm((prev) => ({
                            ...prev,
                            image_asset_id: null,
                            image_etag: null,
                            image_url: null,
                            image_style: '',
                          }));
                          setTryonSourceAssetId(null);
                          setItemFormError(null);
                        }}
                        className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] hover:border-[#F0C8C5] text-xs font-medium text-[#8C7F74] hover:text-[#A63530] disabled:opacity-55 motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <X className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>移除图片</span>
                      </button>
                    )}

                    <button
                      type="button"
                      data-testid="wardrobe-recognize-btn"
                      disabled={!itemForm.image_asset_id || isFormImageBusy}
                      onClick={() => void handleRecognizeImage()}
                      title={
                        itemForm.image_asset_id
                          ? '使用视觉模型识别参考图并自动回填表单'
                          : '请先上传服饰参考图'
                      }
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#5E836D] hover:bg-[#4C6E5A] disabled:opacity-45 text-white text-xs font-semibold shadow-xs motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      {recognizingImage ? (
                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                      ) : (
                        <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>{recognizingImage ? '识图提取中…' : '识图自动填写'}</span>
                    </button>

                    <button
                      type="button"
                      data-testid="wardrobe-modal-generate-tryon"
                      disabled={!canTriggerModalTryon}
                      aria-busy={generatingTryon || undefined}
                      onClick={() => void handleGenerateModalTryon()}
                      title={
                        isAccessoryInForm
                          ? '配饰类暂不支持生成全身定妆照，可保存后点卡片生成单品参考图'
                          : hasModalTryonInput
                            ? `使用 ${refBackendFullLabel} 生成白底全身站姿定妆照`
                            : '请先上传参考图，或填写服饰名称、中文描写、英文标签任意一项'
                      }
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-45 text-white text-xs font-semibold shadow-xs motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      {generatingTryon ? (
                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
                      ) : (
                        <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      )}
                      <span>{generatingTryon ? '生成上身图中…' : '生成上身图'}</span>
                    </button>

                    {itemForm.editingId && (
                      <>
                        <button
                          type="button"
                          data-testid="wardrobe-form-gen-ref-nai"
                          disabled={isFormImageBusy}
                          aria-busy={generatingFormRefBackend === 'nai_native' || undefined}
                          onClick={() => void handleGenerateFormItemRefImage('nai_native')}
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-[#FCEEE8] hover:bg-[#F7DDD0] border border-[#E7BFA9] text-[#B35B3D] text-xs font-semibold disabled:opacity-50 motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                        >
                          {generatingFormRefBackend === 'nai_native' ? (
                            <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
                          ) : (
                            <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                          )}
                          <span>
                            {generatingFormRefBackend === 'nai_native'
                              ? 'NAI 生成中…'
                              : 'NAI 生成参考图'}
                          </span>
                        </button>

                        <button
                          type="button"
                          data-testid="wardrobe-form-gen-ref-moss"
                          disabled={isFormImageBusy}
                          aria-busy={generatingFormRefBackend === 'moss_image' || undefined}
                          onClick={() => void handleGenerateFormItemRefImage('moss_image')}
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-[#F5EEF8] hover:bg-[#EAE1F1] border border-[#E4D4EC] text-[#7A4C8F] text-xs font-semibold disabled:opacity-50 motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                        >
                          {generatingFormRefBackend === 'moss_image' ? (
                            <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
                          ) : (
                            <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                          )}
                          <span>
                            {generatingFormRefBackend === 'moss_image'
                              ? 'MOSS 生成中…'
                              : 'MOSS Image 生成参考图'}
                          </span>
                        </button>

                        <button
                          type="button"
                          data-testid="wardrobe-form-gen-ref-gpt"
                          disabled={isFormImageBusy}
                          aria-busy={generatingFormRefBackend === 'gpt_image' || undefined}
                          onClick={() => void handleGenerateFormItemRefImage('gpt_image')}
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-[#EEF4F0] hover:bg-[#E1ECE5] border border-[#C8DEC9] text-[#2F5B43] text-xs font-semibold disabled:opacity-50 motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                        >
                          {generatingFormRefBackend === 'gpt_image' ? (
                            <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" aria-hidden="true" />
                          ) : (
                            <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                          )}
                          <span>
                            {generatingFormRefBackend === 'gpt_image'
                              ? 'GPT 生成中…'
                              : 'GPT Image 生成参考图'}
                          </span>
                        </button>
                      </>
                    )}
                  </div>
                </div>
              </div>

              {itemFormError && (
                <div
                  role="alert"
                  data-testid="wardrobe-modal-tryon-error"
                  className="rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] px-3 py-2 flex items-start gap-2 text-xs text-[#9E2F2A] leading-snug"
                >
                  <AlertCircle
                    className="w-4 h-4 shrink-0 mt-0.5 text-[#A63530]"
                    aria-hidden="true"
                  />
                  <p className="min-w-0 flex-1 break-words">{itemFormError}</p>
                  <button
                    type="button"
                    onClick={() => setItemFormError(null)}
                    aria-label="关闭错误提示"
                    className={`min-w-7 min-h-7 -my-1 -mr-1 inline-flex items-center justify-center rounded-lg text-[#9E2F2A] hover:bg-white/70 shrink-0 motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    <X className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              )}
            </div>

            {/* Name & Category */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <label className="sm:col-span-2 block space-y-1">
                <span className="text-xs font-semibold text-[#2C2520]">
                  服饰名称 <span className="text-[#C86D4E]">*</span>
                </span>
                <input
                  type="text"
                  data-testid="wardrobe-input-name"
                  required
                  value={itemForm.name}
                  onChange={(e) =>
                    setItemForm((prev) => ({ ...prev, name: e.target.value }))
                  }
                  placeholder="例如：奶杏色麻花针织开衫配百褶裙"
                  className={`w-full px-3.5 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm text-[#2C2520] ${INPUT_FOCUS_CLS}`}
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-semibold text-[#2C2520]">分类</span>
                <select
                  data-testid="wardrobe-input-category"
                  value={itemForm.category}
                  onChange={(e) =>
                    setItemForm((prev) => ({
                      ...prev,
                      category: toValidCategory(e.target.value),
                    }))
                  }
                  className={`w-full px-3.5 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm text-[#2C2520] ${INPUT_FOCUS_CLS}`}
                >
                  {WARDROBE_CATEGORIES.map((cat) => (
                    <option key={cat} value={cat}>
                      {WARDROBE_CATEGORY_META[cat].label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {/* Chinese Outfit Description */}
            <label className="block space-y-1">
              <span className="text-xs font-semibold text-[#2C2520]">
                中文穿搭描写 <span className="text-[#C86D4E]">*</span>
              </span>
              <textarea
                rows={3}
                data-testid="wardrobe-input-desc"
                required
                value={itemForm.description}
                onChange={(e) =>
                  setItemForm((prev) => ({ ...prev, description: e.target.value }))
                }
                placeholder="详细描写衣服的颜色、版型、材质、内搭、下装和鞋袜细节（会同步进聊天与日程上下文）"
                className={`w-full px-3.5 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm text-[#2C2520] leading-relaxed ${INPUT_FOCUS_CLS}`}
              />
            </label>

            {/* Optional English Visual Tags */}
            <label className="block space-y-1">
              <span className="text-xs font-semibold text-[#2C2520]">
                英文视觉标签 visual_tags（可选，便于未来画图联动）
              </span>
              <input
                type="text"
                data-testid="wardrobe-input-visual-tags"
                value={itemForm.visual_tags}
                onChange={(e) =>
                  setItemForm((prev) => ({ ...prev, visual_tags: e.target.value }))
                }
                placeholder="cream cable-knit cardigan, white blouse, beige pleated skirt, brown loafers"
                className={`w-full px-3.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] ${INPUT_FOCUS_CLS}`}
              />
            </label>

            {/* Seasons & Weather Tags */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
              <div className="space-y-1.5">
                <span className="text-xs font-semibold text-[#2C2520] block">适用季节</span>
                <div className="flex flex-wrap gap-2">
                  {WARDROBE_SEASON_OPTIONS.map((opt) => {
                    const active = itemForm.seasons.includes(opt.value);
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        data-testid={`wardrobe-season-${opt.value}`}
                        aria-pressed={active}
                        onClick={() => handleToggleFormSeason(opt.value)}
                        className={`px-3 py-1.5 rounded-xl border text-xs font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                          active
                            ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D]'
                            : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B4]'
                        }`}
                      >
                        {opt.shortLabel}
                      </button>
                    );
                  })}
                </div>
              </div>

              <label className="block space-y-1.5">
                <span className="text-xs font-semibold text-[#2C2520]">
                  适用天气标签（逗号分隔）
                </span>
                <input
                  type="text"
                  data-testid="wardrobe-input-weather-tags"
                  value={itemForm.weatherTagsText}
                  onChange={(e) =>
                    setItemForm((prev) => ({ ...prev, weatherTagsText: e.target.value }))
                  }
                  placeholder="例如：晴朗，微凉，室内，雨天"
                  className={`w-full px-3.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] ${INPUT_FOCUS_CLS}`}
                />
              </label>
            </div>

            {/* Favorite Toggle & Submit Row */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-[#F2ECE3]">
              <button
                type="button"
                data-testid="wardrobe-input-favorite"
                aria-pressed={itemForm.is_favorite}
                onClick={() =>
                  setItemForm((prev) => ({ ...prev, is_favorite: !prev.is_favorite }))
                }
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border text-xs font-semibold motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                  itemForm.is_favorite
                    ? 'bg-[#FDF4E2] border-[#E8C97D] text-[#9A6520]'
                    : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:bg-[#FAF7F2]'
                }`}
              >
                <Star
                  className={`w-3.5 h-3.5 ${
                    itemForm.is_favorite ? 'fill-[#D69B2D] text-[#D69B2D]' : ''
                  }`}
                  aria-hidden="true"
                />
                <span>{itemForm.is_favorite ? '已标记为常用收藏' : '标记为常用收藏'}</span>
              </button>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={savingItem}
                  onClick={closeItemForm}
                  className={`px-3.5 py-2 rounded-xl border border-[#E8E0D5] bg-white hover:bg-[#FAF7F2] text-xs font-medium text-[#6E6259] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  取消
                </button>
                <button
                  type="submit"
                  data-testid="wardrobe-save-btn"
                  disabled={isFormImageBusy}
                  className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold shadow-xs motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  {savingItem ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <Check className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>{itemForm.editingId ? '保存修改' : '收入衣橱'}</span>
                </button>
              </div>
            </div>
          </form>
        </div>
      )}

      {/* Filter Pills + Search Bar */}
      <section className={embedded ? 'space-y-2.5 sm:space-y-3' : 'space-y-3'}>
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 sm:gap-3">
          <div className="flex flex-nowrap sm:flex-wrap items-center gap-1.5 overflow-x-auto no-scrollbar tide-tab-scroll py-1 px-0.5 -my-1 -mx-0.5 min-w-0 max-w-full flex-1">
            <button
              type="button"
              data-testid="wardrobe-filter-all"
              aria-pressed={activeCategory === 'all'}
              onClick={() => setActiveCategory('all')}
              className={`shrink-0 whitespace-nowrap px-3 py-1.5 min-h-8 rounded-full border text-xs font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                activeCategory === 'all'
                  ? 'bg-[#2C2520] border-[#2C2520] text-white'
                  : 'bg-[#FFFDFA] border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B4]'
              }`}
            >
              全部 ({categoryCounts.all ?? 0})
            </button>

            {WARDROBE_CATEGORIES.map((cat) => {
              const meta = WARDROBE_CATEGORY_META[cat];
              const active = activeCategory === cat;
              const count = categoryCounts[cat] ?? 0;
              return (
                <button
                  key={cat}
                  type="button"
                  data-testid={`wardrobe-filter-${cat}`}
                  aria-pressed={active}
                  onClick={() => setActiveCategory(cat)}
                  className={`shrink-0 whitespace-nowrap px-3 py-1.5 min-h-8 rounded-full border text-xs font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                    active
                      ? 'bg-[#C86D4E] border-[#C86D4E] text-white shadow-xs'
                      : 'bg-[#FFFDFA] border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B4]'
                  }`}
                >
                  {meta.label}
                  {count > 0 ? ` (${count})` : ''}
                </button>
              );
            })}

            <button
              type="button"
              data-testid="wardrobe-filter-favorite"
              aria-pressed={favoriteOnly}
              onClick={() => setFavoriteOnly((v) => !v)}
              className={`shrink-0 whitespace-nowrap inline-flex items-center gap-1 px-3 py-1.5 min-h-8 rounded-full border text-xs font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                favoriteOnly
                  ? 'bg-[#FDF4E2] border-[#E2BE68] text-[#9A6520] shadow-xs'
                  : 'bg-[#FFFDFA] border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B4]'
              }`}
            >
              <Star
                className={`w-3 h-3 shrink-0 ${
                  favoriteOnly ? 'fill-[#D69B2D] text-[#D69B2D]' : 'text-[#9C8F84]'
                }`}
                aria-hidden="true"
              />
              <span>仅看收藏</span>
              {(categoryCounts.favorite ?? 0) > 0 && (
                <span>({categoryCounts.favorite})</span>
              )}
            </button>
          </div>

          <div className="relative w-full sm:w-60 shrink-0">
            <Search
              className="w-3.5 h-3.5 text-[#9C8F84] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="text"
              data-testid="wardrobe-search-input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="搜索名称、描写或标签…"
              aria-label="搜索衣橱服饰"
              className={`w-full pl-8 pr-8 rounded-xl bg-[#FFFDFA] border border-[#E8E0D5] text-xs text-[#2C2520] placeholder:text-[#A3968A] ${INPUT_FOCUS_CLS} ${
                embedded ? 'py-1.5 min-h-[34px]' : 'py-2'
              }`}
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery('')}
                aria-label="清空搜索"
                className={`absolute right-1.5 top-1/2 -translate-y-1/2 min-w-7 min-h-7 inline-flex items-center justify-center rounded-lg text-[#9C8F84] hover:text-[#2C2520] cursor-pointer ${FOCUS_RING_CLS}`}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>

        {/* Wardrobe Card Grid */}
        {loading && items.length === 0 ? (
          <div
            className={`grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 ${
              embedded ? 'gap-3.5 sm:gap-4' : 'gap-4'
            }`}
          >
            {[1, 2, 3].map((n) => (
              <div
                key={n}
                className="h-56 rounded-3xl bg-[#FFFDFA] border border-[#E8E0D5] motion-safe:animate-pulse"
              />
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-8 sm:p-10 text-center space-y-3">
            <div className="w-12 h-12 rounded-2xl bg-[#FCEEE8] text-[#C86D4E] mx-auto flex items-center justify-center">
              <Shirt className="w-6 h-6" aria-hidden="true" />
            </div>
            <h3 className="text-base font-semibold text-[#2C2520]">
              {selectedChar ? `「${selectedChar.name}」的衣橱还是空的` : '衣橱还是空的'}
            </h3>
            <p className="text-xs text-[#6E6259] max-w-md mx-auto leading-relaxed">
              可以点「一键生成初始衣橱」让 AI 按她的人设定制 4~6 套基础穿搭，或手动添加并上传服饰参考图。
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
              <button
                type="button"
                disabled={!selectedCharId || generatingStarter}
                onClick={() => void handleGenerateStarter()}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-white hover:bg-[#FAF7F2] border border-[#DFD2C0] hover:border-[#C86D4E] text-xs font-semibold text-[#534A43] hover:text-[#B35B3D] cursor-pointer ${FOCUS_RING_CLS}`}
              >
                {generatingStarter ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                ) : (
                  <Sparkles className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                )}
                <span>一键生成初始衣橱</span>
              </button>
              <button
                type="button"
                disabled={!selectedCharId}
                onClick={handleOpenAddForm}
                className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold cursor-pointer ${FOCUS_RING_CLS}`}
              >
                <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                <span>手动新增服饰</span>
              </button>
            </div>
          </div>
        ) : filteredItems.length === 0 ? (
          <div className="bg-[#FFFDFA] border border-[#E8E0D5] rounded-3xl p-8 text-center space-y-2.5">
            <p className="text-sm font-medium text-[#534A43]">没有符合当前筛选条件的服饰</p>
            <button
              type="button"
              onClick={() => {
                setActiveCategory('all');
                setFavoriteOnly(false);
                setSearchQuery('');
              }}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#FAF7F2] hover:bg-[#F3ECE2] border border-[#E8E0D5] text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING_CLS}`}
            >
              重置筛选条件
            </button>
          </div>
        ) : (
          <div
            className={`grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 ${
              embedded ? 'gap-3.5 sm:gap-4' : 'gap-4'
            }`}
          >
            {filteredItems.map((item) => {
              const isWearing =
                Boolean(currentOutfit?.wardrobe_item_id) &&
                currentOutfit?.wardrobe_item_id === item.id;
              const catMeta = getWardrobeCategoryMeta(item.category);
              const srcMeta = WARDROBE_ITEM_SOURCE_META[item.source];
              const itemImgUrl = resolveWardrobeImageUrl(item);
              const isConfirmingDelete = confirmDeleteId === item.id;
              const isWearingBusy = wearingItemId === item.id;
              const isDeletingBusy = deletingItemId === item.id;
              const isGeneratingRefBusy = Boolean(generatingRefItemIds[item.id]);

              return (
                <article
                  key={item.id}
                  data-testid={`wardrobe-card-${item.id}`}
                  className={`tide-cv-item rounded-3xl overflow-hidden flex flex-col border motion-safe:transition-[border-color,box-shadow] ${
                    isWearing
                      ? 'bg-[#FFFDF9] border-[#C86D4E] ring-1 ring-[#C86D4E]/80 shadow-[0_6px_22px_rgba(200,109,78,0.13)]'
                      : 'bg-[#FFFDFA] border-[#E8E0D5] hover:border-[#D9CBB9] shadow-[0_2px_10px_rgba(44,37,32,0.03)]'
                  }`}
                >
                  {/* Reference Image Top Area (if present) */}
                  {itemImgUrl ? (
                    <div
                      className={`relative w-full overflow-hidden group border-b border-[#EFE8DC] ${
                        item.image_style === 'character_tryon'
                          ? 'bg-gradient-to-b from-[#FFFDFA] to-[#F9F4EC]'
                          : 'bg-gradient-to-b from-[#F8F3EB] to-[#F1EAE0]'
                      } ${
                        embedded ? 'h-44 sm:h-48' : 'h-48 sm:h-52'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() =>
                          setLightbox({
                            src: itemImgUrl,
                            alt: item.name,
                            caption: `${item.name} — ${item.description}`,
                          })
                        }
                        aria-label={`查看「${item.name}」大图`}
                        className={`w-full h-full flex items-center justify-center p-2.5 sm:p-3 cursor-zoom-in ${FOCUS_RING_CLS}`}
                      >
                        <img
                          src={itemImgUrl}
                          alt={item.name}
                          loading="lazy"
                          decoding="async"
                          className="max-w-full max-h-full w-auto h-auto object-contain rounded-xl shadow-[0_2px_10px_rgba(44,37,32,0.09)] motion-safe:group-hover:scale-[1.03] motion-safe:transition-transform duration-300"
                        />
                      </button>

                      <div className="absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 pointer-events-none">
                        <span
                          className={`px-2 py-0.5 rounded-full border text-[11px] font-semibold shadow-xs ${catMeta.badgeCls}`}
                        >
                          {catMeta.label}
                        </span>
                        {isWearing && (
                          <span className="px-2 py-0.5 rounded-full bg-[#C86D4E] text-white text-[11px] font-semibold shadow-xs">
                            当前穿着
                          </span>
                        )}
                      </div>

                      {item.image_style === 'character_tryon' && (
                        <span
                          data-testid="wardrobe-badge-tryon"
                          className="absolute bottom-2 left-2.5 pointer-events-none inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#EEF4F0]/92 backdrop-blur-xs border border-[#CFE3D6] text-[10px] font-semibold text-[#3F6B51] shadow-xs"
                        >
                          <Sparkles className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                          <span>上身定妆</span>
                        </span>
                      )}

                      <button
                        type="button"
                        data-testid={`wardrobe-fav-${item.id}`}
                        disabled={togglingFavId === item.id}
                        aria-pressed={item.is_favorite}
                        onClick={() => void handleToggleFavorite(item)}
                        aria-label={item.is_favorite ? `取消收藏「${item.name}」` : `收藏「${item.name}」`}
                        className={`absolute top-2.5 right-2.5 w-8 h-8 rounded-full bg-white/90 hover:bg-white border border-[#E8E0D5] flex items-center justify-center shadow-xs motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <Star
                          className={`w-4 h-4 ${
                            item.is_favorite
                              ? 'fill-[#D69B2D] text-[#D69B2D]'
                              : 'text-[#8C7F74]'
                          }`}
                          aria-hidden="true"
                        />
                      </button>
                    </div>
                  ) : (
                    <div className="px-4 pt-3.5 pb-0 flex items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className={`px-2.5 py-0.5 rounded-full border text-[11px] font-semibold ${catMeta.badgeCls}`}
                        >
                          {catMeta.label}
                        </span>
                        {isWearing && (
                          <span className="px-2.5 py-0.5 rounded-full bg-[#C86D4E] text-white text-[11px] font-semibold">
                            当前穿着
                          </span>
                        )}
                        {srcMeta && item.source === 'gift' && (
                          <span
                            className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${srcMeta.badgeCls}`}
                          >
                            {srcMeta.label}
                          </span>
                        )}
                      </div>

                      <button
                        type="button"
                        data-testid={`wardrobe-fav-${item.id}`}
                        disabled={togglingFavId === item.id}
                        aria-pressed={item.is_favorite}
                        onClick={() => void handleToggleFavorite(item)}
                        aria-label={item.is_favorite ? `取消收藏「${item.name}」` : `收藏「${item.name}」`}
                        className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-full hover:bg-[#FAF7F2] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                      >
                        <Star
                          className={`w-4 h-4 ${
                            item.is_favorite
                              ? 'fill-[#D69B2D] text-[#D69B2D]'
                              : 'text-[#B5A89D]'
                          }`}
                          aria-hidden="true"
                        />
                      </button>
                    </div>
                  )}

                  {/* Card Content */}
                  <div
                    className={`flex-1 flex flex-col gap-2 ${
                      embedded ? 'p-3.5 sm:p-4' : 'p-4 gap-2.5'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <h3 className="text-sm font-bold text-[#2C2520] leading-snug break-words [text-wrap:balance]">
                        {item.name}
                      </h3>
                      {itemImgUrl && srcMeta && item.source === 'gift' && (
                        <span
                          className={`px-2 py-0.5 rounded-full border text-[10px] font-medium shrink-0 ${srcMeta.badgeCls}`}
                        >
                          {srcMeta.label}
                        </span>
                      )}
                    </div>

                    <p className="text-xs text-[#5C5148] leading-relaxed line-clamp-3 break-words flex-1 [text-wrap:pretty]">
                      {item.description}
                    </p>

                    {/* Seasons / Weather / Wear count */}
                    {(item.seasons.length > 0 ||
                      item.weather_tags.length > 0 ||
                      item.wear_count > 0) && (
                      <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                        {item.seasons.map((s) => (
                          <span
                            key={s}
                            className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#ECE4D9] text-[10px] font-medium text-[#6E6259]"
                          >
                            {SEASON_SHORT_MAP[s] ?? s}
                          </span>
                        ))}
                        {item.weather_tags.slice(0, 3).map((w) => (
                          <span
                            key={w}
                            className="px-2 py-0.5 rounded-full bg-[#EEF5F7] border border-[#D4E6EC] text-[10px] text-[#2F5B6B]"
                          >
                            {w}
                          </span>
                        ))}
                        {item.wear_count > 0 && (
                          <span className="text-[10px] text-[#9C8F84] ml-auto">
                            穿过 {item.wear_count} 次
                          </span>
                        )}
                      </div>
                    )}

                    {item.visual_tags && (
                      <div
                        title={item.visual_tags}
                        className="text-[10px] font-mono text-[#9C8F84] truncate"
                      >
                        {item.visual_tags}
                      </div>
                    )}

                    {/* Action Footer */}
                    <div className="pt-2.5 mt-auto border-t border-[#F2ECE3] flex flex-wrap items-center justify-between gap-2">
                      {isConfirmingDelete ? (
                        <div className="w-full flex items-center justify-between gap-2">
                          <span className="text-[11px] font-medium text-[#A63530]">
                            确认移除这件？
                          </span>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={isDeletingBusy}
                              onClick={() => setConfirmDeleteId(null)}
                              className={`px-2.5 py-1 min-h-7 rounded-lg border border-[#E8E0D5] bg-white text-[11px] text-[#6E6259] cursor-pointer ${FOCUS_RING_CLS}`}
                            >
                              取消
                            </button>
                            <button
                              type="button"
                              data-testid={`wardrobe-delete-confirm-${item.id}`}
                              disabled={isDeletingBusy}
                              onClick={() => void handleConfirmDelete(item)}
                              className={`inline-flex items-center gap-1 px-2.5 py-1 min-h-7 rounded-lg bg-[#A63530] hover:bg-[#8E2A26] disabled:opacity-55 text-white text-[11px] font-semibold cursor-pointer ${FOCUS_RING_CLS}`}
                            >
                              {isDeletingBusy && (
                                <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                              )}
                              <span>确认删除</span>
                            </button>
                          </div>
                        </div>
                      ) : (
                        <>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <button
                              type="button"
                              data-testid={`wardrobe-wear-${item.id}`}
                              disabled={Boolean(wearingItemId)}
                              onClick={() => void handleWearItem(item)}
                              className={`inline-flex items-center gap-1.5 px-3 py-1.5 min-h-8 rounded-xl text-xs font-semibold motion-safe:transition-colors disabled:opacity-55 cursor-pointer ${FOCUS_RING_CLS} ${
                                isWearing
                                  ? 'bg-[#FCEEE8] hover:bg-[#F9E2D7] text-[#B35B3D] border border-[#F0CBB9]'
                                  : 'bg-[#C86D4E] hover:bg-[#B35B3D] text-white shadow-xs'
                              }`}
                            >
                              {isWearingBusy ? (
                                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                              ) : isWearing ? (
                                <Check className="w-3.5 h-3.5" aria-hidden="true" />
                              ) : (
                                <Shirt className="w-3.5 h-3.5" aria-hidden="true" />
                              )}
                              <span>{isWearing ? '当前穿着' : '穿上这件'}</span>
                            </button>

                            <button
                              type="button"
                              data-testid={`wardrobe-gen-ref-${item.id}`}
                              disabled={isGeneratingRefBusy}
                              aria-busy={isGeneratingRefBusy || undefined}
                              onClick={() => void handleGenerateItemRefImage(item)}
                              title={`使用 ${refBackendFullLabel} ${itemImgUrl ? '重新生成' : '生成'}「${item.name}」的${item.category === 'accessory' ? '单品参考图' : '白底全身定妆照'}`}
                              className={`inline-flex items-center gap-1 px-2.5 py-1.5 min-h-8 rounded-xl bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E5D7C6] hover:border-[#C86D4E] text-[11px] font-semibold text-[#534A43] hover:text-[#B35B3D] disabled:opacity-55 motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                            >
                              {isGeneratingRefBusy ? (
                                <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E] shrink-0" aria-hidden="true" />
                              ) : (
                                <Sparkles className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                              )}
                              <span>
                                {isGeneratingRefBusy
                                  ? '生成中…'
                                  : itemImgUrl
                                    ? '重生参考图'
                                    : `生成参考图（${refBackendShortLabel}）`}
                              </span>
                              <span className="visually-hidden">
                                （{item.name}，{refBackendShortLabel}）
                              </span>
                            </button>
                          </div>

                          <div className="flex items-center gap-1 ml-auto">
                            <button
                              type="button"
                              data-testid={`wardrobe-edit-${item.id}`}
                              onClick={() => handleOpenEditForm(item)}
                              aria-label={`编辑「${item.name}」`}
                              className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-lg text-[#6E6259] hover:text-[#2C2520] hover:bg-[#FAF7F2] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                            >
                              <Edit3 className="w-4 h-4" aria-hidden="true" />
                            </button>
                            <button
                              type="button"
                              data-testid={`wardrobe-delete-${item.id}`}
                              onClick={() => setConfirmDeleteId(item.id)}
                              aria-label={`删除「${item.name}」`}
                              className={`min-w-8 min-h-8 inline-flex items-center justify-center p-1.5 rounded-lg text-[#8C7F74] hover:text-[#A63530] hover:bg-[#FDF0EF] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
                            >
                              <Trash2 className="w-4 h-4" aria-hidden="true" />
                            </button>
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Reusable Full-Screen Image Lightbox */}
      <ImageLightbox
        src={lightbox?.src ?? null}
        alt={lightbox?.alt}
        caption={lightbox?.caption}
        onClose={() => setLightbox(null)}
      />
    </div>
  );
}

export default WardrobePage;
