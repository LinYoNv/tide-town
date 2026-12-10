import {
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  SlidersHorizontal,
  Server,
  User,
  Users,
  Plus,
  Zap,
  Edit3,
  Trash2,
  Radar,
  Save,
  KeyRound,
  Check,
  X,
  Loader2,
  Sparkles,
  Globe2,
  MapPin,
  ChevronDown,
  ChevronUp,
  Search,
  AlertCircle,
  ShieldCheck,
  Wand2,
  Volume2,
  Image as ImageIcon,
  Calendar,
  Moon,
  Eye,
  Upload,
  Tag,
  Info,
  RotateCcw,
  ArrowRight,
} from 'lucide-react';
import { ApiError, api, buildApiUrl } from '../lib/api';
import { normalizeAirRelayConfig } from '../lib/chatStreamMerge';
import type {
  AirFollowupMode,
  ImportantDateItem,
  ModelPurpose,
  ModelRoute,
  ModelRouteTestResult,
  MultiCharReplyMode,
  Provider,
  ProviderKeyGroup,
  ProviderKeyGroupCreatePayload,
  ProviderKeyGroupUpdatePayload,
  ProviderProtocol,
  ProviderUpsertPayload,
  SystemConfig,
  UserPersona,
} from '../lib/types';
import { useAppStore } from '../stores/appStore';
import { AppUpdateCard } from '../components/AppUpdateCard';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { ImageLightbox } from '../components/ImageLightbox';
import { ModelCombobox, type ModelComboboxGroup } from '../components/ModelCombobox';

const TtsProactiveSettingsPanel = lazy(() =>
  import('../components/TtsProactiveSettingsPanel').then((m) => ({
    default: m.TtsProactiveSettingsPanel,
  })),
);
const ImageGenSettingsPanel = lazy(() =>
  import('../components/ImageGenSettingsPanel').then((m) => ({
    default: m.ImageGenSettingsPanel,
  })),
);
const WorldSettingsPanel = lazy(() =>
  import('../components/settings/WorldSettingsPanel').then((m) => ({
    default: m.WorldSettingsPanel,
  })),
);

type RouteSlotTarget = 'primary' | 'fallback';
type TestableRoutePurpose = 'embedding' | 'rerank';

const FALLBACK_DISALLOWED_PURPOSES = new Set<ModelPurpose>(['embedding', 'rerank']);

function isTestableRoutePurpose(purpose: ModelPurpose): purpose is TestableRoutePurpose {
  return purpose === 'embedding' || purpose === 'rerank';
}

function formatRouteTestSummary(result: ModelRouteTestResult): string {
  if (!result.ok) {
    return result.error?.trim() || result.message?.trim() || '连通测试失败';
  }
  const parts: string[] = ['已连通'];
  if (result.purpose === 'embedding') {
    if (typeof result.dimensions === 'number' && result.dimensions > 0) {
      parts.push(`${result.dimensions} 维`);
    } else if (result.message?.trim()) {
      const cleaned = result.message.trim().replace(/^已连通\s*[·:：-]?\s*/, '');
      if (cleaned) parts.push(cleaned);
    }
  } else {
    if (typeof result.top_score === 'number' && Number.isFinite(result.top_score)) {
      const scoreText =
        Math.abs(result.top_score) > 0 && Math.abs(result.top_score) < 0.01
          ? result.top_score.toFixed(4)
          : result.top_score.toFixed(2);
      parts.push(`重排首项 ${scoreText}`);
    } else if (typeof result.scored_count === 'number' && result.scored_count > 0) {
      parts.push(`返回 ${result.scored_count} 条得分`);
    } else if (result.message?.trim()) {
      const cleaned = result.message.trim().replace(/^已连通\s*[·:：-]?\s*/, '');
      if (cleaned) parts.push(cleaned);
    }
  }
  if (typeof result.latency_ms === 'number' && Number.isFinite(result.latency_ms)) {
    parts.push(`${Math.round(result.latency_ms)}ms`);
  }
  return parts.join(' · ');
}

function createEmptyModelRoute(purpose: ModelPurpose): ModelRoute {
  return {
    purpose,
    provider_id: null,
    provider_key_id: null,
    provider_key_name: null,
    model_id: null,
    fallback_provider_id: null,
    fallback_provider_key_id: null,
    fallback_model_id: null,
    fallback_provider_name: null,
    fallback_provider_key_label: null,
    params: {},
  };
}

function readRouteSlot(
  route: ModelRoute,
  target: RouteSlotTarget,
): {
  providerId: string | null;
  keyId: string | null;
  keyLabel: string | null;
  modelId: string | null;
} {
  if (target === 'fallback') {
    return {
      providerId: route.fallback_provider_id ?? null,
      keyId: route.fallback_provider_key_id ?? null,
      keyLabel: route.fallback_provider_key_label ?? null,
      modelId: route.fallback_model_id ?? null,
    };
  }
  return {
    providerId: route.provider_id ?? null,
    keyId: route.provider_key_id ?? null,
    keyLabel: route.provider_key_name ?? null,
    modelId: route.model_id ?? null,
  };
}

function patchRouteSlot(
  route: ModelRoute,
  target: RouteSlotTarget,
  patch: {
    providerId?: string | null;
    providerName?: string | null;
    keyId?: string | null;
    keyLabel?: string | null;
    modelId?: string | null;
  },
): ModelRoute {
  if (target === 'fallback') {
    return {
      ...route,
      ...(patch.providerId !== undefined ? { fallback_provider_id: patch.providerId } : {}),
      ...(patch.providerName !== undefined ? { fallback_provider_name: patch.providerName } : {}),
      ...(patch.keyId !== undefined ? { fallback_provider_key_id: patch.keyId } : {}),
      ...(patch.keyLabel !== undefined ? { fallback_provider_key_label: patch.keyLabel } : {}),
      ...(patch.modelId !== undefined ? { fallback_model_id: patch.modelId } : {}),
    };
  }
  return {
    ...route,
    ...(patch.providerId !== undefined ? { provider_id: patch.providerId } : {}),
    ...(patch.keyId !== undefined ? { provider_key_id: patch.keyId } : {}),
    ...(patch.keyLabel !== undefined ? { provider_key_name: patch.keyLabel } : {}),
    ...(patch.modelId !== undefined ? { model_id: patch.modelId } : {}),
  };
}

function resolveEffectiveKeyId(
  provider: Provider | undefined,
  explicitKeyId: string | null | undefined,
  modelId?: string | null,
): string | null {
  const enabledGroups = getEnabledKeyGroups(provider);
  const reqKeyId = explicitKeyId?.trim() || '';
  if (reqKeyId) {
    // Mirror backend resolve_provider_key: only honor enabled explicit key; disabled/missing falls back to enabledGroups[0].
    const matched = enabledGroups.find((g) => g.id === reqKeyId);
    if (matched) return matched.id;
    return enabledGroups[0]?.id ?? null;
  }
  const trimmedModelId = modelId?.trim() || '';
  if (trimmedModelId) {
    const modelMatched = enabledGroups.find(
      (g) => Array.isArray(g.models) && g.models.includes(trimmedModelId),
    );
    if (modelMatched) return modelMatched.id;
  }
  return enabledGroups[0]?.id ?? null;
}

function isRouteFallbackSameAsPrimary(
  route: ModelRoute | undefined,
  providerById: Map<string, Provider>,
): boolean {
  if (!route) return false;
  const pPid = route.provider_id?.trim() || '';
  const pMid = route.model_id?.trim() || '';
  const fPid = route.fallback_provider_id?.trim() || '';
  const fMid = route.fallback_model_id?.trim() || '';
  if (!pPid || !pMid || !fPid || !fMid) return false;
  if (pPid !== fPid || pMid !== fMid) return false;
  const prov = providerById.get(pPid);
  const pKey = resolveEffectiveKeyId(prov, route.provider_key_id, pMid);
  const fKey = resolveEffectiveKeyId(prov, route.fallback_provider_key_id, fMid);
  return pKey === fKey;
}

function normalizeRouteForDirtyCheck(route: ModelRoute | undefined): string {
  if (!route) return '';
  return JSON.stringify([
    route.provider_id?.trim() || null,
    route.provider_key_id?.trim() || null,
    route.model_id?.trim() || null,
    route.fallback_provider_id?.trim() || null,
    route.fallback_provider_key_id?.trim() || null,
    route.fallback_model_id?.trim() || null,
  ]);
}

const MAX_IMPORTANT_DATES = 100;
const USER_REF_MAX_BYTES = 10 * 1024 * 1024;
const USER_REF_ALLOWED_MIMES = new Set(['image/png', 'image/jpeg', 'image/jpg', 'image/webp']);
const USER_REF_ALLOWED_EXT_RE = /\.(?:png|jpe?g|webp)$/i;
const USER_APPEARANCE_TAGS_MAX_CHARS = 1000;
const USER_REF_FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const SOLAR_MONTH_MAX_DAYS: Record<number, number> = {
  1: 31,
  2: 29,
  3: 31,
  4: 30,
  5: 31,
  6: 30,
  7: 31,
  8: 31,
  9: 30,
  10: 31,
  11: 30,
  12: 31,
};
const LUNAR_MONTH_LABELS = [
  '正月',
  '二月',
  '三月',
  '四月',
  '五月',
  '六月',
  '七月',
  '八月',
  '九月',
  '十月',
  '冬月',
  '腊月',
] as const;

function getMaxDayForCalendar(month: number, isLunar: boolean): number {
  return isLunar ? 30 : (SOLAR_MONTH_MAX_DAYS[month] ?? 31);
}

function formatImportantDateLabel(item: ImportantDateItem): string {
  if (item.is_lunar) {
    const lunarMonth = LUNAR_MONTH_LABELS[item.month - 1];
    return lunarMonth ? `农历 ${lunarMonth} ${item.day} 日（${item.month}月${item.day}日）` : `农历 ${item.month} 月 ${item.day} 日`;
  }
  return `公历 ${item.month} 月 ${item.day} 日`;
}

function serializeImportantDates(items: ImportantDateItem[]): ImportantDateItem[] {
  return items.map((item) => ({
    ...(item.id ? { id: item.id } : {}),
    title: item.title.trim(),
    name: item.title.trim(),
    month: item.month,
    day: item.day,
    is_lunar: item.is_lunar,
    calendar: item.is_lunar ? 'lunar' : 'solar',
    note: item.note ?? '',
  }));
}

function SettingsPanelFallback({ label }: { label: string }) {
  return (
    <div
      role="progressbar"
      aria-label={label}
      data-testid="settings-panel-loading-fallback"
      className="bg-white border border-[#E8E0D5] rounded-3xl p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
    >
      <div className="flex items-center gap-2 text-xs text-[#6E6259]">
        <Loader2 className="w-4 h-4 animate-spin text-[#C86D4E]" aria-hidden="true" />
        <span>{label}</span>
      </div>
      <div className="h-24 w-full rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div className="h-16 rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
        <div className="h-16 rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
      </div>
    </div>
  );
}

type SettingsTab = 'providers' | 'profile' | 'voice-proactive' | 'image-gen' | 'world';

function parseSettingsTab(raw: string | null): SettingsTab | null {
  if (
    raw === 'profile' ||
    raw === 'providers' ||
    raw === 'voice-proactive' ||
    raw === 'image-gen' ||
    raw === 'world'
  ) {
    return raw;
  }
  if (raw === 'tts' || raw === 'proactive' || raw === 'voice') {
    return 'voice-proactive';
  }
  if (raw === 'image_gen' || raw === 'imggen' || raw === 'image') {
    return 'image-gen';
  }
  if (raw === 'worlds' || raw === 'map') {
    return 'world';
  }
  return null;
}

const PROTOCOL_OPTIONS: Array<{ value: ProviderProtocol; label: string; hint: string }> = [
  {
    value: 'openai_chat',
    label: 'OpenAI Chat Completions',
    hint: '/chat/completions · 自动拼接 /embeddings、/rerank',
  },
  {
    value: 'openai_responses',
    label: 'OpenAI Responses API',
    hint: '/responses · 自动拼接 /embeddings、/rerank',
  },
  {
    value: 'gemini_native',
    label: 'Gemini Native',
    hint: 'v1beta generateContent · 自动拼接 :batchEmbedContents',
  },
];

const UTILITY_SUBTASKS: Array<{
  purpose: ModelPurpose;
  label: string;
  desc: string;
  isTextUtility: boolean;
}> = [
  {
    purpose: 'air_judge_a',
    label: '读空气裁判 A',
    desc: '初始发言选人裁判（多角色未点名时判读谁先接话）',
    isTextUtility: true,
  },
  {
    purpose: 'air_judge_b',
    label: '读空气裁判 B',
    desc: '回复后接力与插话协调裁判（判读同伴是否回嘴/接梗或收麦）',
    isTextUtility: true,
  },
  { purpose: 'schedule_planner', label: '日程规划师', desc: 'M2 每日 24 小时作息生成', isTextUtility: true },
  { purpose: 'schedule_revisor', label: '日程动态改写', desc: 'M2 根据聊天约定实时修改日程', isTextUtility: true },
  { purpose: 'memory_summarizer', label: '长期记忆提炼', desc: 'M3 对话摘要与五层记忆归档', isTextUtility: true },
  { purpose: 'persona_judge', label: '人设一致性审核', desc: '辅助检查人设偏移与记忆纠偏', isTextUtility: true },
  { purpose: 'backstage', label: '幕后小剧场', desc: 'M2 角色离线日常互动与日记', isTextUtility: true },
  {
    purpose: 'chat_image_prompt',
    label: '生图提示词编写',
    desc: '留空自动回落 utility_default / chat_main',
    isTextUtility: true,
  },
  {
    purpose: 'embedding',
    label: '记忆向量化 (Embedding)',
    desc: 'M3 语义召回向量计算（选 OpenAI 兼容供应商自动拼接 /embeddings，Gemini 自动走 :batchEmbedContents）',
    isTextUtility: false,
  },
  {
    purpose: 'rerank',
    label: '召回重排 (Rerank)',
    desc: 'M3 混合召回结果精排（选 OpenAI 兼容供应商自动拼接 /rerank，如 SiliconFlow / Jina / OneAPI）',
    isTextUtility: false,
  },
];

const TEXT_UTILITY_COUNT = UTILITY_SUBTASKS.filter((t) => t.isTextUtility).length;

const ALL_PURPOSES: ModelPurpose[] = [
  'chat_main',
  'utility_default',
  ...UTILITY_SUBTASKS.map((t) => t.purpose),
];

function createInitialRoutesMap(): Record<ModelPurpose, ModelRoute> {
  const init = {} as Record<ModelPurpose, ModelRoute>;
  for (const p of ALL_PURPOSES) {
    init[p] = createEmptyModelRoute(p);
  }
  return init;
}

const AIR_MAX_BOT_CHAIN_BASE_OPTIONS: ReadonlyArray<{
  value: number;
  label: string;
  shortLabel: string;
  hint: string;
}> = [
  { value: 0, label: '关闭 (0)', shortLabel: '关闭', hint: '不触发接力' },
  { value: 1, label: '安静 (1 跳)', shortLabel: '安静 · 1 跳', hint: '最多再接 1 条' },
  { value: 2, label: '自然 (2 跳 · 推荐)', shortLabel: '自然 · 2 跳', hint: '自然一来一回' },
  { value: 3, label: '热闹 (3 跳)', shortLabel: '热闹 · 3 跳', hint: '多人热闹接梗' },
];

const AIR_MAX_BOT_CHAIN_EXTENDED_OPTION = {
  value: 4,
  label: '超热闹 (4 跳)',
  shortLabel: '超热闹 · 4 跳',
  hint: '服务端扩展上限',
} as const;

interface ProviderFormState {
  editingId: string | null;
  name: string;
  protocol: ProviderProtocol;
  base_url: string;
  api_key: string;
  clear_api_key: boolean;
  is_aether_tunnel: boolean;
  enabled: boolean;
  modelsText: string;
  has_key: boolean;
  key_hint: string | null;
}

const EMPTY_PROVIDER_FORM: ProviderFormState = {
  editingId: null,
  name: '',
  protocol: 'openai_chat',
  base_url: '',
  api_key: '',
  clear_api_key: false,
  is_aether_tunnel: false,
  enabled: true,
  modelsText: '',
  has_key: false,
  key_hint: null,
};

interface ProbeCandidateState {
  models: string[];
  selected: Set<string>;
  search: string;
  saving: boolean;
  error: string | null;
  healthNote: string | null;
}

interface KeyGroupFormState {
  providerId: string;
  editingKeyId: string | null;
  name: string;
  api_key: string;
  clear_api_key: boolean;
  modelsText: string;
  enabled: boolean;
  has_api_key: boolean;
  api_key_masked: string | null;
}

type ProviderDeleteConfirmState =
  | { kind: 'provider'; provider: Provider }
  | { kind: 'key_group'; provider: Provider; group: ProviderKeyGroup }
  | { kind: 'user_ref_image' };

function parseModelsText(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(/[\n,]+/)) {
    const trimmed = part.trim();
    if (trimmed && !seen.has(trimmed)) {
      seen.add(trimmed);
      out.push(trimmed);
    }
  }
  return out;
}

function formatProtocolBadge(protocol: ProviderProtocol): string {
  switch (protocol) {
    case 'openai_chat':
      return 'OpenAI Chat';
    case 'openai_responses':
      return 'OpenAI Responses';
    case 'gemini_native':
      return 'Gemini Native';
    default:
      return protocol;
  }
}

function getEnabledKeyGroups(provider?: Provider): ProviderKeyGroup[] {
  if (!provider?.key_groups || provider.key_groups.length === 0) return [];
  return provider.key_groups.filter((g) => g.enabled);
}

const HAS_NATIVE_FOCUSGROUP =
  typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'focusGroup');

function scrollTabIntoView(el: HTMLElement | null) {
  el?.scrollIntoView({
    block: 'nearest',
    inline: 'nearest',
    container: 'nearest',
  } as ScrollIntoViewOptions);
}

function handleTabListKeyDown(e: KeyboardEvent<HTMLDivElement>) {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const isArrow = e.key === 'ArrowLeft' || e.key === 'ArrowRight';
  const isEdge = e.key === 'Home' || e.key === 'End';
  if (!isArrow && !isEdge) return;
  // Let native focusgroup handle ArrowLeft/ArrowRight where supported;
  // always handle Home/End explicitly so both native and fallback paths work identically.
  if (HAS_NATIVE_FOCUSGROUP && isArrow) return;

  const tabs = Array.from(
    e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'),
  );
  if (tabs.length <= 1) return;
  const currentIndex = tabs.indexOf(document.activeElement as HTMLButtonElement);
  if (currentIndex === -1) return;

  e.preventDefault();
  let nextIndex = currentIndex;
  if (e.key === 'ArrowRight') nextIndex = (currentIndex + 1) % tabs.length;
  else if (e.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
  else if (e.key === 'Home') nextIndex = 0;
  else if (e.key === 'End') nextIndex = tabs.length - 1;

  const nextTab = tabs[nextIndex];
  nextTab?.focus();
  scrollTabIntoView(nextTab ?? null);
}

export function ProvidersSettingsPage() {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();

  const systemConfig = useAppStore((s) => s.systemConfig);
  const characters = useAppStore((s) => s.characters);
  const loadBootstrap = useAppStore((s) => s.loadBootstrap);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const rawTabParam = searchParams.get('tab');
  const rawWizardParam = searchParams.get('wizard');
  const isLegacyCharactersRedirect = rawTabParam?.trim().toLowerCase() === 'characters';
  const initialTab = parseSettingsTab(rawTabParam) ?? 'providers';

  const [activeTab, setActiveTab] = useState<SettingsTab>(initialTab);
  const [autoOpenWorldWizard, setAutoOpenWorldWizard] = useState(false);
  const settingsTabIdPrefix = useId();
  const settingsTabListRef = useRef<HTMLDivElement | null>(null);
  const prevSettingsTabRef = useRef<SettingsTab | null>(null);

  // Sync URL ?tab=... changes, handle ?tab=world&wizard=1, & redirect legacy /settings?tab=characters deep links
  useEffect(() => {
    if (isLegacyCharactersRedirect) {
      navigate('/characters', { replace: true });
      return;
    }
    const parsed = parseSettingsTab(rawTabParam);
    if (parsed) {
      setActiveTab(parsed);
    }
    const wantsWizard =
      rawWizardParam === '1' || rawWizardParam?.trim().toLowerCase() === 'true';
    if (parsed === 'world' && wantsWizard) {
      setAutoOpenWorldWizard(true);
      const cleaned = new URLSearchParams(searchParams);
      cleaned.delete('wizard');
      setSearchParams(cleaned, { replace: true });
    }
  }, [isLegacyCharactersRedirect, navigate, rawTabParam, rawWizardParam, searchParams, setSearchParams]);

  useEffect(() => {
    if (prevSettingsTabRef.current !== null && prevSettingsTabRef.current !== activeTab) {
      const selectedEl = settingsTabListRef.current?.querySelector<HTMLElement>('[aria-selected="true"]');
      scrollTabIntoView(selectedEl ?? null);
    }
    prevSettingsTabRef.current = activeTab;
  }, [activeTab]);

  const handleTabChange = (tab: SettingsTab) => {
    setActiveTab(tab);
    const next = new URLSearchParams(searchParams);
    next.delete('wizard');
    if (tab === 'providers') {
      next.delete('tab');
    } else {
      next.set('tab', tab);
    }
    setSearchParams(next, { replace: true });
  };

  // --- TAB 1: PROVIDERS & MODEL ROUTES ---
  const routeFieldIdPrefix = useId();
  const [providers, setProviders] = useState<Provider[]>([]);
  const [routesMap, setRoutesMap] = useState<Record<ModelPurpose, ModelRoute>>(createInitialRoutesMap);
  const [savedRoutesMap, setSavedRoutesMap] = useState<Record<ModelPurpose, ModelRoute>>(
    createInitialRoutesMap,
  );
  const [loadingProviders, setLoadingProviders] = useState(() => initialTab === 'providers');
  const providersLoadedRef = useRef(false);
  const providersFetchingRef = useRef(false);
  const [providerFormOpen, setProviderFormOpen] = useState(false);
  const [providerForm, setProviderForm] = useState<ProviderFormState>(EMPTY_PROVIDER_FORM);
  const [savingProvider, setSavingProvider] = useState(false);
  const [deletingProviderId, setDeletingProviderId] = useState<string | null>(null);
  const [probingProviderId, setProbingProviderId] = useState<string | null>(null);
  const [probeStates, setProbeStates] = useState<Record<string, ProbeCandidateState>>({});
  const [keyGroupForm, setKeyGroupForm] = useState<KeyGroupFormState | null>(null);
  const [savingKeyGroup, setSavingKeyGroup] = useState(false);
  const [deletingKeyGroupId, setDeletingKeyGroupId] = useState<string | null>(null);
  const [probingKeyGroupId, setProbingKeyGroupId] = useState<string | null>(null);
  const [keyProbeStates, setKeyProbeStates] = useState<Record<string, ProbeCandidateState>>({});
  const [expandedKeyModels, setExpandedKeyModels] = useState<Record<string, boolean>>({});
  const [savingRoutes, setSavingRoutes] = useState(false);
  const [applyingUtility, setApplyingUtility] = useState(false);
  const [testingRoutePurposes, setTestingRoutePurposes] = useState<
    Partial<Record<TestableRoutePurpose, boolean>>
  >({});
  const [routeTestResults, setRouteTestResults] = useState<
    Partial<Record<TestableRoutePurpose, ModelRouteTestResult>>
  >({});
  const routeTestSeqRef = useRef<Record<TestableRoutePurpose, number>>({
    embedding: 0,
    rerank: 0,
  });
  const [subtasksExpanded, setSubtasksExpanded] = useState(true);
  const [deleteConfirm, setDeleteConfirm] = useState<ProviderDeleteConfirmState | null>(null);

  const clearRouteTestResult = useCallback((purpose: ModelPurpose) => {
    if (!isTestableRoutePurpose(purpose)) return;
    routeTestSeqRef.current[purpose] += 1;
    setRouteTestResults((prev) => {
      if (!(purpose in prev)) return prev;
      const next = { ...prev };
      delete next[purpose];
      return next;
    });
    setTestingRoutePurposes((prev) => {
      if (!prev[purpose]) return prev;
      const next = { ...prev };
      delete next[purpose];
      return next;
    });
  }, []);

  const clearRouteTestResultsForProvider = useCallback(
    (providerId: string) => {
      (['embedding', 'rerank'] as const).forEach((purpose) => {
        if (routesMap[purpose]?.provider_id === providerId) {
          clearRouteTestResult(purpose);
        }
      });
    },
    [clearRouteTestResult, routesMap],
  );

  const applyRoutesListToState = useCallback((list: ModelRoute[]) => {
    const next = createInitialRoutesMap();
    for (const item of list) {
      const purpose = item.purpose;
      if (ALL_PURPOSES.includes(purpose)) {
        next[purpose] = {
          purpose,
          provider_id: item.provider_id ?? null,
          provider_key_id: item.provider_key_id ?? null,
          provider_key_name: item.provider_key_name ?? null,
          model_id: item.model_id ?? null,
          fallback_provider_id: item.fallback_provider_id ?? null,
          fallback_provider_key_id: item.fallback_provider_key_id ?? null,
          fallback_model_id: item.fallback_model_id ?? null,
          fallback_provider_name: item.fallback_provider_name ?? null,
          fallback_provider_key_label: item.fallback_provider_key_label ?? null,
          params: item.params ?? {},
          updated_at: item.updated_at,
        };
      }
    }
    setRoutesMap(next);
    setSavedRoutesMap(next);
  }, []);

  const routesDirty = useMemo(
    () =>
      ALL_PURPOSES.some(
        (p) => normalizeRouteForDirtyCheck(routesMap[p]) !== normalizeRouteForDirtyCheck(savedRoutesMap[p]),
      ),
    [routesMap, savedRoutesMap],
  );

  const loadProvidersAndRoutes = useCallback(async () => {
    if (providersFetchingRef.current) return;
    providersFetchingRef.current = true;
    setLoadingProviders(true);
    try {
      const [provList, routeList] = await Promise.all([
        api.getProviders(),
        api.getModelRoutes(),
      ]);
      setProviders(provList);
      applyRoutesListToState(routeList);
      providersLoadedRef.current = true;
    } catch (err) {
      pushApiError(err, '加载模型供应商与分配配置失败');
    } finally {
      providersFetchingRef.current = false;
      setLoadingProviders(false);
    }
  }, [applyRoutesListToState, pushApiError]);

  useEffect(() => {
    if (isLegacyCharactersRedirect || activeTab !== 'providers') return;
    if (providersLoadedRef.current) return;
    void loadProvidersAndRoutes();
  }, [activeTab, isLegacyCharactersRedirect, loadProvidersAndRoutes]);

  const providerById = useMemo(
    () => new Map(providers.map((p) => [p.id, p])),
    [providers],
  );

  const openNewProviderForm = () => {
    setProviderForm({ ...EMPTY_PROVIDER_FORM });
    setProviderFormOpen(true);
  };

  const openEditProviderForm = (p: Provider) => {
    setProviderForm({
      editingId: p.id,
      name: p.name,
      protocol: p.protocol,
      base_url: p.base_url,
      api_key: '',
      clear_api_key: false,
      is_aether_tunnel: p.is_aether_tunnel,
      enabled: p.enabled,
      modelsText: p.models.join('\n'),
      has_key: p.has_key,
      key_hint: p.key_hint,
    });
    setProviderFormOpen(true);
  };

  const handleSaveProvider = async (e: FormEvent) => {
    e.preventDefault();
    const name = providerForm.name.trim();
    const baseUrl = providerForm.base_url.trim();
    if (!name) {
      pushToast({ type: 'error', code: 'VALIDATION_ERROR', message: '请填写供应商名称' });
      return;
    }
    if (!baseUrl.startsWith('http://') && !baseUrl.startsWith('https://')) {
      pushToast({
        type: 'error',
        code: 'VALIDATION_ERROR',
        message: 'Base URL 必须以 http:// 或 https:// 开头',
      });
      return;
    }

    const models = parseModelsText(providerForm.modelsText);
    setSavingProvider(true);
    try {
      if (providerForm.editingId) {
        const existingProv = providerById.get(providerForm.editingId);
        const isEditingMultiKey = (existingProv?.key_groups?.length ?? 0) >= 2;
        const initialModelsText = existingProv ? existingProv.models.join('\n') : '';
        const payload: Partial<ProviderUpsertPayload> = {
          name,
          protocol: providerForm.protocol,
          base_url: baseUrl,
          is_aether_tunnel: providerForm.is_aether_tunnel,
          enabled: providerForm.enabled,
        };
        if (!isEditingMultiKey || providerForm.modelsText !== initialModelsText) {
          payload.models = models;
        }
        if (providerForm.clear_api_key) {
          payload.clear_api_key = true;
        } else if (providerForm.api_key.trim()) {
          payload.api_key = providerForm.api_key.trim();
        }
        const updated = await api.updateProvider(providerForm.editingId, payload);
        setProviders((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
        const syncProviderName = (prev: Record<ModelPurpose, ModelRoute>) => {
          let changed = false;
          const next = { ...prev };
          for (const purpose of ALL_PURPOSES) {
            const r = next[purpose];
            if (r && r.fallback_provider_id === updated.id && r.fallback_provider_name !== updated.name) {
              changed = true;
              next[purpose] = { ...r, fallback_provider_name: updated.name };
            }
          }
          return changed ? next : prev;
        };
        setRoutesMap(syncProviderName);
        setSavedRoutesMap(syncProviderName);
        clearRouteTestResultsForProvider(updated.id);
        pushToast({ type: 'success', message: `供应商「${updated.name}」已更新` });
      } else {
        const payload: ProviderUpsertPayload = {
          name,
          protocol: providerForm.protocol,
          base_url: baseUrl,
          is_aether_tunnel: providerForm.is_aether_tunnel,
          enabled: providerForm.enabled,
          models,
        };
        if (providerForm.api_key.trim()) {
          payload.api_key = providerForm.api_key.trim();
        }
        const created = await api.createProvider(payload);
        setProviders((prev) => [...prev, created]);
        pushToast({ type: 'success', message: `供应商「${created.name}」已创建` });
      }
      setProviderFormOpen(false);
      setProviderForm(EMPTY_PROVIDER_FORM);
    } catch (err) {
      pushApiError(err, '保存供应商配置失败');
    } finally {
      setSavingProvider(false);
    }
  };

  const executeDeleteProvider = async (p: Provider) => {
    setDeletingProviderId(p.id);
    try {
      await api.deleteProvider(p.id);
      setProviders((prev) => prev.filter((item) => item.id !== p.id));
      setProbeStates((prev) => {
        const next = { ...prev };
        delete next[p.id];
        return next;
      });
      const removedGroupIds = new Set((p.key_groups ?? []).map((g) => g.id));
      if (removedGroupIds.size > 0) {
        setKeyProbeStates((prev) => {
          const next = { ...prev };
          for (const gid of removedGroupIds) {
            delete next[gid];
          }
          return next;
        });
      }
      setKeyGroupForm((prev) => (prev?.providerId === p.id ? null : prev));
      const cleanupDeletedProvider = (prev: Record<ModelPurpose, ModelRoute>) => {
        let changed = false;
        const next = { ...prev };
        for (const purpose of ALL_PURPOSES) {
          const r = next[purpose];
          if (!r) continue;
          const matchesPrimary = r.provider_id === p.id;
          const matchesFallback = r.fallback_provider_id === p.id;
          if (matchesPrimary || matchesFallback) {
            changed = true;
            next[purpose] = {
              ...r,
              ...(matchesPrimary
                ? {
                    provider_id: null,
                    provider_key_id: null,
                    provider_key_name: null,
                  }
                : {}),
              ...(matchesFallback
                ? {
                    fallback_provider_id: null,
                    fallback_provider_key_id: null,
                    fallback_provider_key_label: null,
                    fallback_provider_name: null,
                    fallback_model_id: null,
                  }
                : {}),
            };
          }
        }
        return changed ? next : prev;
      };
      setRoutesMap(cleanupDeletedProvider);
      setSavedRoutesMap(cleanupDeletedProvider);
      clearRouteTestResultsForProvider(p.id);
      pushToast({ type: 'success', message: `已删除供应商「${p.name}」` });
    } catch (err) {
      pushApiError(err, '删除供应商失败');
    } finally {
      setDeletingProviderId(null);
    }
  };

  const handleDeleteProvider = (p: Provider) => {
    if (deletingProviderId) return;
    setDeleteConfirm({ kind: 'provider', provider: p });
  };

  // STRICT M1-04: Probe NEVER auto-writes to database! Only displays candidate checkboxes.
  const handleProbeProvider = async (p: Provider) => {
    setProbingProviderId(p.id);
    try {
      const res = await api.probeProvider(p.id);
      if (!res.ok) {
        const errCode =
          typeof res.error === 'object' && res.error?.code ? res.error.code : 'PROBE_FAILED';
        const errMsg =
          typeof res.error === 'object' && res.error?.message
            ? res.error.message
            : typeof res.error === 'string' && res.error
              ? res.error
              : '探测供应商模型列表失败';
        pushToast({ type: 'error', code: errCode, message: errMsg });
        setProbeStates((prev) => ({
          ...prev,
          [p.id]: {
            models: [],
            selected: new Set(p.models),
            search: '',
            saving: false,
            error: `[${errCode}] ${errMsg}`,
            healthNote: null,
          },
        }));
        return;
      }

      const discovered = Array.isArray(res.models) ? res.models : [];
      const mergedCandidates = Array.from(new Set([...p.models, ...discovered]));
      const healthNote =
        res.health && typeof res.health === 'object'
          ? `探测成功：发现 ${discovered.length} 个上游模型`
          : `探测成功：发现 ${discovered.length} 个候选模型`;

      setProbeStates((prev) => ({
        ...prev,
        [p.id]: {
          models: mergedCandidates,
          // Pre-check only currently saved models so user explicitly chooses what to add
          selected: new Set(p.models),
          search: '',
          saving: false,
          error: null,
          healthNote,
        },
      }));
      pushToast({
        type: 'info',
        message: `${p.name} 探测到 ${discovered.length} 个候选模型（未自动保存，请勾选后点击「保存模型列表」）`,
      });
    } catch (err) {
      pushApiError(err, `探测供应商「${p.name}」失败`);
    } finally {
      setProbingProviderId(null);
    }
  };

  const toggleProbeCandidate = (providerId: string, modelId: string) => {
    setProbeStates((prev) => {
      const st = prev[providerId];
      if (!st) return prev;
      const nextSet = new Set(st.selected);
      if (nextSet.has(modelId)) {
        nextSet.delete(modelId);
      } else {
        nextSet.add(modelId);
      }
      return { ...prev, [providerId]: { ...st, selected: nextSet } };
    });
  };

  const setProbeSelectionBulk = (providerId: string, modelIds: string[]) => {
    setProbeStates((prev) => {
      const st = prev[providerId];
      if (!st) return prev;
      return { ...prev, [providerId]: { ...st, selected: new Set(modelIds) } };
    });
  };

  const handleSaveProbedModels = async (p: Provider) => {
    const st = probeStates[p.id];
    if (!st) return;
    const selectedList = Array.from(st.selected);
    setProbeStates((prev) => ({
      ...prev,
      [p.id]: { ...prev[p.id], saving: true },
    }));
    try {
      const updated = await api.updateProvider(p.id, { models: selectedList });
      setProviders((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
      setProbeStates((prev) => {
        const next = { ...prev };
        delete next[p.id];
        return next;
      });
      pushToast({
        type: 'success',
        message: `已为「${updated.name}」保存 ${updated.models.length} 个模型`,
      });
    } catch (err) {
      setProbeStates((prev) => ({
        ...prev,
        [p.id]: { ...prev[p.id], saving: false },
      }));
      pushApiError(err, '保存模型列表失败');
    }
  };

  // --- Provider Key Group CRUD & Probe Handlers (4A) ---
  const openNewKeyGroupForm = (providerId: string) => {
    setKeyGroupForm((prev) => {
      if (prev && prev.providerId === providerId && prev.editingKeyId === null) {
        return null;
      }
      return {
        providerId,
        editingKeyId: null,
        name: '',
        api_key: '',
        clear_api_key: false,
        modelsText: '',
        enabled: true,
        has_api_key: false,
        api_key_masked: null,
      };
    });
  };

  const openEditKeyGroupForm = (providerId: string, group: ProviderKeyGroup) => {
    setKeyGroupForm({
      providerId,
      editingKeyId: group.id,
      name: group.name,
      api_key: '',
      clear_api_key: false,
      modelsText: group.models.join('\n'),
      enabled: group.enabled,
      has_api_key: group.has_api_key,
      api_key_masked: group.api_key_masked,
    });
  };

  const handleSaveKeyGroup = async (e: FormEvent) => {
    e.preventDefault();
    if (!keyGroupForm) return;
    const cleanName = keyGroupForm.name.trim();
    if (!cleanName) {
      pushToast({ type: 'error', code: 'VALIDATION_ERROR', message: '请填写 Key 分组名称' });
      return;
    }

    const models = parseModelsText(keyGroupForm.modelsText);
    setSavingKeyGroup(true);
    try {
      if (keyGroupForm.editingKeyId) {
        const payload: ProviderKeyGroupUpdatePayload = {
          name: cleanName,
          models,
          enabled: keyGroupForm.enabled,
        };
        if (keyGroupForm.clear_api_key) {
          payload.clear_api_key = true;
        } else if (keyGroupForm.api_key.trim()) {
          payload.api_key = keyGroupForm.api_key.trim();
        }
        const res = await api.updateProviderKey(
          keyGroupForm.providerId,
          keyGroupForm.editingKeyId,
          payload,
        );
        setProviders((prev) => prev.map((item) => (item.id === res.provider.id ? res.provider : item)));
        const syncRenamedKeyGroup = (prev: Record<ModelPurpose, ModelRoute>) => {
          let changed = false;
          const next = { ...prev };
          for (const purpose of ALL_PURPOSES) {
            const r = next[purpose];
            if (!r) continue;
            const matchesPrimary = r.provider_key_id === res.key_group.id;
            const matchesFallback = r.fallback_provider_key_id === res.key_group.id;
            if (matchesPrimary || matchesFallback) {
              changed = true;
              next[purpose] = {
                ...r,
                ...(matchesPrimary ? { provider_key_name: res.key_group.name } : {}),
                ...(matchesFallback ? { fallback_provider_key_label: res.key_group.name } : {}),
              };
            }
          }
          return changed ? next : prev;
        };
        setRoutesMap(syncRenamedKeyGroup);
        setSavedRoutesMap(syncRenamedKeyGroup);
        clearRouteTestResultsForProvider(res.provider.id);
        pushToast({ type: 'success', message: `Key 分组「${res.key_group.name}」已更新` });
      } else {
        const payload: ProviderKeyGroupCreatePayload = {
          name: cleanName,
          models,
          enabled: keyGroupForm.enabled,
        };
        if (keyGroupForm.api_key.trim()) {
          payload.api_key = keyGroupForm.api_key.trim();
        }
        const res = await api.createProviderKey(keyGroupForm.providerId, payload);
        setProviders((prev) => prev.map((item) => (item.id === res.provider.id ? res.provider : item)));
        pushToast({
          type: 'success',
          message: `已为「${res.provider.name}」新增 Key 分组「${res.key_group.name}」`,
        });
      }
      setKeyGroupForm(null);
    } catch (err) {
      pushApiError(err, '保存 Key 分组失败');
    } finally {
      setSavingKeyGroup(false);
    }
  };

  const executeDeleteKeyGroup = async (p: Provider, g: ProviderKeyGroup) => {
    setDeletingKeyGroupId(g.id);
    try {
      const res = await api.deleteProviderKey(p.id, g.id);
      setProviders((prev) => prev.map((item) => (item.id === res.provider.id ? res.provider : item)));
      setKeyProbeStates((prev) => {
        const next = { ...prev };
        delete next[g.id];
        return next;
      });
      setKeyGroupForm((prev) => (prev?.editingKeyId === g.id ? null : prev));
      const cleanupDeletedKeyGroup = (prev: Record<ModelPurpose, ModelRoute>) => {
        let changed = false;
        const next = { ...prev };
        for (const purpose of ALL_PURPOSES) {
          const r = next[purpose];
          if (!r) continue;
          const matchesPrimary = r.provider_key_id === g.id;
          const matchesFallback = r.fallback_provider_key_id === g.id;
          if (matchesPrimary || matchesFallback) {
            changed = true;
            next[purpose] = {
              ...r,
              ...(matchesPrimary ? { provider_key_id: null, provider_key_name: null } : {}),
              ...(matchesFallback
                ? { fallback_provider_key_id: null, fallback_provider_key_label: null }
                : {}),
            };
          }
        }
        return changed ? next : prev;
      };
      setRoutesMap(cleanupDeletedKeyGroup);
      setSavedRoutesMap(cleanupDeletedKeyGroup);
      clearRouteTestResultsForProvider(p.id);
      pushToast({ type: 'success', message: `已删除 Key 分组「${g.name}」` });
    } catch (err) {
      pushApiError(err, `删除 Key 分组「${g.name}」失败`);
    } finally {
      setDeletingKeyGroupId(null);
    }
  };

  const handleDeleteKeyGroup = (p: Provider, g: ProviderKeyGroup) => {
    if (deletingKeyGroupId) return;
    setDeleteConfirm({ kind: 'key_group', provider: p, group: g });
  };

  // STRICT: Key-group probe NEVER auto-writes to database! Only shows candidate checkboxes.
  const handleProbeKeyGroup = async (p: Provider, g: ProviderKeyGroup) => {
    setProbingKeyGroupId(g.id);
    try {
      const res = await api.probeProviderKey(p.id, g.id);
      if (!res.ok) {
        const errCode =
          typeof res.error === 'object' && res.error?.code ? res.error.code : 'PROBE_FAILED';
        const errMsg =
          typeof res.error === 'object' && res.error?.message
            ? res.error.message
            : typeof res.error === 'string' && res.error
              ? res.error
              : '探测该分组模型列表失败';
        pushToast({ type: 'error', code: errCode, message: errMsg });
        setKeyProbeStates((prev) => ({
          ...prev,
          [g.id]: {
            models: [],
            selected: new Set(g.models),
            search: '',
            saving: false,
            error: `[${errCode}] ${errMsg}`,
            healthNote: null,
          },
        }));
        return;
      }

      const discovered = Array.isArray(res.models) ? res.models : [];
      const mergedCandidates = Array.from(new Set([...g.models, ...discovered]));
      const healthNote =
        res.health && typeof res.health === 'object'
          ? `探测成功：发现 ${discovered.length} 个上游模型`
          : `探测成功：发现 ${discovered.length} 个候选模型`;

      setKeyProbeStates((prev) => ({
        ...prev,
        [g.id]: {
          models: mergedCandidates,
          selected: new Set(g.models),
          search: '',
          saving: false,
          error: null,
          healthNote,
        },
      }));
      pushToast({
        type: 'info',
        message: `${p.name} · ${g.name} 探测到 ${discovered.length} 个候选模型（未自动保存，请勾选后点击「保存该分组模型」）`,
      });
    } catch (err) {
      pushApiError(err, `探测分组「${g.name}」模型失败`);
    } finally {
      setProbingKeyGroupId(null);
    }
  };

  const toggleKeyProbeCandidate = (groupId: string, modelId: string) => {
    setKeyProbeStates((prev) => {
      const st = prev[groupId];
      if (!st) return prev;
      const nextSet = new Set(st.selected);
      if (nextSet.has(modelId)) {
        nextSet.delete(modelId);
      } else {
        nextSet.add(modelId);
      }
      return { ...prev, [groupId]: { ...st, selected: nextSet } };
    });
  };

  const setKeyProbeSelectionBulk = (groupId: string, modelIds: string[], merge = false) => {
    setKeyProbeStates((prev) => {
      const st = prev[groupId];
      if (!st) return prev;
      const nextSet = merge ? new Set([...st.selected, ...modelIds]) : new Set(modelIds);
      return { ...prev, [groupId]: { ...st, selected: nextSet } };
    });
  };

  const handleSaveProbedKeyGroupModels = async (p: Provider, g: ProviderKeyGroup) => {
    const st = keyProbeStates[g.id];
    if (!st) return;
    const selectedList = Array.from(st.selected);
    setKeyProbeStates((prev) => ({
      ...prev,
      [g.id]: { ...prev[g.id], saving: true },
    }));
    try {
      const res = await api.updateProviderKey(p.id, g.id, { models: selectedList });
      setProviders((prev) => prev.map((item) => (item.id === res.provider.id ? res.provider : item)));
      setKeyProbeStates((prev) => {
        const next = { ...prev };
        delete next[g.id];
        return next;
      });
      pushToast({
        type: 'success',
        message: `已为分组「${res.key_group.name}」保存 ${res.key_group.models.length} 个模型`,
      });
    } catch (err) {
      setKeyProbeStates((prev) => ({
        ...prev,
        [g.id]: { ...prev[g.id], saving: false },
      }));
      pushApiError(err, `保存分组「${g.name}」模型列表失败`);
    }
  };

  // Model Routes Handlers (4A multi-key aware + 1B primary/fallback unified)
  const updateRouteProvider = (
    purpose: ModelPurpose,
    value: string,
    target: RouteSlotTarget = 'primary',
  ) => {
    if (target === 'primary' && (value || null) !== (routesMap[purpose]?.provider_id ?? null)) {
      clearRouteTestResult(purpose);
    }
    setRoutesMap((prev) => {
      const curr = prev[purpose] ?? createEmptyModelRoute(purpose);
      const slot = readRouteSlot(curr, target);
      const nextPid = value || null;
      if (nextPid === slot.providerId) {
        return prev;
      }
      if (!nextPid) {
        return {
          ...prev,
          [purpose]: patchRouteSlot(curr, target, {
            providerId: null,
            providerName: null,
            keyId: null,
            keyLabel: null,
            modelId: null,
          }),
        };
      }

      const prov = providerById.get(nextPid);
      const provName = prov?.name ?? null;
      const enabledGroups = getEnabledKeyGroups(prov);

      if (enabledGroups.length >= 2) {
        const currModel = slot.modelId?.trim() || '';
        const matchingGroups = currModel
          ? enabledGroups.filter((g) => g.models.includes(currModel))
          : [];
        if (matchingGroups.length === 1) {
          return {
            ...prev,
            [purpose]: patchRouteSlot(curr, target, {
              providerId: nextPid,
              providerName: provName,
              keyId: matchingGroups[0].id,
              keyLabel: matchingGroups[0].name,
              modelId: currModel,
            }),
          };
        }
        if (matchingGroups.length >= 2) {
          return {
            ...prev,
            [purpose]: patchRouteSlot(curr, target, {
              providerId: nextPid,
              providerName: provName,
              keyId: null,
              keyLabel: null,
              modelId: currModel,
            }),
          };
        }
        const firstGroupWithModels = enabledGroups.find((g) => g.models.length > 0);
        if (firstGroupWithModels) {
          return {
            ...prev,
            [purpose]: patchRouteSlot(curr, target, {
              providerId: nextPid,
              providerName: provName,
              keyId: firstGroupWithModels.id,
              keyLabel: firstGroupWithModels.name,
              modelId: firstGroupWithModels.models[0],
            }),
          };
        }
        return {
          ...prev,
          [purpose]: patchRouteSlot(curr, target, {
            providerId: nextPid,
            providerName: provName,
            keyId: null,
            keyLabel: null,
            modelId: prov?.models[0] ?? slot.modelId ?? null,
          }),
        };
      }

      // Single-group / legacy provider: always clear stale keyId from previous provider
      const nextModel =
        slot.modelId && prov?.models.includes(slot.modelId)
          ? slot.modelId
          : prov?.models[0] ?? slot.modelId ?? null;
      return {
        ...prev,
        [purpose]: patchRouteSlot(curr, target, {
          providerId: nextPid,
          providerName: provName,
          keyId: null,
          keyLabel: null,
          modelId: nextModel,
        }),
      };
    });
  };

  const updateRouteModelInput = (
    purpose: ModelPurpose,
    value: string,
    target: RouteSlotTarget = 'primary',
  ) => {
    if (target === 'primary' && (value || null) !== (routesMap[purpose]?.model_id ?? null)) {
      clearRouteTestResult(purpose);
    }
    setRoutesMap((prev) => {
      const curr = prev[purpose] ?? createEmptyModelRoute(purpose);
      const slot = readRouteSlot(curr, target);
      const nextModel = value || null;
      const prov = slot.providerId ? providerById.get(slot.providerId) : undefined;
      const enabledGroups = getEnabledKeyGroups(prov);

      if (enabledGroups.length < 2) {
        return {
          ...prev,
          [purpose]: patchRouteSlot(curr, target, {
            modelId: nextModel,
            keyId: null,
            keyLabel: null,
          }),
        };
      }

      const trimmed = value.trim();
      if (!trimmed) {
        return {
          ...prev,
          [purpose]: patchRouteSlot(curr, target, {
            modelId: null,
            keyId: null,
            keyLabel: null,
          }),
        };
      }

      const matchingGroups = enabledGroups.filter((g) => g.models.includes(trimmed));
      if (matchingGroups.length === 1) {
        return {
          ...prev,
          [purpose]: patchRouteSlot(curr, target, {
            modelId: nextModel,
            keyId: matchingGroups[0].id,
            keyLabel: matchingGroups[0].name,
          }),
        };
      }
      if (matchingGroups.length >= 2) {
        const keepCurrent = matchingGroups.find((g) => g.id === slot.keyId);
        return {
          ...prev,
          [purpose]: patchRouteSlot(curr, target, {
            modelId: nextModel,
            keyId: keepCurrent ? keepCurrent.id : null,
            keyLabel: keepCurrent ? keepCurrent.name : null,
          }),
        };
      }

      // Custom hand-typed model not saved in any enabled group: preserve current enabled group if valid
      const currentEnabled = enabledGroups.find((g) => g.id === slot.keyId);
      return {
        ...prev,
        [purpose]: patchRouteSlot(curr, target, {
          modelId: nextModel,
          keyId: currentEnabled ? currentEnabled.id : null,
          keyLabel: currentEnabled ? currentEnabled.name : null,
        }),
      };
    });
  };

  const handleSelectRouteModelOption = (
    purpose: ModelPurpose,
    modelId: string,
    groupId: string | null,
    target: RouteSlotTarget = 'primary',
  ) => {
    if (target === 'primary') {
      clearRouteTestResult(purpose);
    }
    setRoutesMap((prev) => {
      const curr = prev[purpose] ?? createEmptyModelRoute(purpose);
      const slot = readRouteSlot(curr, target);
      const prov = slot.providerId ? providerById.get(slot.providerId) : undefined;
      const enabledGroups = getEnabledKeyGroups(prov);
      const matched = groupId ? enabledGroups.find((g) => g.id === groupId) : undefined;
      return {
        ...prev,
        [purpose]: patchRouteSlot(curr, target, {
          modelId: modelId || null,
          keyId: matched ? matched.id : groupId ?? null,
          keyLabel: matched ? matched.name : null,
        }),
      };
    });
  };

  const updateRouteKeyGroup = (
    purpose: ModelPurpose,
    nextKeyId: string,
    target: RouteSlotTarget = 'primary',
  ) => {
    if (
      target === 'primary' &&
      (nextKeyId || null) !== (routesMap[purpose]?.provider_key_id ?? null)
    ) {
      clearRouteTestResult(purpose);
    }
    setRoutesMap((prev) => {
      const curr = prev[purpose] ?? createEmptyModelRoute(purpose);
      const slot = readRouteSlot(curr, target);
      const cleanedId = nextKeyId || null;
      const prov = slot.providerId ? providerById.get(slot.providerId) : undefined;
      const matched = cleanedId
        ? (prov?.key_groups ?? []).find((g) => g.id === cleanedId)
        : undefined;
      return {
        ...prev,
        [purpose]: patchRouteSlot(curr, target, {
          keyId: cleanedId,
          keyLabel: matched ? matched.name : null,
        }),
      };
    });
  };

  const clearRouteFallback = (purpose: ModelPurpose) => {
    setRoutesMap((prev) => {
      const curr = prev[purpose] ?? createEmptyModelRoute(purpose);
      if (
        !curr.fallback_provider_id &&
        !curr.fallback_provider_key_id &&
        !curr.fallback_model_id
      ) {
        return prev;
      }
      return {
        ...prev,
        [purpose]: patchRouteSlot(curr, 'fallback', {
          providerId: null,
          providerName: null,
          keyId: null,
          keyLabel: null,
          modelId: null,
        }),
      };
    });
  };

  const validateFallbackRoutes = (): string | null => {
    for (const p of ALL_PURPOSES) {
      if (FALLBACK_DISALLOWED_PURPOSES.has(p)) continue;
      const r = routesMap[p];
      const fbPid = r?.fallback_provider_id?.trim() || '';
      const fbMid = r?.fallback_model_id?.trim() || '';
      if ((fbPid && !fbMid) || (!fbPid && fbMid)) {
        const label =
          p === 'chat_main'
            ? '主对话回退模型'
            : p === 'utility_default'
              ? '小功能回退模型'
              : `${p} 回退模型`;
        return `「${label}」需同时选择供应商和模型 ID，或点击「清空」取消配置`;
      }
    }
    return null;
  };

  const buildRoutesPayload = (): ModelRoute[] =>
    ALL_PURPOSES.map((p) => {
      const r = routesMap[p];
      const pid = r?.provider_id || null;
      const prov = pid ? providerById.get(pid) : undefined;
      const hasKeyGroupsMeta = Array.isArray(prov?.key_groups);
      const validKeyId =
        !pid || !r?.provider_key_id
          ? null
          : !hasKeyGroupsMeta || prov!.key_groups!.some((g) => g.id === r.provider_key_id)
            ? r.provider_key_id
            : null;

      const allowFallback = !FALLBACK_DISALLOWED_PURPOSES.has(p);
      const fbPid = allowFallback ? (r?.fallback_provider_id?.trim() || null) : null;
      const fbMid = allowFallback ? (r?.fallback_model_id?.trim() || null) : null;
      const fbProv = fbPid ? providerById.get(fbPid) : undefined;
      const fbHasKeyGroupsMeta = Array.isArray(fbProv?.key_groups);
      const validFbKeyId =
        !fbPid || !r?.fallback_provider_key_id
          ? null
          : !fbHasKeyGroupsMeta ||
              fbProv!.key_groups!.some((g) => g.id === r.fallback_provider_key_id)
            ? r.fallback_provider_key_id
            : null;

      return {
        purpose: p,
        provider_id: pid,
        provider_key_id: validKeyId,
        model_id: r?.model_id || null,
        fallback_provider_id: fbPid,
        fallback_provider_key_id: validFbKeyId,
        fallback_model_id: fbMid,
        params: r?.params ?? {},
      };
    });

  const handleSaveRoutes = async () => {
    const validationErr = validateFallbackRoutes();
    if (validationErr) {
      pushToast({ type: 'error', code: 'VALIDATION_ERROR', message: validationErr });
      return;
    }
    setSavingRoutes(true);
    try {
      const updated = await api.updateModelRoutes(buildRoutesPayload());
      applyRoutesListToState(updated);
      pushToast({ type: 'success', message: '模型分配配置已保存' });
    } catch (err) {
      pushApiError(err, '保存模型分配失败');
    } finally {
      setSavingRoutes(false);
    }
  };

  const handleApplyUtilityDefault = async () => {
    const util = routesMap.utility_default;
    if (!util?.provider_id || !util?.model_id) {
      pushToast({
        type: 'error',
        code: 'ERR_UTILITY_DEFAULT_UNCONFIGURED',
        message: '请先为「默认便宜小模型 (utility_default)」选择供应商与模型 ID',
      });
      return;
    }
    const validationErr = validateFallbackRoutes();
    if (validationErr) {
      pushToast({ type: 'error', code: 'VALIDATION_ERROR', message: validationErr });
      return;
    }
    setApplyingUtility(true);
    try {
      // Save current config first so utility_default (including provider_key_id & fallback_*) is persisted before apply-utility-default
      await api.updateModelRoutes(buildRoutesPayload());
      const applied = await api.applyUtilityDefault();
      applyRoutesListToState(applied);
      pushToast({
        type: 'success',
        message: `已将默认便宜小模型一键套用到全部 ${TEXT_UTILITY_COUNT} 项文本小功能`,
      });
    } catch (err) {
      pushApiError(err, '一键套用默认便宜小模型失败');
    } finally {
      setApplyingUtility(false);
    }
  };

  const handleTestModelRoute = async (purpose: TestableRoutePurpose) => {
    const r = routesMap[purpose];
    const pid = r?.provider_id?.trim() || null;
    const mid = r?.model_id?.trim() || null;
    if (!pid || !mid) return;

    const prov = providerById.get(pid);
    const hasKeyGroupsMeta = Array.isArray(prov?.key_groups);
    const validKeyId = !r?.provider_key_id
      ? null
      : !hasKeyGroupsMeta || prov!.key_groups!.some((g) => g.id === r.provider_key_id)
        ? r.provider_key_id
        : null;

    const reqSeq = routeTestSeqRef.current[purpose] + 1;
    routeTestSeqRef.current[purpose] = reqSeq;
    setTestingRoutePurposes((prev) => ({ ...prev, [purpose]: true }));
    try {
      const res = await api.testModelRoute(purpose, {
        provider_id: pid,
        provider_key_id: validKeyId,
        model_id: mid,
      });
      if (routeTestSeqRef.current[purpose] !== reqSeq) return;
      setRouteTestResults((prev) => ({ ...prev, [purpose]: res }));
    } catch (err) {
      if (routeTestSeqRef.current[purpose] !== reqSeq) return;
      const statusCode = err instanceof ApiError && err.status > 0 ? err.status : null;
      const errorMsg =
        err instanceof Error && err.message
          ? err.message
          : '连通测试请求失败，请检查网络连接或服务端状态';
      setRouteTestResults((prev) => ({
        ...prev,
        [purpose]: {
          ok: false,
          purpose,
          provider_id: pid,
          model_id: mid,
          status_code: statusCode,
          error: errorMsg,
        },
      }));
    } finally {
      if (routeTestSeqRef.current[purpose] === reqSeq) {
        setTestingRoutePurposes((prev) => ({ ...prev, [purpose]: false }));
      }
    }
  };

  // --- TAB 2: PROFILE & SCENES ---
  const sleepGateToggleId = useId();
  const sleepGateDescId = useId();
  const maxBotChainLabelId = useId();
  const maxBotChainDescId = useId();
  const allowBanterToggleId = useId();
  const allowBanterDescId = useId();
  const userAppearanceTagsId = useId();
  const userAppearanceTagsHintId = useId();
  const newDateTitleId = useId();
  const newDateMonthId = useId();
  const newDateDayId = useId();
  const newDateNoteId = useId();

  const userRefFileInputRef = useRef<HTMLInputElement | null>(null);
  const selfPatchedSystemConfigRef = useRef<SystemConfig | null>(null);
  const profileMutationInFlightRef = useRef(false);

  const [userName, setUserName] = useState('');
  const [userDesc, setUserDesc] = useState('');
  const [userAppearanceTags, setUserAppearanceTags] = useState('');
  const [userRefImageUrl, setUserRefImageUrl] = useState<string | null>(null);
  const [uploadingUserRef, setUploadingUserRef] = useState(false);
  const [extractingUserTags, setExtractingUserTags] = useState(false);
  const [deletingUserRef, setDeletingUserRef] = useState(false);
  const [userRefNotice, setUserRefNotice] = useState<{
    tone: 'success' | 'info';
    message: string;
  } | null>(null);
  const [userRefLightboxOpen, setUserRefLightboxOpen] = useState(false);
  const [filterEnglishCot, setFilterEnglishCot] = useState(true);
  const [phoneDebounceEnabled, setPhoneDebounceEnabled] = useState(true);
  const [phoneDebounceMs, setPhoneDebounceMs] = useState(2000);
  const [sleepGateEnabled, setSleepGateEnabled] = useState(false);
  const [multiCharReplyMode, setMultiCharReplyMode] = useState<MultiCharReplyMode>('serial');
  const [airMaxBotChain, setAirMaxBotChain] = useState<number>(2);
  const [airAllowBanter, setAirAllowBanter] = useState<boolean>(true);
  const [airFollowupMode, setAirFollowupMode] = useState<AirFollowupMode>('judge');
  const [savingProfile, setSavingProfile] = useState(false);

  // Town calendar important dates (solar / lunar)
  const [importantDates, setImportantDates] = useState<ImportantDateItem[]>([]);
  const [importantDatesDirty, setImportantDatesDirty] = useState(false);
  const [savingImportantDates, setSavingImportantDates] = useState(false);
  const [newDateTitle, setNewDateTitle] = useState('');
  const [newDateIsLunar, setNewDateIsLunar] = useState(false);
  const [newDateMonth, setNewDateMonth] = useState(1);
  const [newDateDay, setNewDateDay] = useState(1);
  const [newDateNote, setNewDateNote] = useState('');
  const [newDateError, setNewDateError] = useState<string | null>(null);

  useEffect(() => {
    if (!systemConfig) return;
    if (systemConfig === selfPatchedSystemConfigRef.current) {
      return;
    }
    selfPatchedSystemConfigRef.current = null;
    setUserName(systemConfig.user_persona?.name ?? '');
    setUserDesc(systemConfig.user_persona?.description ?? '');
    setUserAppearanceTags(systemConfig.user_persona?.appearance_tags ?? '');
    setUserRefImageUrl(systemConfig.user_persona?.ref_image_url ?? null);
    setFilterEnglishCot(Boolean(systemConfig.aether_filter_english_cot));
    setPhoneDebounceEnabled(Boolean(systemConfig.phone_debounce_enabled));
    setPhoneDebounceMs(Number(systemConfig.phone_debounce_ms ?? 2000));
    setSleepGateEnabled(Boolean(systemConfig.sleep_gate_enabled));
    setMultiCharReplyMode(
      systemConfig.multi_char_reply_mode === 'parallel' ? 'parallel' : 'serial',
    );
    const normalizedRelay = normalizeAirRelayConfig(
      systemConfig as unknown as Record<string, unknown>,
    );
    setAirMaxBotChain(normalizedRelay.air_max_bot_chain);
    setAirAllowBanter(normalizedRelay.air_allow_banter);
    setAirFollowupMode(normalizedRelay.air_followup_mode);
    setImportantDates(
      Array.isArray(systemConfig.important_dates)
        ? systemConfig.important_dates.map((item) => ({ ...item }))
        : [],
    );
    setImportantDatesDirty(false);
  }, [systemConfig]);

  const handleAddImportantDate = () => {
    const cleanTitle = newDateTitle.trim();
    if (!cleanTitle) {
      setNewDateError('请填写纪念日或生日标题（1~64 字）');
      return;
    }
    if (cleanTitle.length > 64) {
      setNewDateError('标题长度不能超过 64 个字');
      return;
    }
    if (newDateNote.length > 200) {
      setNewDateError('备注长度不能超过 200 个字');
      return;
    }
    if (importantDates.length >= MAX_IMPORTANT_DATES) {
      setNewDateError(`最多支持保存 ${MAX_IMPORTANT_DATES} 条纪念日`);
      return;
    }
    const maxDay = getMaxDayForCalendar(newDateMonth, newDateIsLunar);
    const clampedDay = Math.max(1, Math.min(maxDay, newDateDay));
    const nextItem: ImportantDateItem = {
      id: `date_${Date.now().toString(36)}_${importantDates.length}`,
      title: cleanTitle,
      name: cleanTitle,
      month: newDateMonth,
      day: clampedDay,
      is_lunar: newDateIsLunar,
      calendar: newDateIsLunar ? 'lunar' : 'solar',
      note: newDateNote,
    };
    setImportantDates((prev) => [...prev, nextItem]);
    setImportantDatesDirty(true);
    setNewDateTitle('');
    setNewDateNote('');
    setNewDateError(null);
  };

  const handleRemoveImportantDate = (index: number) => {
    setImportantDates((prev) => prev.filter((_, idx) => idx !== index));
    setImportantDatesDirty(true);
  };

  const handleSaveImportantDates = async () => {
    setSavingImportantDates(true);
    try {
      await api.updateSystemConfig({
        important_dates: serializeImportantDates(importantDates),
      });
      await loadBootstrap(true);
      setImportantDatesDirty(false);
      pushToast({
        type: 'success',
        message: `小镇日历纪念日已保存（共 ${importantDates.length} 条），潮汐晨报与日程将立即感知`,
      });
    } catch (err) {
      pushApiError(err, '保存小镇日历纪念日失败');
    } finally {
      setSavingImportantDates(false);
    }
  };

  const userRefImageSrc = userRefImageUrl ? buildApiUrl(userRefImageUrl) : null;
  const userRefBusy = uploadingUserRef || extractingUserTags || deletingUserRef;
  const profileFormBusy = savingProfile || userRefBusy;
  const airMaxBotChainOptions = useMemo(
    () =>
      airMaxBotChain === 4
        ? [...AIR_MAX_BOT_CHAIN_BASE_OPTIONS, AIR_MAX_BOT_CHAIN_EXTENDED_OPTION]
        : AIR_MAX_BOT_CHAIN_BASE_OPTIONS,
    [airMaxBotChain],
  );
  const activeAirMaxBotChainOption =
    airMaxBotChainOptions.find((opt) => opt.value === airMaxBotChain) ??
    AIR_MAX_BOT_CHAIN_BASE_OPTIONS[2];
  const multiCharPrefsDirty = useMemo(() => {
    if (!systemConfig) return false;
    const persistedMode: MultiCharReplyMode =
      systemConfig.multi_char_reply_mode === 'parallel' ? 'parallel' : 'serial';
    const persistedRelay = normalizeAirRelayConfig(
      systemConfig as unknown as Record<string, unknown>,
    );
    return (
      multiCharReplyMode !== persistedMode ||
      airMaxBotChain !== persistedRelay.air_max_bot_chain ||
      airAllowBanter !== persistedRelay.air_allow_banter ||
      airFollowupMode !== persistedRelay.air_followup_mode
    );
  }, [systemConfig, multiCharReplyMode, airMaxBotChain, airAllowBanter, airFollowupMode]);

  const patchStoreUserPersonaRef = useCallback(
    (
      nextPersona: UserPersona,
      options?: { syncPersistedAppearanceTags?: boolean },
    ) => {
      const currentCfg = useAppStore.getState().systemConfig;
      if (!currentCfg) return false;
      const nextCfg: SystemConfig = {
        ...currentCfg,
        user_persona: {
          ...currentCfg.user_persona,
          ref_image_asset_id: nextPersona.ref_image_asset_id ?? null,
          ref_image_etag: nextPersona.ref_image_etag ?? null,
          ref_image_url: nextPersona.ref_image_url ?? null,
          ...(options?.syncPersistedAppearanceTags
            ? { appearance_tags: nextPersona.appearance_tags ?? '' }
            : {}),
        },
      };
      selfPatchedSystemConfigRef.current = nextCfg;
      useAppStore.setState({ systemConfig: nextCfg });
      return true;
    },
    [],
  );

  const handleUserRefFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file || profileFormBusy || profileMutationInFlightRef.current) return;
    const mime = (file.type || '').trim().toLowerCase();
    const isValidFormat = mime
      ? USER_REF_ALLOWED_MIMES.has(mime)
      : USER_REF_ALLOWED_EXT_RE.test(file.name);
    if (!isValidFormat) {
      pushToast({
        type: 'error',
        code: 'INVALID_FILE_TYPE',
        message: '仅支持 PNG、JPG/JPEG、WebP 格式的图片作为主角参考图',
      });
      return;
    }
    if (file.size <= 0) {
      pushToast({ type: 'error', code: 'EMPTY_FILE', message: '所选图片文件为空，请重新选择' });
      return;
    }
    if (file.size > USER_REF_MAX_BYTES) {
      pushToast({ type: 'error', code: 'FILE_TOO_LARGE', message: '主角参考图不能超过 10MB' });
      return;
    }

    const tagsBeforeUpload = userAppearanceTags;
    const savedAppearanceTags = systemConfig?.user_persona?.appearance_tags ?? '';
    const hasUnsavedManualTags =
      Boolean(tagsBeforeUpload.trim()) && tagsBeforeUpload !== savedAppearanceTags;
    const hadExistingTags = Boolean(tagsBeforeUpload.trim());
    profileMutationInFlightRef.current = true;
    setUploadingUserRef(true);
    setUserRefNotice(null);
    try {
      const res = await api.uploadUserReferenceImage(file, {
        extractTags: !hasUnsavedManualTags,
        overwriteTags: false,
      });
      const extractedTags = (res.extracted_tags ?? '').trim();
      const persistedTags = (res.user_persona.appearance_tags ?? '').trim();
      const hasPersistedExtractedTags =
        !hasUnsavedManualTags &&
        Boolean(extractedTags && persistedTags === extractedTags);

      setUserRefImageUrl(res.user_persona.ref_image_url ?? null);
      if (hasPersistedExtractedTags) {
        const nextTags = res.user_persona.appearance_tags ?? extractedTags;
        setUserAppearanceTags((prev) => (prev === tagsBeforeUpload ? nextTags : prev));
        const msg = '主角参考图已保存，并自动提取外貌特征词';
        setUserRefNotice({ tone: 'success', message: msg });
        pushToast({ type: 'success', message: msg });
      } else if (res.extract_error) {
        const msg = '参考图已保存，但自动提取外貌词失败，可手动填写英文外貌标签';
        setUserRefNotice({ tone: 'info', message: msg });
        pushToast({ type: 'info', message: msg });
      } else {
        const msg = hasUnsavedManualTags
          ? '主角参考图已保存（已保留当前手动编辑的外貌词，点击「保存我的资料与偏好」可一并保存）'
          : hadExistingTags
            ? '主角参考图已保存（已保留现有外貌词，可点击「重新提取外貌词」刷新）'
            : '主角参考图已保存';
        setUserRefNotice({ tone: 'success', message: msg });
        pushToast({ type: 'success', message: msg });
      }
      if (
        !patchStoreUserPersonaRef(res.user_persona, {
          syncPersistedAppearanceTags: hasPersistedExtractedTags,
        })
      ) {
        await loadBootstrap(true);
      }
    } catch (err) {
      pushApiError(err, '上传主角参考图失败');
    } finally {
      profileMutationInFlightRef.current = false;
      setUploadingUserRef(false);
    }
  };

  const handleExtractUserAppearanceTags = async () => {
    if (!userRefImageUrl || profileFormBusy || profileMutationInFlightRef.current) return;
    profileMutationInFlightRef.current = true;
    setExtractingUserTags(true);
    setUserRefNotice(null);
    try {
      const res = await api.extractUserAppearanceTags(true);
      const extractedTags = (res.extracted_tags ?? '').trim();
      const persistedTags = (res.user_persona.appearance_tags ?? '').trim();
      const hasPersistedExtractedTags = Boolean(
        extractedTags && persistedTags === extractedTags,
      );

      setUserRefImageUrl(res.user_persona.ref_image_url ?? userRefImageUrl);
      if (hasPersistedExtractedTags) {
        setUserAppearanceTags(res.user_persona.appearance_tags ?? extractedTags);
        const msg = '已根据主角参考图重新提取外貌特征词';
        setUserRefNotice({ tone: 'success', message: msg });
        pushToast({ type: 'success', message: msg });
      } else if (res.extract_error) {
        const msg = '自动提取外貌词失败，可手动填写英文外貌标签';
        setUserRefNotice({ tone: 'info', message: msg });
        pushToast({ type: 'info', message: msg });
      } else {
        const msg = '未能识别到有效外貌词，可手动填写英文外貌标签';
        setUserRefNotice({ tone: 'info', message: msg });
        pushToast({ type: 'info', message: msg });
      }
      if (
        !patchStoreUserPersonaRef(res.user_persona, {
          syncPersistedAppearanceTags: hasPersistedExtractedTags,
        })
      ) {
        await loadBootstrap(true);
      }
    } catch (err) {
      pushApiError(err, '重新提取主角外貌词失败');
    } finally {
      profileMutationInFlightRef.current = false;
      setExtractingUserTags(false);
    }
  };

  const executeDeleteUserRefImage = async () => {
    if (profileFormBusy || profileMutationInFlightRef.current) return;
    profileMutationInFlightRef.current = true;
    setDeletingUserRef(true);
    setUserRefNotice(null);
    try {
      const res = await api.deleteUserReferenceImage();
      setUserRefImageUrl(res.user_persona.ref_image_url ?? null);
      setUserRefLightboxOpen(false);
      if (!patchStoreUserPersonaRef(res.user_persona)) {
        await loadBootstrap(true);
      }
      pushToast({ type: 'success', message: '已清除主角参考图（外貌特征词已保留）' });
    } catch (err) {
      pushApiError(err, '清除主角参考图失败');
    } finally {
      profileMutationInFlightRef.current = false;
      setDeletingUserRef(false);
    }
  };

  const handleSaveProfileAndPrefs = async (e: FormEvent) => {
    e.preventDefault();
    if (profileFormBusy || profileMutationInFlightRef.current) return;
    profileMutationInFlightRef.current = true;
    setSavingProfile(true);
    try {
      await api.updateSystemConfig({
        user_persona: {
          name: userName,
          description: userDesc,
          appearance_tags: userAppearanceTags,
        },
        aether_filter_english_cot: filterEnglishCot,
        phone_debounce_enabled: phoneDebounceEnabled,
        phone_debounce_ms: Math.max(200, Math.min(10000, Number(phoneDebounceMs) || 2000)),
        sleep_gate_enabled: sleepGateEnabled,
        multi_char_reply_mode: multiCharReplyMode,
        air_max_bot_chain: airMaxBotChain,
        air_allow_banter: airAllowBanter,
        air_followup_mode: airFollowupMode,
        ...(importantDatesDirty
          ? { important_dates: serializeImportantDates(importantDates) }
          : {}),
      });
      await loadBootstrap(true);
      setImportantDatesDirty(false);
      setUserRefNotice(null);
      pushToast({ type: 'success', message: '我的资料与对话偏好已保存' });
    } catch (err) {
      pushApiError(err, '保存资料与偏好失败');
    } finally {
      profileMutationInFlightRef.current = false;
      setSavingProfile(false);
    }
  };

  // Helper to render provider + model selector row for any ModelPurpose (4A multi-key + 1B fallback)
  const renderRouteSelectors = (
    purpose: ModelPurpose,
    stacked = false,
    target: RouteSlotTarget = 'primary',
  ) => {
    const route = routesMap[purpose] ?? createEmptyModelRoute(purpose);
    const slot = readRouteSlot(route, target);
    const testIdPrefix = target === 'fallback' ? 'route-fallback' : 'route';
    const slotLabelPrefix = target === 'fallback' ? `${purpose} 回退` : purpose;
    const providerSelectId = `${routeFieldIdPrefix}-${testIdPrefix}-provider-${purpose}`;
    const keyGroupSelectId = `${routeFieldIdPrefix}-${testIdPrefix}-key-group-${purpose}`;

    const selectedProv = slot.providerId ? providerById.get(slot.providerId) : undefined;
    const savedModels = selectedProv?.models ?? [];
    const enabledKeyGroups = getEnabledKeyGroups(selectedProv);
    const isMultiKeyProvider = enabledKeyGroups.length >= 2;
    const groupedOptions: ModelComboboxGroup[] | undefined = isMultiKeyProvider
      ? enabledKeyGroups.map((g) => ({
          groupId: g.id,
          groupLabel: g.name,
          options: g.models,
        }))
      : undefined;

    const trimmedModel = (slot.modelId ?? '').trim();
    const matchingEnabledGroups = trimmedModel
      ? enabledKeyGroups.filter((g) => g.models.includes(trimmedModel))
      : [];
    const selectedEnabledGroup = slot.keyId
      ? enabledKeyGroups.find((g) => g.id === slot.keyId)
      : undefined;
    const selectedAnyGroup = slot.keyId
      ? (selectedProv?.key_groups ?? []).find((g) => g.id === slot.keyId)
      : undefined;
    const isCustomUnsavedModel = trimmedModel.length > 0 && matchingEnabledGroups.length === 0;
    const isAmbiguousUnassignedModel =
      trimmedModel.length > 0 && matchingEnabledGroups.length >= 2 && !selectedEnabledGroup;
    const isBoundToDisabledGroup = Boolean(slot.keyId && !selectedEnabledGroup);
    const showInlineKeyGroupPicker =
      isMultiKeyProvider &&
      (isCustomUnsavedModel || isAmbiguousUnassignedModel || isBoundToDisabledGroup);

    const effectiveGroupBadge = !isMultiKeyProvider ? null : selectedEnabledGroup ? (
      <span
        data-testid={`${testIdPrefix}-key-badge-${purpose}`}
        title={`当前生效 Key 分组：${selectedEnabledGroup.name}`}
        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#FCEEE8] border border-[#F2D9CC] text-[#B35B3D] text-[10px] font-medium max-w-[140px] shrink-0"
      >
        <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
        <span className="truncate">{selectedEnabledGroup.name}</span>
      </span>
    ) : selectedAnyGroup ? (
      <span
        data-testid={`${testIdPrefix}-key-badge-${purpose}`}
        title={`所绑 Key 分组「${selectedAnyGroup.name}」已停用，请重新指定`}
        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#FEF3E6] border border-[#F3D1A7] text-[#A85D16] text-[10px] font-medium max-w-[150px] shrink-0"
      >
        <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
        <span className="truncate">{selectedAnyGroup.name} (已停用)</span>
      </span>
    ) : isAmbiguousUnassignedModel ? (
      <span
        data-testid={`${testIdPrefix}-key-badge-${purpose}`}
        title="该模型存在于多个分组，请在下方指定使用的 Key 分组"
        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#FEF3E6] border border-[#F3D1A7] text-[#A85D16] text-[10px] font-medium shrink-0"
      >
        <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
        <span>请选分组</span>
      </span>
    ) : trimmedModel && enabledKeyGroups[0] ? (
      <span
        data-testid={`${testIdPrefix}-key-badge-${purpose}`}
        title={`未显式指定分组，默认走首组：${enabledKeyGroups[0].name}`}
        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#F2ECE3] border border-[#E5DBC9] text-[#6E6259] text-[10px] font-medium max-w-[150px] shrink-0"
      >
        <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
        <span className="truncate">默认 · {enabledKeyGroups[0].name}</span>
      </span>
    ) : null;

    return (
      <div className={`grid grid-cols-1 ${stacked ? 'gap-3' : 'sm:grid-cols-2 gap-2.5'}`}>
        <div className="min-w-0">
          <label
            htmlFor={providerSelectId}
            className="block text-[11px] text-[#6E6259] mb-1"
          >
            供应商
          </label>
          <select
            id={providerSelectId}
            data-testid={`${testIdPrefix}-provider-${purpose}`}
            value={slot.providerId ?? ''}
            onChange={(e) => updateRouteProvider(purpose, e.target.value, target)}
            className="w-full px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
          >
            <option value="">{target === 'fallback' ? '（不启用回退）' : '（未分配）'}</option>
            {providers.map((p) => {
              const pEnabledGroups = getEnabledKeyGroups(p);
              return (
                <option key={p.id} value={p.id}>
                  {p.name}
                  {p.is_aether_tunnel ? ' [中转隧道]' : ''}
                  {pEnabledGroups.length >= 2 ? ` (${pEnabledGroups.length}分组)` : ''}
                  {!p.enabled ? ' (已停用)' : ''}
                </option>
              );
            })}
          </select>
        </div>

        <div className="min-w-0">
          <div className="flex items-center justify-between gap-1.5 mb-1 min-w-0">
            <span className="text-[11px] text-[#6E6259] truncate">
              模型 ID {savedModels.length > 0 ? `(已存 ${savedModels.length} 个)` : ''}
            </span>
            {effectiveGroupBadge}
          </div>
          <ModelCombobox
            value={slot.modelId ?? ''}
            onChange={(nextVal) => updateRouteModelInput(purpose, nextVal, target)}
            options={savedModels}
            groupedOptions={groupedOptions}
            selectedGroupId={isMultiKeyProvider ? (slot.keyId ?? null) : undefined}
            onSelectOption={
              isMultiKeyProvider
                ? (modelId, groupId) =>
                    handleSelectRouteModelOption(purpose, modelId, groupId, target)
                : undefined
            }
            testId={`${testIdPrefix}-model-${purpose}`}
            placeholder="下拉选择或手输模型 ID"
            emptyPlaceholder={
              target === 'fallback'
                ? '选择供应商后指定回退模型 ID'
                : purpose === 'embedding'
                  ? '输入嵌入模型 ID（如 BAAI/bge-m3、text-embedding-3-small）'
                  : purpose === 'rerank'
                    ? '输入重排模型 ID（如 BAAI/bge-reranker-v2-m3、jina-reranker-v2）'
                    : '输入模型 ID（如 gemini-2.5-pro）'
            }
            ariaLabel={`${slotLabelPrefix} 模型 ID`}
          />
          {showInlineKeyGroupPicker && (
            <div className="mt-1.5 flex items-center gap-1.5 min-w-0">
              <label
                htmlFor={keyGroupSelectId}
                className="inline-flex items-center gap-1 text-[10px] text-[#8C7F74] shrink-0"
              >
                <KeyRound className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                <span>{isAmbiguousUnassignedModel ? '指定分组' : 'Key 分组'}</span>
              </label>
              <select
                id={keyGroupSelectId}
                data-testid={`${testIdPrefix}-key-group-${purpose}`}
                aria-label={`${slotLabelPrefix} Key 分组`}
                value={slot.keyId ?? ''}
                onChange={(e) => updateRouteKeyGroup(purpose, e.target.value, target)}
                className="flex-1 min-w-0 px-2 py-1 rounded-lg bg-[#FAF7F2] border border-[#E5DBC9] text-[11px] text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
              >
                <option value="">
                  默认分组{enabledKeyGroups[0] ? `（${enabledKeyGroups[0].name}）` : ''}
                </option>
                {enabledKeyGroups.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.name}
                    {g.api_key_masked ? ` (${g.api_key_masked})` : ''}
                  </option>
                ))}
                {isBoundToDisabledGroup && selectedAnyGroup && (
                  <option value={selectedAnyGroup.id} disabled>
                    {selectedAnyGroup.name}（已停用）
                  </option>
                )}
              </select>
            </div>
          )}
        </div>
      </div>
    );
  };

  if (isLegacyCharactersRedirect) {
    return null;
  }

  return (
    <div className="max-w-5xl mx-auto w-full px-4 sm:px-6 py-5 sm:py-7 space-y-5">
      {/* Header */}
      <div className="flex flex-col gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-[#2C2520] flex items-center gap-2">
            <SlidersHorizontal className="w-5 h-5 text-[#C86D4E] shrink-0" />
            <span>模型与小镇设置</span>
          </h1>
          <p className="text-xs sm:text-sm text-[#6E6259] mt-1">
            管理独立模型供应商与多 Key 分组、模型分配、我的资料、语音推送、生图引擎与多世界地图
          </p>
        </div>

        {/* 5 Segmented Tabs (Single-Row Accessible Tablist) */}
        <div
          ref={settingsTabListRef}
          role="tablist"
          aria-label="设置分类"
          onKeyDown={handleTabListKeyDown}
          {...({ focusgroup: 'tablist wrap nomemory' } as Record<string, unknown>)}
          className="inline-flex flex-nowrap max-w-full overflow-x-auto no-scrollbar tide-tab-scroll p-1 rounded-2xl bg-[#EFE9DF] border border-[#E4DACB] self-start gap-1"
        >
          <button
            id={`${settingsTabIdPrefix}-providers`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'providers'}
            tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : activeTab === 'providers' ? 0 : -1}
            data-testid="settings-tab-providers"
            onClick={() => handleTabChange('providers')}
            onFocus={(e) => scrollTabIntoView(e.currentTarget)}
            {...(activeTab === 'providers' ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
            className={`tide-tab shrink-0 min-h-[44px] inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
              activeTab === 'providers'
                ? 'bg-white text-[#2C2520] shadow-xs'
                : 'text-[#6E6259] hover:text-[#2C2520]'
            }`}
          >
            <Server className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
            <span>模型供应商与分配</span>
          </button>

          <button
            id={`${settingsTabIdPrefix}-profile`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'profile'}
            tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : activeTab === 'profile' ? 0 : -1}
            data-testid="settings-tab-profile"
            onClick={() => handleTabChange('profile')}
            onFocus={(e) => scrollTabIntoView(e.currentTarget)}
            {...(activeTab === 'profile' ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
            className={`tide-tab shrink-0 min-h-[44px] inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
              activeTab === 'profile'
                ? 'bg-white text-[#2C2520] shadow-xs'
                : 'text-[#6E6259] hover:text-[#2C2520]'
            }`}
          >
            <User className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
            <span>我的资料与场景</span>
          </button>

          <button
            id={`${settingsTabIdPrefix}-voice-proactive`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'voice-proactive'}
            tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : activeTab === 'voice-proactive' ? 0 : -1}
            data-testid="settings-tab-voice-proactive"
            onClick={() => handleTabChange('voice-proactive')}
            onFocus={(e) => scrollTabIntoView(e.currentTarget)}
            {...(activeTab === 'voice-proactive' ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
            className={`tide-tab shrink-0 min-h-[44px] inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
              activeTab === 'voice-proactive'
                ? 'bg-white text-[#2C2520] shadow-xs'
                : 'text-[#6E6259] hover:text-[#2C2520]'
            }`}
          >
            <Volume2 className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
            <span>语音与主动推送</span>
          </button>

          <button
            id={`${settingsTabIdPrefix}-image-gen`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'image-gen'}
            tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : activeTab === 'image-gen' ? 0 : -1}
            data-testid="settings-tab-image-gen"
            onClick={() => handleTabChange('image-gen')}
            onFocus={(e) => scrollTabIntoView(e.currentTarget)}
            {...(activeTab === 'image-gen' ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
            className={`tide-tab shrink-0 min-h-[44px] inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
              activeTab === 'image-gen'
                ? 'bg-white text-[#2C2520] shadow-xs'
                : 'text-[#6E6259] hover:text-[#2C2520]'
            }`}
          >
            <ImageIcon className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
            <span>生图引擎</span>
          </button>

          <button
            id={`${settingsTabIdPrefix}-world`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'world'}
            tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : activeTab === 'world' ? 0 : -1}
            data-testid="settings-tab-world"
            onClick={() => handleTabChange('world')}
            onFocus={(e) => scrollTabIntoView(e.currentTarget)}
            {...(activeTab === 'world' ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
            className={`tide-tab shrink-0 min-h-[44px] inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
              activeTab === 'world'
                ? 'bg-white text-[#2C2520] shadow-xs'
                : 'text-[#6E6259] hover:text-[#2C2520]'
            }`}
          >
            <Globe2 className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
            <span>世界与地图</span>
          </button>
        </div>
      </div>

      {/* App Version & In-App OTA Update Card (compact, always reachable from Settings top) */}
      <AppUpdateCard compact className="shadow-[0_2px_14px_rgba(44,37,32,0.03)]" />

      {/* ===================================================================== */}
      {/* TAB 1: PROVIDERS & MODEL ROUTES                                       */}
      {/* ===================================================================== */}
      {activeTab === 'providers' && (
        <div role="tabpanel" aria-labelledby={`${settingsTabIdPrefix}-providers`} className="space-y-6">
          {/* UPPER SECTION: INDEPENDENT MODEL PROVIDERS */}
          <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-[#F2ECE3]">
              <div>
                <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                  <Server className="w-4 h-4 text-[#C86D4E]" />
                  <span>独立模型供应商</span>
                </h2>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  支持 OpenAI Chat / Responses / Gemini Native 及兼容中转/隧道，密钥在服务端加密存储
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  data-testid="provider-add-btn"
                  onClick={openNewProviderForm}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>新增供应商</span>
                </button>
              </div>
            </div>

            {/* Provider Add / Edit Form */}
            {providerFormOpen && (
              <form
                data-testid="provider-form"
                onSubmit={handleSaveProvider}
                className="rounded-2xl bg-[#FAF7F2] border border-[#E5DBC9] p-4 sm:p-5 space-y-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-[#2C2520]">
                    {providerForm.editingId ? '编辑供应商' : '新增模型供应商'}
                  </h3>
                  <button
                    type="button"
                    onClick={() => {
                      setProviderFormOpen(false);
                      setProviderForm(EMPTY_PROVIDER_FORM);
                    }}
                    className="p-1 rounded-lg text-[#8C7F74] hover:bg-[#EFE9DF] cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                  <div className="min-w-0">
                    <label className="block text-xs font-medium text-[#6E6259] mb-1">
                      供应商名称 *
                    </label>
                    <input
                      type="text"
                      data-testid="provider-input-name"
                      required
                      value={providerForm.name}
                      onChange={(e) => setProviderForm((f) => ({ ...f, name: e.target.value }))}
                      placeholder="例如 OpenAI / Gemini / 兼容中转"
                      className="w-full px-3 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <div className="min-w-0">
                    <label className="block text-xs font-medium text-[#6E6259] mb-1">协议 *</label>
                    <select
                      data-testid="provider-input-protocol"
                      aria-describedby={`${routeFieldIdPrefix}-protocol-hint`}
                      value={providerForm.protocol}
                      onChange={(e) =>
                        setProviderForm((f) => ({
                          ...f,
                          protocol: e.target.value as ProviderProtocol,
                        }))
                      }
                      className="w-full px-3 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    >
                      {PROTOCOL_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label} ({opt.hint})
                        </option>
                      ))}
                    </select>
                    <p
                      id={`${routeFieldIdPrefix}-protocol-hint`}
                      data-testid="provider-protocol-endpoint-hint"
                      className="mt-1.5 text-[11px] leading-relaxed text-[#6E6259]"
                    >
                      Base URL 填到 /v1 即可，无需单建嵌入/重排协议；分配给 Embedding / Rerank 时系统会自动拼接 /embeddings 与 /rerank（Gemini 自动拼接 :batchEmbedContents）。
                    </p>
                  </div>

                  <div className="sm:col-span-2">
                    <label className="block text-xs font-medium text-[#6E6259] mb-1">
                      Base URL *
                    </label>
                    <input
                      type="url"
                      data-testid="provider-input-baseurl"
                      required
                      value={providerForm.base_url}
                      onChange={(e) => setProviderForm((f) => ({ ...f, base_url: e.target.value }))}
                      placeholder="https://api.example.com/v1"
                      className="w-full px-3 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  {providerForm.editingId &&
                    (providerById.get(providerForm.editingId)?.key_groups?.length ?? 0) >= 2 && (
                      <div className="sm:col-span-2 rounded-xl bg-[#FEF8F2] border border-[#F0D9C2] px-3 py-2 text-[11px] text-[#8A5A2B]">
                        该供应商已启用多 Key 分组：各分组的独立密钥与模型列表请在供应商卡片下方「Key 分组管理」中维护（此处修改默认仅同步首组）。
                      </div>
                    )}

                  <div className="sm:col-span-2">
                    <label className="block text-xs font-medium text-[#6E6259] mb-1">
                      API Key
                      {providerForm.editingId && providerForm.has_key && (
                        <span className="ml-2 font-mono text-[11px] text-[#5E836D]">
                          （当前已加密存储 {providerForm.key_hint || '****'}，留空保持不变）
                        </span>
                      )}
                    </label>
                    <input
                      type="password"
                      data-testid="provider-input-apikey"
                      autoComplete="off"
                      disabled={providerForm.clear_api_key}
                      value={providerForm.api_key}
                      onChange={(e) => setProviderForm((f) => ({ ...f, api_key: e.target.value }))}
                      placeholder={
                        providerForm.editingId
                          ? '输入新密钥以替换，留空保留原密钥'
                          : '输入 API Key（可留空，如无鉴权）'
                      }
                      className="w-full px-3 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm font-mono text-[#2C2520] disabled:opacity-50 focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    {providerForm.editingId && providerForm.has_key && (
                      <label className="mt-1.5 inline-flex items-center gap-1.5 text-xs text-[#9E2F2A] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={providerForm.clear_api_key}
                          onChange={(e) =>
                            setProviderForm((f) => ({
                              ...f,
                              clear_api_key: e.target.checked,
                              api_key: e.target.checked ? '' : f.api_key,
                            }))
                          }
                          className="accent-[#A63530]"
                        />
                        <span>清除当前已保存的 API Key</span>
                      </label>
                    )}
                  </div>

                  <div className="sm:col-span-2">
                    <label className="block text-xs font-medium text-[#6E6259] mb-1">
                      手动模型列表（每行一个或逗号分隔；也可保存后点「探测模型列表」勾选）
                    </label>
                    <textarea
                      rows={2}
                      data-testid="provider-input-models"
                      value={providerForm.modelsText}
                      onChange={(e) =>
                        setProviderForm((f) => ({ ...f, modelsText: e.target.value }))
                      }
                      placeholder="例如 gemini-2.5-pro, gpt-4o-mini"
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                  <div className="flex flex-wrap items-center gap-4">
                    <label className="inline-flex items-center gap-2 text-xs font-medium text-[#2C2520] cursor-pointer">
                      <input
                        type="checkbox"
                        data-testid="provider-input-aether"
                        checked={providerForm.is_aether_tunnel}
                        onChange={(e) =>
                          setProviderForm((f) => ({ ...f, is_aether_tunnel: e.target.checked }))
                        }
                        className="w-4 h-4 accent-[#C86D4E]"
                      />
                      <span>兼容中转/隧道模式（启用英文 CoT 过滤与 /health 探测）</span>
                    </label>

                    <label className="inline-flex items-center gap-2 text-xs font-medium text-[#2C2520] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={providerForm.enabled}
                        onChange={(e) =>
                          setProviderForm((f) => ({ ...f, enabled: e.target.checked }))
                        }
                        className="w-4 h-4 accent-[#5E836D]"
                      />
                      <span>启用该供应商</span>
                    </label>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setProviderFormOpen(false);
                        setProviderForm(EMPTY_PROVIDER_FORM);
                      }}
                      className="px-3.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-medium text-[#6E6259] hover:bg-[#F5EFE6] cursor-pointer"
                    >
                      取消
                    </button>
                    <button
                      type="submit"
                      data-testid="provider-submit-btn"
                      disabled={savingProvider}
                      className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer"
                    >
                      {savingProvider ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Save className="w-3.5 h-3.5" />
                      )}
                      <span>{providerForm.editingId ? '保存修改' : '创建供应商'}</span>
                    </button>
                  </div>
                </div>
              </form>
            )}

            {/* Provider List */}
            {loadingProviders ? (
              <div className="py-8 flex items-center justify-center gap-2 text-sm text-[#6E6259]">
                <Loader2 className="w-5 h-5 animate-spin text-[#C86D4E]" />
                <span>正在加载供应商列表…</span>
              </div>
            ) : providers.length === 0 ? (
              <div className="rounded-2xl bg-[#FAF7F2] border border-dashed border-[#DFD5C7] p-6 text-center space-y-2">
                <p className="text-sm font-medium text-[#2C2520]">还没有配置任何模型供应商</p>
                <p className="text-xs text-[#6E6259]">
                  点击上方「新增供应商」开始配置。
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                {providers.map((p) => {
                  const probe = probeStates[p.id];
                  const isProbing = probingProviderId === p.id;
                  const filteredProbeModels = probe
                    ? probe.models.filter((m) =>
                        probe.search.trim()
                          ? m.toLowerCase().includes(probe.search.trim().toLowerCase())
                          : true,
                      )
                    : [];
                  const keyGroups = p.key_groups ?? [];
                  const enabledKeyGroupCount = keyGroups.filter((g) => g.enabled).length;
                  const isMultiKey = keyGroups.length >= 2;
                  const isAddingKeyGroup =
                    keyGroupForm?.providerId === p.id && keyGroupForm.editingKeyId === null;

                  return (
                    <div
                      key={p.id}
                      data-testid={`provider-card-${p.id}`}
                      className={`rounded-2xl border border-[#EAE2D7] p-4 space-y-3 transition-colors ${
                        p.enabled ? 'bg-[#FCFBF8]' : 'bg-[#FAF7F2]/60 opacity-75'
                      }`}
                    >
                      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                        <div className="min-w-0 space-y-1.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-semibold text-[#2C2520]">{p.name}</span>
                            <span className="px-2 py-0.5 rounded-md bg-[#F2ECE3] text-[#6E6259] text-[11px] font-mono">
                              {formatProtocolBadge(p.protocol)}
                            </span>
                            {isMultiKey && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#ECF4EE] text-[#355A44] text-[11px] font-medium">
                                <KeyRound className="w-3 h-3" />
                                多 Key · {enabledKeyGroupCount}/{keyGroups.length} 组
                              </span>
                            )}
                            {p.is_aether_tunnel && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#FCEEE8] text-[#B35B3D] text-[11px] font-medium">
                                <Zap className="w-3 h-3" aria-hidden="true" />
                                中转隧道
                              </span>
                            )}
                            {!p.enabled && (
                              <span className="px-2 py-0.5 rounded-md bg-[#EFE9DF] text-[#8C7F74] text-[11px]">
                                已停用
                              </span>
                            )}
                          </div>

                          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[#6E6259]">
                            <span className="font-mono break-all">{p.base_url}</span>
                            <span className="inline-flex items-center gap-1 shrink-0">
                              <KeyRound className="w-3.5 h-3.5 text-[#5E836D]" />
                              {p.has_key ? (
                                <span className="font-mono text-[#355A44]">
                                  已设密钥 ({p.key_hint || '****'})
                                </span>
                              ) : (
                                <span className="text-[#9C8F84]">未配置密钥</span>
                              )}
                            </span>
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                          <button
                            type="button"
                            data-testid={`provider-probe-${p.id}`}
                            disabled={isProbing}
                            onClick={() => void handleProbeProvider(p)}
                            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-[#ECF4EE] hover:bg-[#DFEDE3] border border-[#C9E0CF] text-[#355A44] text-xs font-medium disabled:opacity-50 cursor-pointer"
                          >
                            {isProbing ? (
                              <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            ) : (
                              <Radar className="w-3.5 h-3.5" />
                            )}
                            <span>探测模型列表</span>
                          </button>

                          <button
                            type="button"
                            data-testid={`provider-edit-${p.id}`}
                            onClick={() => openEditProviderForm(p)}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-xs text-[#6E6259] cursor-pointer"
                          >
                            <Edit3 className="w-3.5 h-3.5" />
                            <span>编辑</span>
                          </button>

                          <button
                            type="button"
                            data-testid={`provider-delete-${p.id}`}
                            disabled={deletingProviderId === p.id}
                            onClick={() => void handleDeleteProvider(p)}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-xs text-[#A63530] disabled:opacity-50 cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                            <span>删除</span>
                          </button>
                        </div>
                      </div>

                      {/* Saved models chips */}
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-[11px] text-[#8C7F74] mr-1">
                          已保存模型 ({p.models.length})：
                        </span>
                        {p.models.length === 0 ? (
                          <span className="text-[11px] text-[#9C8F84] italic">
                            暂无（可点击「探测模型列表」拉取并手动勾选保存）
                          </span>
                        ) : (
                          p.models.map((m) => (
                            <span
                              key={m}
                              data-testid={`provider-saved-model-${p.id}`}
                              className="px-2 py-0.5 rounded-lg bg-white border border-[#E5DBC9] text-[11px] font-mono text-[#2C2520]"
                            >
                              {m}
                            </span>
                          ))
                        )}
                      </div>

                      {/* PROBE CANDIDATES PANEL (NEVER AUTO-SAVES!) */}
                      {probe && (
                        <div
                          data-testid={`provider-probe-panel-${p.id}`}
                          className="rounded-2xl bg-[#FAF7F2] border border-[#DFD4C4] p-3.5 sm:p-4 space-y-3"
                        >
                          <div className="flex flex-wrap items-start justify-between gap-2">
                            <div className="space-y-1">
                              <div className="text-xs font-semibold text-[#2C2520] flex items-center gap-1.5">
                                <Radar className="w-3.5 h-3.5 text-[#5E836D]" />
                                <span>{probe.healthNote || '探测结果候选列表'}</span>
                              </div>
                              <p className="text-[11px] text-[#A85D16] bg-[#FEF3E6] border border-[#F3D1A7] px-2.5 py-1 rounded-lg inline-block">
                                勾选后请点击「保存模型列表」才会持久化；未点击保存前刷新页面不会改动数据库。
                              </p>
                            </div>
                            <button
                              type="button"
                              onClick={() =>
                                setProbeStates((prev) => {
                                  const next = { ...prev };
                                  delete next[p.id];
                                  return next;
                                })
                              }
                              aria-label="关闭探测面板"
                              className="p-1 rounded-lg text-[#8C7F74] hover:bg-[#EFE9DF] cursor-pointer"
                            >
                              <X className="w-4 h-4" />
                            </button>
                          </div>

                          {probe.error ? (
                            <div className="flex items-start gap-2 p-3 rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] text-xs text-[#9E2F2A]">
                              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                              <span className="break-words">{probe.error}</span>
                            </div>
                          ) : probe.models.length === 0 ? (
                            <div className="text-xs text-[#6E6259]">上游未返回可用模型 ID。</div>
                          ) : (
                            <>
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="relative flex-1 min-w-[180px]">
                                  <Search className="w-3.5 h-3.5 text-[#9C8F84] absolute left-2.5 top-1/2 -translate-y-1/2" />
                                  <input
                                    type="text"
                                    value={probe.search}
                                    onChange={(e) =>
                                      setProbeStates((prev) => ({
                                        ...prev,
                                        [p.id]: { ...prev[p.id], search: e.target.value },
                                      }))
                                    }
                                    placeholder="筛选候选模型…"
                                    className="w-full pl-8 pr-3 py-1.5 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                  />
                                </div>
                                <div className="flex items-center gap-2 text-xs">
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setProbeSelectionBulk(p.id, filteredProbeModels)
                                    }
                                    className="text-[#5E836D] hover:underline cursor-pointer"
                                  >
                                    全选当前 ({filteredProbeModels.length})
                                  </button>
                                  <span className="text-[#D8CFC3]">|</span>
                                  <button
                                    type="button"
                                    onClick={() => setProbeSelectionBulk(p.id, [])}
                                    className="text-[#6E6259] hover:underline cursor-pointer"
                                  >
                                    清空
                                  </button>
                                </div>
                              </div>

                              <div className="max-h-52 overflow-y-auto grid grid-cols-1 sm:grid-cols-2 gap-1.5 pr-1">
                                {filteredProbeModels.map((modelId) => {
                                  const checked = probe.selected.has(modelId);
                                  return (
                                    <label
                                      key={modelId}
                                      className={`flex items-center gap-2 px-2.5 py-1.5 rounded-xl border text-xs font-mono cursor-pointer transition-colors ${
                                        checked
                                          ? 'bg-[#FCEEE8]/70 border-[#E8BFA9] text-[#2C2520]'
                                          : 'bg-white border-[#EAE2D7] text-[#6E6259] hover:bg-[#FAF7F2]'
                                      }`}
                                    >
                                      <input
                                        type="checkbox"
                                        checked={checked}
                                        onChange={() => toggleProbeCandidate(p.id, modelId)}
                                        className="accent-[#C86D4E] shrink-0"
                                      />
                                      <span className="truncate" title={modelId}>
                                        {modelId}
                                      </span>
                                    </label>
                                  );
                                })}
                              </div>

                              <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#EAE2D7]">
                                <span className="text-xs text-[#6E6259]">
                                  已勾选 <strong className="text-[#2C2520]">{probe.selected.size}</strong> 个模型
                                </span>
                                <button
                                  type="button"
                                  data-testid={`provider-save-models-${p.id}`}
                                  disabled={probe.saving}
                                  onClick={() => void handleSaveProbedModels(p)}
                                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer"
                                >
                                  {probe.saving ? (
                                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                  ) : (
                                    <Check className="w-3.5 h-3.5" />
                                  )}
                                  <span>保存模型列表</span>
                                </button>
                              </div>
                            </>
                          )}
                        </div>
                      )}

                      {/* KEY GROUPS MANAGEMENT (4A: Multi-Key Same-Relay Support) */}
                      <div
                        data-testid={`provider-key-groups-${p.id}`}
                        className={`rounded-xl border border-[#EFE8DC] ${
                          isMultiKey ? 'bg-[#FAF7F2]/80 p-3 space-y-2.5' : 'bg-[#FAF7F2]/50 px-3 py-2 space-y-2'
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                            <KeyRound className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" />
                            <span className="text-xs font-semibold text-[#2C2520]">
                              Key 分组管理 ({keyGroups.length})
                            </span>
                            {isMultiKey ? (
                              <span className="px-1.5 py-0.5 rounded-md bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-medium">
                                多 Key 独立路由
                              </span>
                            ) : (
                              <span className="text-[11px] text-[#8C7F74]">
                                同站多渠道可添加独立 Key 分组
                              </span>
                            )}
                          </div>

                          <button
                            type="button"
                            data-testid={`provider-add-key-${p.id}`}
                            onClick={() => openNewKeyGroupForm(p.id)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white hover:bg-[#FCEEE8] border border-[#E5DBC9] hover:border-[#E8BFA9] text-[#B35B3D] text-[11px] font-medium transition-colors cursor-pointer shrink-0"
                          >
                            <Plus className="w-3 h-3" />
                            <span>新增分组 Key</span>
                          </button>
                        </div>

                        {/* Inline Create Key Group Form */}
                        {isAddingKeyGroup && keyGroupForm && (
                          <form
                            data-testid={`provider-key-form-${p.id}`}
                            onSubmit={handleSaveKeyGroup}
                            className="rounded-xl bg-white border border-[#E5DBC9] p-3 space-y-2.5"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-semibold text-[#2C2520]">
                                新增 Key 分组
                              </span>
                              <button
                                type="button"
                                onClick={() => setKeyGroupForm(null)}
                                aria-label="取消新增 Key 分组"
                                className="p-0.5 rounded-md text-[#8C7F74] hover:bg-[#EFE9DF] cursor-pointer"
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            </div>

                            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                              <div className="min-w-0">
                                <label className="block text-[11px] font-medium text-[#6E6259] mb-1">
                                  分组名称 *
                                </label>
                                <input
                                  type="text"
                                  required
                                  data-testid={`provider-key-input-name-${p.id}`}
                                  value={keyGroupForm.name}
                                  onChange={(e) =>
                                    setKeyGroupForm((f) => (f ? { ...f, name: e.target.value } : f))
                                  }
                                  placeholder="例如 Claude 渠道 / Gemini 渠道 / 低价池"
                                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                />
                              </div>

                              <div className="min-w-0">
                                <label className="block text-[11px] font-medium text-[#6E6259] mb-1">
                                  分组 API Key（服务端加密）
                                </label>
                                <input
                                  type="password"
                                  autoComplete="off"
                                  data-testid={`provider-key-input-apikey-${p.id}`}
                                  value={keyGroupForm.api_key}
                                  onChange={(e) =>
                                    setKeyGroupForm((f) =>
                                      f ? { ...f, api_key: e.target.value } : f,
                                    )
                                  }
                                  placeholder="输入该分组专属 API Key（可留空）"
                                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                />
                              </div>

                              <div className="sm:col-span-2 min-w-0">
                                <label className="block text-[11px] font-medium text-[#6E6259] mb-1">
                                  可选模型列表（每行一个或逗号分隔；也可保存后点该组「探测模型」勾选）
                                </label>
                                <textarea
                                  rows={2}
                                  data-testid={`provider-key-input-models-${p.id}`}
                                  value={keyGroupForm.modelsText}
                                  onChange={(e) =>
                                    setKeyGroupForm((f) =>
                                      f ? { ...f, modelsText: e.target.value } : f,
                                    )
                                  }
                                  placeholder="例如 claude-sonnet-4-20250514, gemini-2.5-pro"
                                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                />
                              </div>
                            </div>

                            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                              <label className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#2C2520] cursor-pointer">
                                <input
                                  type="checkbox"
                                  checked={keyGroupForm.enabled}
                                  onChange={(e) =>
                                    setKeyGroupForm((f) =>
                                      f ? { ...f, enabled: e.target.checked } : f,
                                    )
                                  }
                                  className="w-3.5 h-3.5 accent-[#5E836D]"
                                />
                                <span>启用该分组</span>
                              </label>

                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  onClick={() => setKeyGroupForm(null)}
                                  className="px-2.5 py-1.5 rounded-lg bg-white border border-[#E8E0D5] text-[11px] font-medium text-[#6E6259] hover:bg-[#F5EFE6] cursor-pointer"
                                >
                                  取消
                                </button>
                                <button
                                  type="submit"
                                  data-testid={`provider-key-submit-${p.id}`}
                                  disabled={savingKeyGroup}
                                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-[11px] font-medium cursor-pointer"
                                >
                                  {savingKeyGroup ? (
                                    <Loader2 className="w-3 h-3 animate-spin" />
                                  ) : (
                                    <Save className="w-3 h-3" />
                                  )}
                                  <span>保存分组</span>
                                </button>
                              </div>
                            </div>
                          </form>
                        )}

                        {/* Key Groups List */}
                        {keyGroups.length === 0 ? (
                          !isAddingKeyGroup && (
                            <p className="text-[11px] text-[#9C8F84] italic">
                              暂无 Key 分组，可点击右上角「新增分组 Key」配置。
                            </p>
                          )
                        ) : (
                          <div className="space-y-2">
                            {keyGroups.map((g) => {
                              const isEditingThisKey =
                                keyGroupForm?.providerId === p.id &&
                                keyGroupForm.editingKeyId === g.id;
                              const keyProbe = keyProbeStates[g.id];
                              const isProbingKey = probingKeyGroupId === g.id;
                              const filteredKeyProbeModels = keyProbe
                                ? keyProbe.models.filter((m) =>
                                    keyProbe.search.trim()
                                      ? m.toLowerCase().includes(keyProbe.search.trim().toLowerCase())
                                      : true,
                                  )
                                : [];
                              const visibleLimit = isMultiKey ? 16 : 8;
                              const isModelsExpanded = Boolean(expandedKeyModels[g.id]);
                              const displayedGroupModels =
                                isModelsExpanded || g.models.length <= visibleLimit
                                  ? g.models
                                  : g.models.slice(0, visibleLimit);
                              const hiddenModelsCount = Math.max(
                                0,
                                g.models.length - displayedGroupModels.length,
                              );

                              return (
                                <div
                                  key={g.id}
                                  data-testid={`provider-key-item-${g.id}`}
                                  className={`rounded-xl border border-[#EAE2D7] ${
                                    isMultiKey ? 'px-3 py-2.5' : 'px-2.5 py-2'
                                  } space-y-2 transition-colors ${
                                    g.enabled ? 'bg-white' : 'bg-[#FAF7F2]/70 opacity-75'
                                  }`}
                                >
                                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                                    <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                                      <span className="text-xs font-semibold text-[#2C2520] break-words">
                                        {g.name}
                                      </span>
                                      {g.has_api_key ? (
                                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#ECF4EE] text-[#355A44] text-[10px] font-mono">
                                          <KeyRound className="w-2.5 h-2.5 shrink-0" />
                                          <span>{g.api_key_masked || '****'}</span>
                                        </span>
                                      ) : (
                                        <span className="px-1.5 py-0.5 rounded-md bg-[#F2ECE3] text-[#9C8F84] text-[10px]">
                                          未设密钥
                                        </span>
                                      )}
                                      {!g.enabled && (
                                        <span className="px-1.5 py-0.5 rounded-md bg-[#EFE9DF] text-[#8C7F74] text-[10px]">
                                          已停用
                                        </span>
                                      )}
                                      <span className="text-[10px] text-[#8C7F74]">
                                        {g.models.length} 个模型
                                      </span>
                                    </div>

                                    <div className="flex flex-wrap items-center gap-1 shrink-0">
                                      <button
                                        type="button"
                                        data-testid={`provider-key-probe-${g.id}`}
                                        disabled={isProbingKey}
                                        onClick={() => void handleProbeKeyGroup(p, g)}
                                        className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#ECF4EE] hover:bg-[#DFEDE3] border border-[#C9E0CF] text-[#355A44] text-[11px] font-medium disabled:opacity-50 cursor-pointer"
                                      >
                                        {isProbingKey ? (
                                          <Loader2 className="w-3 h-3 animate-spin" />
                                        ) : (
                                          <Radar className="w-3 h-3" />
                                        )}
                                        <span>探测模型</span>
                                      </button>

                                      <button
                                        type="button"
                                        data-testid={`provider-key-edit-${g.id}`}
                                        onClick={() => openEditKeyGroupForm(p.id, g)}
                                        className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-[11px] text-[#6E6259] cursor-pointer"
                                      >
                                        <Edit3 className="w-3 h-3" />
                                        <span>编辑</span>
                                      </button>

                                      <button
                                        type="button"
                                        data-testid={`provider-key-delete-${g.id}`}
                                        disabled={deletingKeyGroupId === g.id}
                                        onClick={() => void handleDeleteKeyGroup(p, g)}
                                        className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-[11px] text-[#A63530] disabled:opacity-50 cursor-pointer"
                                      >
                                        <Trash2 className="w-3 h-3" />
                                        <span>删除</span>
                                      </button>
                                    </div>
                                  </div>

                                  {/* Saved models chips for this key group */}
                                  {g.models.length > 0 ? (
                                    <div className="flex flex-wrap items-center gap-1">
                                      {displayedGroupModels.map((m) => (
                                        <span
                                          key={m}
                                          data-testid={`provider-key-saved-model-${g.id}`}
                                          className="px-1.5 py-0.5 rounded-md bg-[#FAF7F2] border border-[#E8E0D5] text-[10px] font-mono text-[#2C2520] break-all"
                                        >
                                          {m}
                                        </span>
                                      ))}
                                      {hiddenModelsCount > 0 && (
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setExpandedKeyModels((prev) => ({
                                              ...prev,
                                              [g.id]: true,
                                            }))
                                          }
                                          className="px-1.5 py-0.5 rounded-md bg-[#F2ECE3] hover:bg-[#EAE1D3] text-[10px] text-[#6E6259] cursor-pointer"
                                        >
                                          +{hiddenModelsCount} 展开
                                        </button>
                                      )}
                                      {isModelsExpanded && g.models.length > visibleLimit && (
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setExpandedKeyModels((prev) => ({
                                              ...prev,
                                              [g.id]: false,
                                            }))
                                          }
                                          className="px-1.5 py-0.5 rounded-md bg-[#F2ECE3] hover:bg-[#EAE1D3] text-[10px] text-[#6E6259] cursor-pointer"
                                        >
                                          收起
                                        </button>
                                      )}
                                    </div>
                                  ) : (
                                    isMultiKey && (
                                      <p className="text-[10px] text-[#9C8F84] italic">
                                        该分组暂无已存模型（可点「探测模型」勾选保存或「编辑」手填）
                                      </p>
                                    )
                                  )}

                                  {/* Inline Edit Key Group Form */}
                                  {isEditingThisKey && keyGroupForm && (
                                    <form
                                      data-testid={`provider-key-edit-form-${g.id}`}
                                      onSubmit={handleSaveKeyGroup}
                                      className="rounded-xl bg-[#FAF7F2] border border-[#E5DBC9] p-3 space-y-2.5"
                                    >
                                      <div className="flex items-center justify-between gap-2">
                                        <span className="text-xs font-semibold text-[#2C2520]">
                                          编辑 Key 分组
                                        </span>
                                        <button
                                          type="button"
                                          onClick={() => setKeyGroupForm(null)}
                                          aria-label="取消编辑 Key 分组"
                                          className="p-0.5 rounded-md text-[#8C7F74] hover:bg-[#EFE9DF] cursor-pointer"
                                        >
                                          <X className="w-3.5 h-3.5" />
                                        </button>
                                      </div>

                                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                                        <div className="min-w-0">
                                          <label className="block text-[11px] font-medium text-[#6E6259] mb-1">
                                            分组名称 *
                                          </label>
                                          <input
                                            type="text"
                                            required
                                            data-testid={`provider-key-edit-name-${g.id}`}
                                            value={keyGroupForm.name}
                                            onChange={(e) =>
                                              setKeyGroupForm((f) =>
                                                f ? { ...f, name: e.target.value } : f,
                                              )
                                            }
                                            className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                          />
                                        </div>

                                        <div className="min-w-0">
                                          <label className="block text-[11px] font-medium text-[#6E6259] mb-1">
                                            API Key
                                            {keyGroupForm.has_api_key && (
                                              <span className="ml-1.5 font-mono text-[10px] text-[#5E836D]">
                                                ({keyGroupForm.api_key_masked || '****'}，留空不变)
                                              </span>
                                            )}
                                          </label>
                                          <input
                                            type="password"
                                            autoComplete="off"
                                            disabled={keyGroupForm.clear_api_key}
                                            data-testid={`provider-key-edit-apikey-${g.id}`}
                                            value={keyGroupForm.api_key}
                                            onChange={(e) =>
                                              setKeyGroupForm((f) =>
                                                f ? { ...f, api_key: e.target.value } : f,
                                              )
                                            }
                                            placeholder="输入新密钥替换，留空保留原密钥"
                                            className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] disabled:opacity-50 focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                          />
                                          {keyGroupForm.has_api_key && (
                                            <label className="mt-1 inline-flex items-center gap-1 text-[11px] text-[#9E2F2A] cursor-pointer">
                                              <input
                                                type="checkbox"
                                                checked={keyGroupForm.clear_api_key}
                                                onChange={(e) =>
                                                  setKeyGroupForm((f) =>
                                                    f
                                                      ? {
                                                          ...f,
                                                          clear_api_key: e.target.checked,
                                                          api_key: e.target.checked
                                                            ? ''
                                                            : f.api_key,
                                                        }
                                                      : f,
                                                  )
                                                }
                                                className="accent-[#A63530]"
                                              />
                                              <span>清除该分组已存密钥</span>
                                            </label>
                                          )}
                                        </div>

                                        <div className="sm:col-span-2 min-w-0">
                                          <label className="block text-[11px] font-medium text-[#6E6259] mb-1">
                                            该分组模型列表（每行一个或逗号分隔）
                                          </label>
                                          <textarea
                                            rows={2}
                                            data-testid={`provider-key-edit-models-${g.id}`}
                                            value={keyGroupForm.modelsText}
                                            onChange={(e) =>
                                              setKeyGroupForm((f) =>
                                                f ? { ...f, modelsText: e.target.value } : f,
                                              )
                                            }
                                            placeholder="例如 claude-sonnet-4-20250514"
                                            className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                          />
                                        </div>
                                      </div>

                                      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                                        <label className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#2C2520] cursor-pointer">
                                          <input
                                            type="checkbox"
                                            data-testid={`provider-key-edit-enabled-${g.id}`}
                                            checked={keyGroupForm.enabled}
                                            onChange={(e) =>
                                              setKeyGroupForm((f) =>
                                                f ? { ...f, enabled: e.target.checked } : f,
                                              )
                                            }
                                            className="w-3.5 h-3.5 accent-[#5E836D]"
                                          />
                                          <span>启用该分组</span>
                                        </label>

                                        <div className="flex items-center gap-1.5">
                                          <button
                                            type="button"
                                            onClick={() => setKeyGroupForm(null)}
                                            className="px-2.5 py-1.5 rounded-lg bg-white border border-[#E8E0D5] text-[11px] font-medium text-[#6E6259] hover:bg-[#F5EFE6] cursor-pointer"
                                          >
                                            取消
                                          </button>
                                          <button
                                            type="submit"
                                            data-testid={`provider-key-edit-submit-${g.id}`}
                                            disabled={savingKeyGroup}
                                            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-[11px] font-medium cursor-pointer"
                                          >
                                            {savingKeyGroup ? (
                                              <Loader2 className="w-3 h-3 animate-spin" />
                                            ) : (
                                              <Save className="w-3 h-3" />
                                            )}
                                            <span>保存修改</span>
                                          </button>
                                        </div>
                                      </div>
                                    </form>
                                  )}

                                  {/* KEY GROUP PROBE CANDIDATES PANEL (NEVER AUTO-SAVES!) */}
                                  {keyProbe && (
                                    <div
                                      data-testid={`provider-key-probe-panel-${g.id}`}
                                      className="rounded-xl bg-[#FAF7F2] border border-[#DFD4C4] p-3 space-y-2.5"
                                    >
                                      <div className="flex flex-wrap items-start justify-between gap-2">
                                        <div className="space-y-1">
                                          <div className="text-xs font-semibold text-[#2C2520] flex items-center gap-1.5">
                                            <Radar className="w-3.5 h-3.5 text-[#5E836D]" />
                                            <span>
                                              分组「{g.name}」·{' '}
                                              {keyProbe.healthNote || '探测结果候选列表'}
                                            </span>
                                          </div>
                                          <p className="text-[11px] text-[#A85D16] bg-[#FEF3E6] border border-[#F3D1A7] px-2 py-0.5 rounded-lg inline-block">
                                            勾选后请点击「保存该分组模型」才会持久化；未点击保存前刷新页面不会改动数据库。
                                          </p>
                                        </div>
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setKeyProbeStates((prev) => {
                                              const next = { ...prev };
                                              delete next[g.id];
                                              return next;
                                            })
                                          }
                                          aria-label="关闭分组探测面板"
                                          className="p-1 rounded-lg text-[#8C7F74] hover:bg-[#EFE9DF] cursor-pointer"
                                        >
                                          <X className="w-3.5 h-3.5" />
                                        </button>
                                      </div>

                                      {keyProbe.error ? (
                                        <div className="flex items-start gap-2 p-2.5 rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] text-xs text-[#9E2F2A]">
                                          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                                          <span className="break-words">{keyProbe.error}</span>
                                        </div>
                                      ) : keyProbe.models.length === 0 ? (
                                        <div className="text-xs text-[#6E6259]">
                                          该分组 Key 上游未返回可用模型 ID。
                                        </div>
                                      ) : (
                                        <>
                                          <div className="flex flex-wrap items-center justify-between gap-2">
                                            <div className="relative flex-1 min-w-[160px]">
                                              <Search className="w-3.5 h-3.5 text-[#9C8F84] absolute left-2.5 top-1/2 -translate-y-1/2" />
                                              <input
                                                type="text"
                                                value={keyProbe.search}
                                                onChange={(e) =>
                                                  setKeyProbeStates((prev) => ({
                                                    ...prev,
                                                    [g.id]: {
                                                      ...prev[g.id],
                                                      search: e.target.value,
                                                    },
                                                  }))
                                                }
                                                placeholder="筛选该分组候选模型…"
                                                className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                                              />
                                            </div>
                                            <div className="flex items-center gap-2 text-xs">
                                              <button
                                                type="button"
                                                onClick={() =>
                                                  setKeyProbeSelectionBulk(
                                                    g.id,
                                                    filteredKeyProbeModels,
                                                    Boolean(keyProbe.search.trim()),
                                                  )
                                                }
                                                className="text-[#5E836D] hover:underline cursor-pointer"
                                              >
                                                全选当前 ({filteredKeyProbeModels.length})
                                              </button>
                                              <span className="text-[#D8CFC3]">|</span>
                                              <button
                                                type="button"
                                                onClick={() => setKeyProbeSelectionBulk(g.id, [])}
                                                className="text-[#6E6259] hover:underline cursor-pointer"
                                              >
                                                清空
                                              </button>
                                            </div>
                                          </div>

                                          <div className="max-h-52 overflow-y-auto grid grid-cols-1 sm:grid-cols-2 gap-1.5 pr-1">
                                            {filteredKeyProbeModels.map((modelId) => {
                                              const checked = keyProbe.selected.has(modelId);
                                              return (
                                                <label
                                                  key={modelId}
                                                  className={`flex items-center gap-2 px-2.5 py-1.5 rounded-xl border text-xs font-mono cursor-pointer transition-colors ${
                                                    checked
                                                      ? 'bg-[#FCEEE8]/70 border-[#E8BFA9] text-[#2C2520]'
                                                      : 'bg-white border-[#EAE2D7] text-[#6E6259] hover:bg-[#FAF7F2]'
                                                  }`}
                                                >
                                                  <input
                                                    type="checkbox"
                                                    checked={checked}
                                                    onChange={() =>
                                                      toggleKeyProbeCandidate(g.id, modelId)
                                                    }
                                                    className="accent-[#C86D4E] shrink-0"
                                                  />
                                                  <span className="truncate" title={modelId}>
                                                    {modelId}
                                                  </span>
                                                </label>
                                              );
                                            })}
                                          </div>

                                          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#EAE2D7]">
                                            <span className="text-xs text-[#6E6259]">
                                              已勾选{' '}
                                              <strong className="text-[#2C2520]">
                                                {keyProbe.selected.size}
                                              </strong>{' '}
                                              个模型
                                            </span>
                                            <button
                                              type="button"
                                              data-testid={`provider-key-save-models-${g.id}`}
                                              disabled={keyProbe.saving}
                                              onClick={() =>
                                                void handleSaveProbedKeyGroupModels(p, g)
                                              }
                                              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer"
                                            >
                                              {keyProbe.saving ? (
                                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                              ) : (
                                                <Check className="w-3.5 h-3.5" />
                                              )}
                                              <span>保存该分组模型</span>
                                            </button>
                                          </div>
                                        </>
                                      )}
                                    </div>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* LOWER SECTION: MODEL ROUTES (TWO CLEAR COLUMNS) */}
          <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
            <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#F2ECE3]">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span>模型分配（主力与小功能分离）</span>
                  </h2>
                  {routesDirty && (
                    <span
                      role="status"
                      data-testid="model-routes-dirty-badge"
                      className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[10px] font-medium text-[#B35B3D]"
                    >
                      有未保存变更
                    </span>
                  )}
                </div>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  主对话统一走全局唯一的 chat_main，小功能可指向便宜快速的轻量模型；支持配置主对话与小功能回退模型
                </p>
              </div>

              <button
                type="button"
                data-testid="save-model-routes"
                disabled={savingRoutes || loadingProviders}
                onClick={() => void handleSaveRoutes()}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
              >
                {savingRoutes ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>保存模型分配</span>
              </button>
            </div>

            {(() => {
              const chatMainRoute = routesMap.chat_main;
              const hasChatMainFallback = Boolean(
                chatMainRoute?.fallback_provider_id || chatMainRoute?.fallback_model_id,
              );
              const chatMainFallbackSameAsPrimary = isRouteFallbackSameAsPrimary(
                chatMainRoute,
                providerById,
              );
              const utilityRoute = routesMap.utility_default;
              const hasUtilityFallback = Boolean(
                utilityRoute?.fallback_provider_id || utilityRoute?.fallback_model_id,
              );
              const utilityFallbackSameAsPrimary = isRouteFallbackSameAsPrimary(
                utilityRoute,
                providerById,
              );

              return (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                  {/* PRIMARY COLUMN: chat_main + chat_main fallback */}
                  <div className="lg:col-span-5 space-y-4 self-start min-w-0">
                    <div
                      data-testid="route-section-chat-main"
                      className="rounded-2xl bg-[#FFFDFB] border-2 border-[#EED3C5] p-4 sm:p-5 space-y-4"
                    >
                      <div className="space-y-1.5">
                        <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#FCEEE8] text-[#B35B3D] text-[11px] font-semibold">
                          <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>全局唯一主力 · chat_main</span>
                        </div>
                        <h3 className="text-sm font-semibold text-[#2C2520]">对话主力模型</h3>
                        <p className="text-xs text-[#6E6259] leading-relaxed">
                          所有角色的当面聊天与手机对话统一使用此处指定的唯一模型（不设单角色模型覆盖），保证体验与配置简洁统一。
                        </p>
                      </div>

                      {renderRouteSelectors('chat_main', true)}
                    </div>

                    {/* Chat Main Optional Fallback Slot */}
                    <div
                      data-testid="route-fallback-chat_main"
                      className="rounded-2xl bg-[#FCF9F4] border border-[#E7D4C5] p-4 sm:p-5 space-y-3.5"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="space-y-1 min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <h3 className="text-xs sm:text-sm font-semibold text-[#2C2520] inline-flex items-center gap-1.5">
                              <RotateCcw
                                className="w-3.5 h-3.5 text-[#C86D4E] shrink-0"
                                aria-hidden="true"
                              />
                              <span>主对话回退模型（可选）</span>
                            </h3>
                            {hasChatMainFallback && (
                              <span className="px-2 py-0.5 rounded-full bg-[#FEF3E6] border border-[#F3D1A7] text-[#A85D16] text-[10px] font-medium">
                                已配置
                              </span>
                            )}
                          </div>
                          <p className="text-[11px] text-[#6E6259] leading-relaxed">
                            主模型报错重试后仍失败时，自动切换此备用模型重新生成（流式中途断流也会自动清空半截气泡重来）
                          </p>
                        </div>

                        <button
                          type="button"
                          data-testid="route-fallback-clear-chat_main"
                          aria-label="清空主对话回退模型"
                          disabled={!hasChatMainFallback || savingRoutes}
                          onClick={() => clearRouteFallback('chat_main')}
                          className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E4D8C8] text-[11px] font-medium text-[#6E6259] hover:text-[#2C2520] disabled:opacity-40 disabled:cursor-not-allowed motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                        >
                          <X className="w-3 h-3" aria-hidden="true" />
                          <span>清空</span>
                        </button>
                      </div>

                      {renderRouteSelectors('chat_main', true, 'fallback')}

                      {chatMainFallbackSameAsPrimary && (
                        <p
                          role="status"
                          className="text-[11px] text-[#A85D16] bg-[#FEF3E6] border border-[#F3D1A7] rounded-xl px-3 py-2 leading-relaxed"
                        >
                          当前回退模型与主模型指向相同端点，运行时将自动跳过回退，建议更换其他供应商、Key 分组或模型。
                        </p>
                      )}
                    </div>
                  </div>

                  {/* SECONDARY COLUMN: utility_default (+ compact fallback) + 10 sub-tasks */}
                  <div
                    data-testid="route-section-utilities"
                    className="lg:col-span-7 rounded-2xl bg-[#FCFBF8] border border-[#E8E0D5] p-4 sm:p-5 space-y-4 min-w-0"
                  >
                    <div className="space-y-3 pb-4 border-b border-[#EFE8DC]">
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div>
                          <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#ECF4EE] text-[#355A44] text-[11px] font-semibold mb-1">
                            <span>小功能便宜模型 · utility_default</span>
                          </div>
                          <h3 className="text-sm font-semibold text-[#2C2520]">默认便宜小模型</h3>
                        </div>

                        <button
                          type="button"
                          data-testid="apply-utility-default"
                          disabled={applyingUtility || savingRoutes}
                          onClick={() => void handleApplyUtilityDefault()}
                          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] disabled:opacity-50 text-white text-xs font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#456B54] cursor-pointer"
                        >
                          {applyingUtility ? (
                            <Loader2
                              className="w-3.5 h-3.5 motion-safe:animate-spin"
                              aria-hidden="true"
                            />
                          ) : (
                            <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
                          )}
                          <span>一键套用到全部文本小功能</span>
                        </button>
                      </div>

                      {renderRouteSelectors('utility_default')}

                      {/* Utility Default Optional Fallback Slot (Compact) */}
                      <div
                        data-testid="route-fallback-utility_default"
                        className="rounded-xl bg-[#F6FAF7] border border-[#DCE8E0] p-3 sm:p-3.5 space-y-2.5"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="space-y-0.5 min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <h4 className="text-xs font-semibold text-[#2C2520] inline-flex items-center gap-1.5">
                                <RotateCcw
                                  className="w-3.5 h-3.5 text-[#5E836D] shrink-0"
                                  aria-hidden="true"
                                />
                                <span>小功能回退模型（可选）</span>
                              </h4>
                              {hasUtilityFallback && (
                                <span className="px-1.5 py-0.5 rounded-full bg-[#ECF4EE] border border-[#C9E0CF] text-[#355A44] text-[10px] font-medium">
                                  已配置
                                </span>
                              )}
                            </div>
                            <p className="text-[11px] text-[#6E6259] leading-relaxed">
                              统一兜底 {TEXT_UTILITY_COUNT} 项文本小功能；向量化（Embedding）与重排（Rerank）不参与
                            </p>
                          </div>

                          <button
                            type="button"
                            data-testid="route-fallback-clear-utility_default"
                            aria-label="清空小功能回退模型"
                            disabled={!hasUtilityFallback || savingRoutes}
                            onClick={() => clearRouteFallback('utility_default')}
                            className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white hover:bg-[#EEF4F0] border border-[#D4E2D9] text-[11px] font-medium text-[#556B5E] hover:text-[#2C2520] disabled:opacity-40 disabled:cursor-not-allowed motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#456B54] cursor-pointer"
                          >
                            <X className="w-3 h-3" aria-hidden="true" />
                            <span>清空</span>
                          </button>
                        </div>

                        {renderRouteSelectors('utility_default', false, 'fallback')}

                        {utilityFallbackSameAsPrimary && (
                          <p
                            role="status"
                            className="text-[11px] text-[#A85D16] bg-[#FEF3E6] border border-[#F3D1A7] rounded-lg px-2.5 py-1.5 leading-relaxed"
                          >
                            当前回退模型与默认小模型指向相同端点，运行时将自动跳过回退，建议更换其他供应商或模型。
                          </p>
                        )}
                      </div>
                    </div>

                    {/* 10 Subtasks (total 12 model routes including chat_main & utility_default) */}
                    <div className="space-y-3">
                      <button
                        type="button"
                        aria-expanded={subtasksExpanded}
                        onClick={() => setSubtasksExpanded((v) => !v)}
                        className="w-full flex items-center justify-between text-xs font-semibold text-[#6E6259] hover:text-[#2C2520] rounded-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                      >
                        <span>{UTILITY_SUBTASKS.length} 项小功能子任务按需微调</span>
                        {subtasksExpanded ? (
                          <ChevronUp className="w-4 h-4" aria-hidden="true" />
                        ) : (
                          <ChevronDown className="w-4 h-4" aria-hidden="true" />
                        )}
                      </button>

                      {subtasksExpanded && (
                        <div className="space-y-3">
                          {UTILITY_SUBTASKS.map((task) => {
                            const testablePurpose = isTestableRoutePurpose(task.purpose)
                              ? task.purpose
                              : null;
                            const taskRoute = routesMap[task.purpose];
                            const canTestRoute = Boolean(
                              taskRoute?.provider_id?.trim() && taskRoute?.model_id?.trim(),
                            );
                            const isTestingRoute = testablePurpose
                              ? Boolean(testingRoutePurposes[testablePurpose])
                              : false;
                            const routeTestResult = testablePurpose
                              ? routeTestResults[testablePurpose]
                              : undefined;

                            return (
                              <div
                                key={task.purpose}
                                data-testid={`route-row-${task.purpose}`}
                                className="p-3 rounded-2xl bg-white border border-[#EFE8DC] space-y-2 min-w-0"
                              >
                                {testablePurpose ? (
                                  <div className="space-y-1">
                                    <div className="flex items-start sm:items-center justify-between gap-2 min-w-0">
                                      <div className="flex items-center gap-1.5 sm:gap-2 flex-wrap min-w-0">
                                        <span className="text-xs font-semibold text-[#2C2520]">
                                          {task.label}
                                        </span>
                                        <span className="px-1.5 py-0.5 rounded bg-[#F2ECE3] text-[#6E6259] text-[10px] font-mono">
                                          {task.purpose}
                                        </span>
                                        <span className="px-1.5 py-0.5 rounded bg-[#EEF1F5] text-[#4C627A] text-[10px]">
                                          专用模型
                                        </span>
                                      </div>
                                      <button
                                        type="button"
                                        data-testid={`route-test-${testablePurpose}`}
                                        disabled={
                                          !canTestRoute || isTestingRoute || loadingProviders
                                        }
                                        aria-busy={isTestingRoute || undefined}
                                        title={
                                          !canTestRoute
                                            ? '请先选择供应商与模型 ID 后再测试连通'
                                            : isTestingRoute
                                              ? '正在测试连通性…'
                                              : '使用当前所选供应商与模型测试连通性（无需先保存）'
                                        }
                                        onClick={() => void handleTestModelRoute(testablePurpose)}
                                        className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#ECF4EE] hover:bg-[#DFEDE3] border border-[#C9E0CF] text-[#355A44] text-[11px] font-medium disabled:opacity-50 disabled:cursor-not-allowed motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#456B54] cursor-pointer"
                                      >
                                        {isTestingRoute ? (
                                          <Loader2
                                            className="w-3 h-3 motion-safe:animate-spin shrink-0"
                                            aria-hidden="true"
                                          />
                                        ) : (
                                          <Radar
                                            className="w-3 h-3 shrink-0"
                                            aria-hidden="true"
                                          />
                                        )}
                                        <span>{isTestingRoute ? '测试中…' : '测试连通'}</span>
                                      </button>
                                    </div>
                                    <p className="text-[11px] text-[#6E6259] leading-relaxed">
                                      {task.desc}
                                    </p>
                                  </div>
                                ) : (
                                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                                    <div className="flex items-center gap-2 flex-wrap">
                                      <span className="text-xs font-semibold text-[#2C2520]">
                                        {task.label}
                                      </span>
                                      <span className="px-1.5 py-0.5 rounded bg-[#F2ECE3] text-[#6E6259] text-[10px] font-mono">
                                        {task.purpose}
                                      </span>
                                    </div>
                                    <span className="text-[11px] text-[#8C7F74]">{task.desc}</span>
                                  </div>
                                )}

                                {renderRouteSelectors(task.purpose)}

                                {testablePurpose && routeTestResult && (
                                  <div
                                    role="status"
                                    aria-live="polite"
                                    data-testid={`route-test-result-${testablePurpose}`}
                                    className={`rounded-xl border px-2.5 py-1.5 text-[11px] leading-relaxed min-w-0 ${
                                      routeTestResult.ok
                                        ? 'bg-[#ECF4EE] border-[#C9E0CF] text-[#2F543E]'
                                        : 'bg-[#FDF0EF] border-[#F3C4C1] text-[#9E2F2A]'
                                    }`}
                                  >
                                    <div className="flex items-start gap-1.5 min-w-0">
                                      {routeTestResult.ok ? (
                                        <Check
                                          className="w-3.5 h-3.5 text-[#355A44] shrink-0 mt-0.5"
                                          aria-hidden="true"
                                        />
                                      ) : (
                                        <AlertCircle
                                          className="w-3.5 h-3.5 text-[#A63530] shrink-0 mt-0.5"
                                          aria-hidden="true"
                                        />
                                      )}
                                      <div className="min-w-0 flex-1 space-y-0.5">
                                        <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 min-w-0">
                                          {!routeTestResult.ok &&
                                            typeof routeTestResult.status_code === 'number' &&
                                            routeTestResult.status_code > 0 && (
                                              <span className="px-1.5 py-0.5 rounded bg-[#F9DDD9] text-[#8E2520] text-[10px] font-mono font-semibold shrink-0">
                                                HTTP {routeTestResult.status_code}
                                              </span>
                                            )}
                                          <span className="font-medium tabular-nums break-words">
                                            {formatRouteTestSummary(routeTestResult)}
                                          </span>
                                          {!routeTestResult.ok &&
                                            typeof routeTestResult.latency_ms === 'number' &&
                                            Number.isFinite(routeTestResult.latency_ms) && (
                                              <span className="text-[10px] text-[#B35A56] tabular-nums shrink-0">
                                                ({Math.round(routeTestResult.latency_ms)}ms)
                                              </span>
                                            )}
                                        </div>
                                        {routeTestResult.endpoint_url && (
                                          <div
                                            className={`text-[10px] font-mono break-all ${
                                              routeTestResult.ok
                                                ? 'text-[#4E6E5B]'
                                                : 'text-[#A6534F]'
                                            }`}
                                          >
                                            {routeTestResult.endpoint_url}
                                          </div>
                                        )}
                                      </div>
                                    </div>
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              );
            })()}
          </section>
        </div>
      )}

      {/* ===================================================================== */}
      {/* TAB 2: PROFILE & SCENES                                               */}
      {/* ===================================================================== */}
      {activeTab === 'profile' && (
        <div role="tabpanel" aria-labelledby={`${settingsTabIdPrefix}-profile`} className="space-y-5">
          <form onSubmit={handleSaveProfileAndPrefs} className="space-y-5">
            {/* User Persona Card */}
            <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
              <div className="flex items-center justify-between gap-2 pb-3 border-b border-[#F2ECE3]">
                <div>
                  <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                    <User className="w-4 h-4 text-[#C86D4E]" />
                    <span>我的资料（User Persona）</span>
                  </h2>
                  <p className="text-xs text-[#6E6259] mt-0.5">
                    修改一处，所有角色下一次对话立即可见你的最新称呼与简介
                  </p>
                </div>
              </div>

              <div className="space-y-3.5">
                <div>
                  <label className="block text-xs font-medium text-[#6E6259] mb-1">我的称呼</label>
                  <input
                    type="text"
                    data-testid="user-persona-name"
                    value={userName}
                    onChange={(e) => setUserName(e.target.value)}
                    placeholder="角色如何称呼你"
                    className="w-full sm:max-w-sm px-3.5 py-2.5 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-[#6E6259] mb-1">
                    个人简介 / 角色对你的基本认知
                  </label>
                  <textarea
                    rows={4}
                    data-testid="user-persona-desc"
                    value={userDesc}
                    onChange={(e) => setUserDesc(e.target.value)}
                    placeholder="写下你的性格、作息、偏好或与小镇居民的关系背景…"
                    className="w-full px-3.5 py-2.5 rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] leading-relaxed focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                </div>

                {/* Protagonist Reference Image Block */}
                <div
                  data-testid="user-ref-card"
                  className="rounded-2xl bg-[#FAF7F2] border border-[#EAE1D3] p-3.5 sm:p-4 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
                      <ImageIcon className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                      <span>主角参考图（双人互动生图专用）</span>
                    </div>
                    <span className="text-[11px] text-[#8C7F74]">PNG / JPG / WebP · ≤10MB</span>
                  </div>

                  <input
                    ref={userRefFileInputRef}
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    data-testid="user-ref-file-input"
                    onChange={(e) => void handleUserRefFileChange(e)}
                    className="hidden"
                  />

                  <div className="flex flex-col sm:flex-row sm:items-start gap-3.5">
                    {/* Portrait Thumbnail or Warm Dashed Placeholder */}
                    <div className="w-28 h-36 shrink-0">
                      {userRefImageSrc ? (
                        <button
                          type="button"
                          data-testid="user-ref-preview-btn"
                          onClick={() => setUserRefLightboxOpen(true)}
                          aria-label="查看主角参考图大图"
                          className={`relative group w-full h-full rounded-xl overflow-hidden border border-[#E2D6C5] bg-[#F2ECE3] block cursor-zoom-in shadow-2xs ${USER_REF_FOCUS_RING_CLS}`}
                        >
                          <img
                            src={userRefImageSrc}
                            alt={`${userName.trim() || '主角'}参考图`}
                            className="w-full h-full object-cover object-top motion-safe:group-hover:scale-105 motion-safe:transition-transform duration-200"
                          />
                          <span className="absolute bottom-1.5 right-1.5 px-1.5 py-0.5 rounded-lg bg-black/60 text-white text-[10px] inline-flex items-center gap-0.5 opacity-95 sm:opacity-0 sm:group-hover:opacity-100 motion-safe:transition-opacity pointer-events-none">
                            <Eye className="w-3 h-3" aria-hidden="true" />
                            <span>大图</span>
                          </span>
                        </button>
                      ) : (
                        <div
                          data-testid="user-ref-empty-placeholder"
                          className="w-full h-full rounded-xl border-2 border-dashed border-[#DFD2C0] bg-[#FFFDFA] text-[#9C8F84] flex flex-col items-center justify-center gap-1.5 px-2 text-center"
                        >
                          <ImageIcon className="w-5 h-5 text-[#C5B6A6]" aria-hidden="true" />
                          <span className="text-[11px] font-medium leading-snug text-[#7D7066]">
                            暂无主角参考图
                          </span>
                          <span className="text-[10px] leading-tight text-[#9C8F84]">
                            上传后自动提词
                          </span>
                        </div>
                      )}
                    </div>

                    {/* Guidance Copy + Responsive Action Buttons */}
                    <div className="flex-1 min-w-0 space-y-2.5">
                      <p className="text-xs text-[#6E6259] leading-relaxed">
                        {userRefImageSrc
                          ? '已保存主角参考图，点击缩略图可查看大图；也可随时更换图片或重新提取英文外貌特征词。'
                          : '上传你的形象参考图后，系统会自动提取英文外貌特征词，帮助双人同框互动场景画稳定还原你的外观；单人照、自拍与第一人称手部视角不受影响。'}
                      </p>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          data-testid="user-ref-upload-btn"
                          disabled={profileFormBusy}
                          aria-busy={uploadingUserRef || undefined}
                          onClick={() => userRefFileInputRef.current?.click()}
                          className={`inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E2D6C5] text-xs font-semibold text-[#534A43] disabled:opacity-55 transition-colors cursor-pointer ${USER_REF_FOCUS_RING_CLS}`}
                        >
                          {uploadingUserRef ? (
                            <Loader2
                              className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E] shrink-0"
                              aria-hidden="true"
                            />
                          ) : (
                            <Upload className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                          )}
                          <span>
                            {uploadingUserRef
                              ? '上传提取中…'
                              : userRefImageSrc
                                ? '更换参考图'
                                : '上传参考图'}
                          </span>
                        </button>

                        {userRefImageSrc && (
                          <>
                            <button
                              type="button"
                              data-testid="user-ref-extract-btn"
                              disabled={profileFormBusy}
                              aria-busy={extractingUserTags || undefined}
                              onClick={() => void handleExtractUserAppearanceTags()}
                              className={`inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-[#FCEEE8] hover:bg-[#F7DFD3] border border-[#E8BFA9] text-xs font-semibold text-[#B35B3D] disabled:opacity-55 transition-colors cursor-pointer ${USER_REF_FOCUS_RING_CLS}`}
                            >
                              {extractingUserTags ? (
                                <Loader2
                                  className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0"
                                  aria-hidden="true"
                                />
                              ) : (
                                <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              )}
                              <span>{extractingUserTags ? '提取中…' : '重新提取外貌词'}</span>
                            </button>

                            <button
                              type="button"
                              data-testid="user-ref-delete-btn"
                              disabled={profileFormBusy}
                              aria-busy={deletingUserRef || undefined}
                              onClick={() => setDeleteConfirm({ kind: 'user_ref_image' })}
                              className={`inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E2D6C5] hover:border-[#F0C8C5] text-xs font-medium text-[#A63530] disabled:opacity-55 transition-colors cursor-pointer ${USER_REF_FOCUS_RING_CLS}`}
                            >
                              {deletingUserRef ? (
                                <Loader2
                                  className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0"
                                  aria-hidden="true"
                                />
                              ) : (
                                <Trash2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              )}
                              <span>{deletingUserRef ? '清除中…' : '清除参考图'}</span>
                            </button>
                          </>
                        )}
                      </div>

                      {userRefNotice && (
                        <div
                          role="status"
                          data-testid="user-ref-status-notice"
                          className={`rounded-xl border px-3 py-2 text-[11px] leading-relaxed ${
                            userRefNotice.tone === 'success'
                              ? 'border-[#CFE3D6] bg-[#EEF5F0] text-[#355A44]'
                              : 'border-[#EFE0B8] bg-[#FDF6E4] text-[#8A5A1A]'
                          }`}
                        >
                          {userRefNotice.message}
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Protagonist English Appearance Tags */}
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label
                      htmlFor={userAppearanceTagsId}
                      className="inline-flex items-center gap-1.5 text-xs font-medium text-[#6E6259]"
                    >
                      <Tag className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                      <span>主角外貌特征词（英文，可选）</span>
                    </label>
                    <span className="text-[11px] font-mono tabular-nums text-[#8C7F74]">
                      {userAppearanceTags.length} / {USER_APPEARANCE_TAGS_MAX_CHARS}
                    </span>
                  </div>
                  <p id={userAppearanceTagsHintId} className="text-[11px] text-[#8C7F74] leading-relaxed">
                    上传参考图时自动提取，也可手动微调（如{' '}
                    <span className="font-mono text-[#5C5148]">
                      1boy, short black hair, glasses, dark eyes
                    </span>
                    ），双人互动场景画自动生效
                  </p>
                  <textarea
                    id={userAppearanceTagsId}
                    name="user_appearance_tags"
                    rows={2}
                    maxLength={USER_APPEARANCE_TAGS_MAX_CHARS}
                    autoCapitalize="none"
                    autoCorrect="off"
                    spellCheck={false}
                    aria-describedby={userAppearanceTagsHintId}
                    data-testid="user-persona-appearance-tags"
                    value={userAppearanceTags}
                    onChange={(e) => setUserAppearanceTags(e.target.value)}
                    placeholder="例如：1boy, short black hair, glasses, dark eyes"
                    className="w-full px-3.5 py-2.5 rounded-2xl bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] leading-relaxed resize-y focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                </div>

                {/* Subtle Two-Track Guidance Tip */}
                <div className="flex items-start gap-2 rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] px-3 py-2 text-[11px] text-[#6E6259] leading-relaxed">
                  <Info className="w-3.5 h-3.5 text-[#8C7F74] shrink-0 mt-0.5" aria-hidden="true" />
                  <p className="min-w-0">
                    默认通过外貌特征词还原主角（零串脸、零额外消耗）；如需在 NAI 中同时传入主角原图，可在
                    <button
                      type="button"
                      data-testid="user-ref-goto-imggen-btn"
                      onClick={() => handleTabChange('image-gen')}
                      className={`inline font-semibold text-[#B35B3D] hover:text-[#96452B] underline decoration-[#D9A791] underline-offset-2 mx-0.5 rounded-xs cursor-pointer ${USER_REF_FOCUS_RING_CLS}`}
                    >
                      『生图与风格』
                    </button>
                    中开启
                  </p>
                </div>
              </div>
            </section>

            {/* Dialogue & Sleep Preferences */}
            <section className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]">
              <div className="pb-3 border-b border-[#F2ECE3]">
                <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                  <Globe2 className="w-4 h-4 text-[#5E836D]" aria-hidden="true" />
                  <span>对话与作息偏好</span>
                </h2>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                <label className="flex items-start gap-3 p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] cursor-pointer">
                  <input
                    type="checkbox"
                    data-testid="pref-aether-filter-cot"
                    checked={filterEnglishCot}
                    onChange={(e) => setFilterEnglishCot(e.target.checked)}
                    className="w-4 h-4 mt-0.5 accent-[#C86D4E] shrink-0"
                  />
                  <div className="text-xs">
                    <div className="font-semibold text-[#2C2520]">过滤英文 CoT 思维链</div>
                    <p className="text-[#6E6259] mt-0.5">
                      开启后，兼容中转/隧道模式返回的英文推理段落不进入正文气泡（仍保留在内省折叠/抓包中）
                    </p>
                  </div>
                </label>

                <div className="p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] space-y-2">
                  <label className="flex items-start gap-3 cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="pref-phone-debounce"
                      checked={phoneDebounceEnabled}
                      onChange={(e) => setPhoneDebounceEnabled(e.target.checked)}
                      className="w-4 h-4 mt-0.5 accent-[#5E836D] shrink-0"
                    />
                    <div className="text-xs">
                      <div className="font-semibold text-[#2C2520]">手机连发消息防抖</div>
                      <p className="text-[#6E6259] mt-0.5">
                        短时间内连续发送多条手机消息时合并思考，避免碎片化刷屏回复
                      </p>
                    </div>
                  </label>
                  {phoneDebounceEnabled && (
                    <div className="pl-7 flex items-center gap-2 text-xs text-[#6E6259]">
                      <span>防抖窗口：</span>
                      <input
                        type="number"
                        min={200}
                        max={10000}
                        step={200}
                        value={phoneDebounceMs}
                        onChange={(e) => setPhoneDebounceMs(Number(e.target.value) || 0)}
                        className="w-24 px-2 py-1 rounded-lg bg-white border border-[#E8E0D5] font-mono text-xs text-[#2C2520] focus:border-[#5E836D] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#4D6E5A]"
                      />
                      <span>ms</span>
                    </div>
                  )}
                </div>

                {/* Real-Schedule Sleep Gate Toggle */}
                <div className="sm:col-span-2 p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="flex items-start gap-2.5 min-w-0">
                    <div className="w-8 h-8 rounded-xl bg-[#FCEEE8] border border-[#F3D8CC] text-[#B35B3D] flex items-center justify-center shrink-0 mt-0.5">
                      <Moon className="w-4 h-4" aria-hidden="true" />
                    </div>
                    <div className="text-xs min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <label
                          htmlFor={sleepGateToggleId}
                          className="font-semibold text-[#2C2520] cursor-pointer"
                        >
                          真实作息睡眠门禁（sleep_gate_enabled）
                        </label>
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                            sleepGateEnabled
                              ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]'
                              : 'bg-white border-[#E4DACB] text-[#7C7066]'
                          }`}
                        >
                          {sleepGateEnabled ? '已开启' : '已关闭'}
                        </span>
                      </div>
                      <p
                        id={sleepGateDescId}
                        className="text-[#6E6259] mt-0.5 leading-relaxed"
                      >
                        开启后角色入睡时段不会秒回，除非发紧急词，醒来后自动收到未读汇总
                      </p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0 pl-10 sm:pl-0">
                    <input
                      id={sleepGateToggleId}
                      type="checkbox"
                      role="switch"
                      aria-checked={sleepGateEnabled}
                      aria-describedby={sleepGateDescId}
                      data-testid="settings-sleep-gate-toggle"
                      checked={sleepGateEnabled}
                      onChange={(e) => setSleepGateEnabled(e.target.checked)}
                      className="w-4 h-4 accent-[#5E836D] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                    />
                    <span
                      aria-hidden="true"
                      onClick={() => setSleepGateEnabled((prev) => !prev)}
                      className="text-xs font-medium text-[#2C2520] cursor-pointer select-none"
                    >
                      {sleepGateEnabled ? '已启用' : '未启用'}
                    </span>
                  </div>
                </div>

                <div
                  data-testid="pref-multi-char-reply-mode"
                  className="sm:col-span-2 p-3.5 sm:p-4 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] space-y-4 min-w-0"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="text-xs min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-[#2C2520] flex items-center gap-1.5">
                          <Users className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                          <span>多角色发言控制</span>
                        </span>
                        {multiCharPrefsDirty && (
                          <span
                            role="status"
                            className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[10px] font-medium text-[#B35B3D]"
                          >
                            有未保存变更
                          </span>
                        )}
                      </div>
                      <p className="text-[#6E6259] mt-0.5 leading-relaxed">
                        控制同房间或手机群聊的多角色回应顺序、回复后自然接力深度与裁决方式（接力期间可随时插话）
                      </p>
                    </div>
                  </div>

                  {/* 1. Initial multi-char reply ordering (serial / parallel) */}
                  <fieldset className="space-y-2 min-w-0">
                    <legend className="text-xs font-semibold text-[#2C2520]">
                      首轮多人回复方式
                    </legend>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      <label
                        className={`flex items-start gap-2.5 p-3 rounded-xl border motion-safe:transition-colors cursor-pointer ${
                          multiCharReplyMode === 'serial'
                            ? 'bg-white border-[#C86D4E] ring-1 ring-[#C86D4E]/15'
                            : 'bg-[#FCFBF8] border-[#E8E0D5] hover:bg-white'
                        }`}
                      >
                        <input
                          type="radio"
                          name="multi_char_reply_mode"
                          value="serial"
                          data-testid="pref-multi-char-mode-serial"
                          checked={multiCharReplyMode === 'serial'}
                          onChange={() => setMultiCharReplyMode('serial')}
                          className="w-4 h-4 mt-0.5 accent-[#C86D4E] shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                        />
                        <div className="text-xs min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold text-[#2C2520]">顺序先后接梗</span>
                            <span className="px-1.5 py-0.5 rounded-md bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-medium">
                              推荐·默认
                            </span>
                          </div>
                          <p className="text-[#6E6259] mt-0.5 leading-relaxed">
                            角色依次轮流发言，后一位能读到前一位刚落库的回复再顺势接梗/拆台
                          </p>
                        </div>
                      </label>

                      <label
                        className={`flex items-start gap-2.5 p-3 rounded-xl border motion-safe:transition-colors cursor-pointer ${
                          multiCharReplyMode === 'parallel'
                            ? 'bg-white border-[#5E836D] ring-1 ring-[#5E836D]/15'
                            : 'bg-[#FCFBF8] border-[#E8E0D5] hover:bg-white'
                        }`}
                      >
                        <input
                          type="radio"
                          name="multi_char_reply_mode"
                          value="parallel"
                          data-testid="pref-multi-char-mode-parallel"
                          checked={multiCharReplyMode === 'parallel'}
                          onChange={() => setMultiCharReplyMode('parallel')}
                          className="w-4 h-4 mt-0.5 accent-[#5E836D] shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4D6E5A]"
                        />
                        <div className="text-xs min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold text-[#2C2520]">并发同时发请求</span>
                            <span className="px-1.5 py-0.5 rounded-md bg-[#ECF4EE] text-[#355A44] text-[10px] font-medium">
                              更快响应
                            </span>
                          </div>
                          <p className="text-[#6E6259] mt-0.5 leading-relaxed">
                            多位角色同时并发请求上游并独立逐字流式输出，响应更快、不互相等待
                          </p>
                        </div>
                      </label>
                    </div>
                  </fieldset>

                  {/* 2. Multi-turn relay controls (max bot chain / banter / followup judge mode) */}
                  <div className="border-t border-[#E9DFD1] pt-3.5 space-y-3.5">
                    {/* 2a. Max Bot Chain Depth */}
                    <div
                      role="group"
                      aria-labelledby={maxBotChainLabelId}
                      aria-describedby={maxBotChainDescId}
                      data-testid="air-max-bot-chain-group"
                      className="space-y-2 min-w-0"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span
                          id={maxBotChainLabelId}
                          className="text-xs font-semibold text-[#2C2520]"
                        >
                          多人互动深度（最大接力跳数）
                        </span>
                        <span className="px-2 py-0.5 rounded-full bg-white border border-[#E4DACB] text-[10px] font-medium text-[#6E6259]">
                          当前：{activeAirMaxBotChainOption.shortLabel}
                        </span>
                      </div>
                      <p
                        id={maxBotChainDescId}
                        className="text-[11px] text-[#6E6259] leading-relaxed"
                      >
                        首位角色回复后，同场同伴最多顺着话头再接力的轮次上限；达到上限后 0ms 直接结束
                      </p>
                      <div
                        className={`grid grid-cols-2 ${
                          airMaxBotChainOptions.length > 4 ? 'sm:grid-cols-5' : 'sm:grid-cols-4'
                        } gap-2`}
                      >
                        {airMaxBotChainOptions.map((opt) => {
                          const selected = airMaxBotChain === opt.value;
                          return (
                            <button
                              key={opt.value}
                              type="button"
                              data-testid={`air-max-bot-chain-${opt.value}`}
                              aria-pressed={selected}
                              disabled={profileFormBusy}
                              onClick={() => setAirMaxBotChain(opt.value)}
                              className={`min-h-[44px] min-w-0 px-2.5 py-2 rounded-xl border text-left sm:text-center flex flex-col justify-center gap-0.5 motion-safe:transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] ${
                                selected
                                  ? 'bg-white border-[#C86D4E] text-[#B35B3D] ring-1 ring-[#C86D4E]/15 shadow-2xs'
                                  : 'bg-[#FCFBF8] border-[#E8E0D5] text-[#534A43] hover:bg-white hover:border-[#D9C7B4]'
                              }`}
                            >
                              <span className="text-xs font-semibold leading-snug break-words">
                                {opt.label}
                              </span>
                              <span
                                className={`text-[10px] leading-tight ${
                                  selected ? 'text-[#9E5238]' : 'text-[#8C7F74]'
                                }`}
                              >
                                {opt.hint}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {/* 2b. Allow Peer Banter Toggle */}
                    <label
                      htmlFor={allowBanterToggleId}
                      className={`min-h-[44px] p-3 rounded-xl bg-[#FCFBF8] border border-[#E8E0D5] flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 motion-safe:transition-colors select-none ${
                        profileFormBusy
                          ? 'opacity-60 cursor-not-allowed'
                          : 'cursor-pointer hover:bg-white hover:border-[#D9C7B4]'
                      } ${!profileFormBusy && airMaxBotChain === 0 ? 'opacity-75' : ''}`}
                    >
                      <span className="block text-xs min-w-0 space-y-0.5">
                        <span className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-[#2C2520]">
                            允许同伴互相回嘴（拌嘴）
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                              airAllowBanter
                                ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]'
                                : 'bg-white border-[#E4DACB] text-[#7C7066]'
                            }`}
                          >
                            {airAllowBanter ? '已开启' : '已关闭'}
                          </span>
                        </span>
                        <span
                          id={allowBanterDescId}
                          className="block text-[11px] text-[#6E6259] leading-relaxed"
                        >
                          开启后支持你一言我一语回嘴（单人每轮最多 2 次，严禁连发）
                          {airMaxBotChain === 0 && ' · 互动深度为 0 时暂不触发'}
                        </span>
                      </span>
                      <span className="inline-flex items-center gap-2 min-h-[36px] px-2 -mr-1 rounded-lg shrink-0 self-end sm:self-center">
                        <input
                          id={allowBanterToggleId}
                          type="checkbox"
                          role="switch"
                          aria-checked={airAllowBanter}
                          aria-describedby={allowBanterDescId}
                          data-testid="air-allow-banter-toggle"
                          checked={airAllowBanter}
                          disabled={profileFormBusy}
                          onChange={(e) => setAirAllowBanter(e.target.checked)}
                          className="w-4 h-4 rounded accent-[#5E836D] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                        />
                        <span
                          aria-hidden="true"
                          className="text-xs font-medium text-[#2C2520] select-none"
                        >
                          {airAllowBanter ? '允许' : '关闭'}
                        </span>
                      </span>
                    </label>

                    {/* 2c. Followup Judge Mode */}
                    <fieldset
                      data-testid="air-followup-mode-group"
                      disabled={profileFormBusy}
                      className={`space-y-2 min-w-0 motion-safe:transition-opacity ${
                        profileFormBusy
                          ? 'opacity-60'
                          : airMaxBotChain === 0
                            ? 'opacity-75'
                            : ''
                      }`}
                    >
                      <legend className="text-xs font-semibold text-[#2C2520]">
                        接力裁决模式
                      </legend>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                        <label
                          className={`flex items-start gap-2.5 p-3 rounded-xl border motion-safe:transition-colors ${
                            profileFormBusy ? 'cursor-not-allowed' : 'cursor-pointer'
                          } ${
                            airFollowupMode === 'judge'
                              ? 'bg-white border-[#C86D4E] ring-1 ring-[#C86D4E]/15'
                              : profileFormBusy
                                ? 'bg-[#FCFBF8] border-[#E8E0D5]'
                                : 'bg-[#FCFBF8] border-[#E8E0D5] hover:bg-white'
                          }`}
                        >
                          <input
                            type="radio"
                            name="air_followup_mode"
                            value="judge"
                            data-testid="air-followup-mode-judge"
                            checked={airFollowupMode === 'judge'}
                            disabled={profileFormBusy}
                            onChange={() => setAirFollowupMode('judge')}
                            className="w-4 h-4 mt-0.5 accent-[#C86D4E] shrink-0 disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                          />
                          <div className="text-xs min-w-0">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-semibold text-[#2C2520]">
                                智能小模型裁判（推荐）
                              </span>
                              <span className="px-1.5 py-0.5 rounded-md bg-[#FCEEE8] text-[#B35B3D] text-[10px] font-medium font-mono">
                                air_judge_b
                              </span>
                            </div>
                            <p className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed">
                              复用 air_judge_b 看懂语境与暗梗，判断同伴是否自然接话/回嘴或收麦交还给你
                            </p>
                          </div>
                        </label>

                        <label
                          className={`flex items-start gap-2.5 p-3 rounded-xl border motion-safe:transition-colors ${
                            profileFormBusy ? 'cursor-not-allowed' : 'cursor-pointer'
                          } ${
                            airFollowupMode === 'rule'
                              ? 'bg-white border-[#5E836D] ring-1 ring-[#5E836D]/15'
                              : profileFormBusy
                                ? 'bg-[#FCFBF8] border-[#E8E0D5]'
                                : 'bg-[#FCFBF8] border-[#E8E0D5] hover:bg-white'
                          }`}
                        >
                          <input
                            type="radio"
                            name="air_followup_mode"
                            value="rule"
                            data-testid="air-followup-mode-rule"
                            checked={airFollowupMode === 'rule'}
                            disabled={profileFormBusy}
                            onChange={() => setAirFollowupMode('rule')}
                            className="w-4 h-4 mt-0.5 accent-[#5E836D] shrink-0 disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4D6E5A]"
                          />
                          <div className="text-xs min-w-0">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-semibold text-[#2C2520]">
                                纯规则极速 (0ms)
                              </span>
                              <span className="px-1.5 py-0.5 rounded-md bg-[#ECF4EE] text-[#355A44] text-[10px] font-medium">
                                零额外模型
                              </span>
                            </div>
                            <p className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed">
                              不调额外模型，按正文点名与发言顺位 0ms 触发接力，节省开销
                            </p>
                          </div>
                        </label>
                      </div>
                    </fieldset>
                  </div>
                </div>
              </div>

              <div className="flex justify-end pt-2">
                <button
                  type="submit"
                  data-testid="save-profile-prefs"
                  disabled={profileFormBusy}
                  aria-busy={savingProfile || undefined}
                  className="inline-flex items-center gap-1.5 px-5 py-2.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                >
                  {savingProfile ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <Save className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>保存我的资料与偏好</span>
                </button>
              </div>
            </section>
          </form>

          {/* Town Calendar: Birthdays & Important Dates (important_dates) */}
          <section
            data-testid="settings-important-dates-card"
            className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
          >
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-[#F2ECE3]">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                    <Calendar className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span>小镇日历：生日与重要纪念日</span>
                  </h2>
                  <span className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] font-mono text-[#6E6259]">
                    {importantDates.length} / {MAX_IMPORTANT_DATES}
                  </span>
                  {importantDatesDirty && (
                    <span className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[11px] font-medium text-[#B35B3D]">
                      有未保存变更
                    </span>
                  )}
                </div>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  支持公历与农历纪念日，保存后首页「潮汐晨报」、角色日程与日记会立即自动感知
                </p>
              </div>

              <button
                type="button"
                data-testid="settings-important-dates-save-btn"
                disabled={savingImportantDates}
                onClick={() => void handleSaveImportantDates()}
                className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium shrink-0 transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
              >
                {savingImportantDates ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>保存纪念日</span>
              </button>
            </div>

            {/* Add New Important Date Controls */}
            <div className="rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] p-4 space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-12 gap-3">
                <div className="sm:col-span-5 min-w-0">
                  <label
                    htmlFor={newDateTitleId}
                    className="block text-xs font-medium text-[#6E6259] mb-1"
                  >
                    标题 <span aria-hidden="true">*</span>
                  </label>
                  <input
                    id={newDateTitleId}
                    type="text"
                    maxLength={64}
                    data-testid="settings-important-date-title"
                    value={newDateTitle}
                    aria-invalid={newDateError ? 'true' : undefined}
                    onChange={(e) => {
                      setNewDateTitle(e.target.value);
                      if (newDateError) setNewDateError(null);
                    }}
                    placeholder="例如：我的生日 / 初遇纪念日"
                    className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                </div>

                <fieldset className="sm:col-span-3 min-w-0">
                  <legend className="block text-xs font-medium text-[#6E6259] mb-1">
                    历法
                  </legend>
                  <div className="grid grid-cols-2 gap-1.5">
                    <label
                      className={`flex items-center justify-center gap-1.5 px-2.5 py-2 rounded-xl border text-xs font-medium cursor-pointer transition-colors ${
                        !newDateIsLunar
                          ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#B35B3D]'
                          : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B3]'
                      }`}
                    >
                      <input
                        type="radio"
                        name="new_important_date_calendar"
                        data-testid="settings-important-date-calendar-solar"
                        checked={!newDateIsLunar}
                        onChange={() => {
                          setNewDateIsLunar(false);
                          const maxD = getMaxDayForCalendar(newDateMonth, false);
                          if (newDateDay > maxD) setNewDateDay(maxD);
                        }}
                        className="accent-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                      />
                      <span>公历</span>
                    </label>
                    <label
                      className={`flex items-center justify-center gap-1.5 px-2.5 py-2 rounded-xl border text-xs font-medium cursor-pointer transition-colors ${
                        newDateIsLunar
                          ? 'bg-[#ECF4EE] border-[#5E836D] text-[#355A44]'
                          : 'bg-white border-[#E8E0D5] text-[#6E6259] hover:border-[#D4C5B3]'
                      }`}
                    >
                      <input
                        type="radio"
                        name="new_important_date_calendar"
                        data-testid="settings-important-date-calendar-lunar"
                        checked={newDateIsLunar}
                        onChange={() => {
                          setNewDateIsLunar(true);
                          const maxD = getMaxDayForCalendar(newDateMonth, true);
                          if (newDateDay > maxD) setNewDateDay(maxD);
                        }}
                        className="accent-[#5E836D] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4D6E5A]"
                      />
                      <span>农历</span>
                    </label>
                  </div>
                </fieldset>

                <div className="sm:col-span-2 min-w-0">
                  <label
                    htmlFor={newDateMonthId}
                    className="block text-xs font-medium text-[#6E6259] mb-1"
                  >
                    月份
                  </label>
                  <select
                    id={newDateMonthId}
                    data-testid="settings-important-date-month"
                    value={newDateMonth}
                    onChange={(e) => {
                      const nextMonth = Number(e.target.value) || 1;
                      setNewDateMonth(nextMonth);
                      const maxD = getMaxDayForCalendar(nextMonth, newDateIsLunar);
                      if (newDateDay > maxD) setNewDateDay(maxD);
                    }}
                    className="w-full px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  >
                    {Array.from({ length: 12 }, (_, idx) => {
                      const m = idx + 1;
                      return (
                        <option key={m} value={m}>
                          {newDateIsLunar ? `${m} 月（${LUNAR_MONTH_LABELS[idx]}）` : `${m} 月`}
                        </option>
                      );
                    })}
                  </select>
                </div>

                <div className="sm:col-span-2 min-w-0">
                  <label
                    htmlFor={newDateDayId}
                    className="block text-xs font-medium text-[#6E6259] mb-1"
                  >
                    日期
                  </label>
                  <select
                    id={newDateDayId}
                    data-testid="settings-important-date-day"
                    value={newDateDay}
                    onChange={(e) => setNewDateDay(Number(e.target.value) || 1)}
                    className="w-full px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  >
                    {Array.from(
                      { length: getMaxDayForCalendar(newDateMonth, newDateIsLunar) },
                      (_, idx) => {
                        const d = idx + 1;
                        return (
                          <option key={d} value={d}>
                            {d} 日
                          </option>
                        );
                      },
                    )}
                  </select>
                </div>

                <div className="sm:col-span-9 min-w-0">
                  <label
                    htmlFor={newDateNoteId}
                    className="block text-xs font-medium text-[#6E6259] mb-1"
                  >
                    备注（可选，最多 200 字）
                  </label>
                  <input
                    id={newDateNoteId}
                    type="text"
                    maxLength={200}
                    data-testid="settings-important-date-note"
                    value={newDateNote}
                    onChange={(e) => setNewDateNote(e.target.value)}
                    placeholder="例如：一起去海边看晚霞、准备草莓蛋糕…"
                    className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                </div>

                <div className="sm:col-span-3 flex items-end">
                  <button
                    type="button"
                    data-testid="settings-important-date-add-btn"
                    onClick={handleAddImportantDate}
                    className="w-full inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] text-white text-xs font-medium transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4D6E5A]"
                  >
                    <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>添加纪念日</span>
                  </button>
                </div>
              </div>

              {newDateError && (
                <p
                  role="alert"
                  className="flex items-center gap-1.5 text-xs text-[#A63530]"
                >
                  <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{newDateError}</span>
                </p>
              )}
            </div>

            {/* Saved / Draft Important Dates List */}
            {importantDates.length === 0 ? (
              <div className="rounded-2xl bg-[#FAF7F2]/70 border border-dashed border-[#DFD5C7] p-5 text-center text-xs text-[#7C7066]">
                还没有添加生日或纪念日。添加并点击「保存纪念日」后，首页潮汐晨报、角色日程与日记都会自动惦记这些日子。
              </div>
            ) : (
              <ul className="space-y-2">
                {importantDates.map((item, idx) => (
                  <li
                    key={item.id ?? `${item.title}-${item.month}-${item.day}-${idx}`}
                    data-testid={`settings-important-date-item-${idx}`}
                    className="rounded-2xl bg-[#FCFBF8] border border-[#EAE2D7] px-3.5 py-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                            item.is_lunar
                              ? 'bg-[#ECF4EE] border-[#CFE3D6] text-[#355A44]'
                              : 'bg-[#FCEEE8] border-[#F2D9CC] text-[#B35B3D]'
                          }`}
                        >
                          {item.is_lunar ? '农历' : '公历'}
                        </span>
                        <span className="text-xs font-semibold text-[#2C2520] break-words">
                          {item.title}
                        </span>
                        <span className="text-[11px] font-mono text-[#6E6259]">
                          {formatImportantDateLabel(item)}
                        </span>
                      </div>
                      {item.note && (
                        <p className="text-[11px] text-[#7C7066] break-words leading-relaxed">
                          {item.note}
                        </p>
                      )}
                    </div>

                    <button
                      type="button"
                      data-testid={`settings-important-date-delete-${idx}`}
                      aria-label={`删除纪念日「${item.title}」`}
                      onClick={() => handleRemoveImportantDate(idx)}
                      className="inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] hover:border-[#F3C4C1] text-[11px] font-medium text-[#A63530] shrink-0 self-end sm:self-center transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                    >
                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>删除</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>

          {/* One-Click Jump Card to Unified "World & Map" Tab */}
          <section
            data-testid="profile-world-redirect-card"
            className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 shadow-[0_2px_14px_rgba(44,37,32,0.04)] flex flex-col sm:flex-row sm:items-center justify-between gap-4"
          >
            <div className="flex items-start gap-3 min-w-0">
              <div className="w-10 h-10 rounded-2xl bg-[#EEF5F0] border border-[#CFE3D6] text-[#355A44] flex items-center justify-center shrink-0">
                <MapPin className="w-5 h-5" aria-hidden="true" />
              </div>
              <div className="min-w-0 space-y-0.5">
                <h2 className="text-sm sm:text-base font-semibold text-[#2C2520]">
                  世界观设定与小镇地图
                </h2>
                <p className="text-xs text-[#6E6259] leading-relaxed">
                  世界观设定与小镇地图已统一升级至『世界与地图』标签页，支持多世界切换、主题皮肤、坐标拖拽、房间描述与 AI 生图。
                </p>
              </div>
            </div>

            <button
              type="button"
              data-testid="profile-goto-world-tab-btn"
              onClick={() => handleTabChange('world')}
              className="min-h-[44px] inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] text-white text-xs font-semibold shrink-0 motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#456B54]"
            >
              <span>前往管理</span>
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </section>
        </div>
      )}

      {/* ===================================================================== */}
      {/* TAB 3: VOICE (TTS) & PROACTIVE PUSH                                   */}
      {/* ===================================================================== */}
      {activeTab === 'voice-proactive' && (
        <div role="tabpanel" aria-labelledby={`${settingsTabIdPrefix}-voice-proactive`}>
          <Suspense fallback={<SettingsPanelFallback label="正在加载语音与主动推送设置…" />}>
            <TtsProactiveSettingsPanel />
          </Suspense>
        </div>
      )}

      {/* ===================================================================== */}
      {/* TAB 4: IMAGE GENERATION ENGINE                                        */}
      {/* ===================================================================== */}
      {activeTab === 'image-gen' && (
        <div role="tabpanel" aria-labelledby={`${settingsTabIdPrefix}-image-gen`}>
          <Suspense fallback={<SettingsPanelFallback label="正在加载生图引擎配置…" />}>
            <ImageGenSettingsPanel characters={characters} />
          </Suspense>
        </div>
      )}

      {/* ===================================================================== */}
      {/* TAB 5: WORLD & MAP WORKSPACE                                          */}
      {/* ===================================================================== */}
      {activeTab === 'world' && (
        <div role="tabpanel" aria-labelledby={`${settingsTabIdPrefix}-world`}>
          <Suspense fallback={<SettingsPanelFallback label="正在加载世界与地图工作台…" />}>
            <WorldSettingsPanel
              autoOpenWizard={autoOpenWorldWizard}
              onAutoOpenWizardConsumed={() => setAutoOpenWorldWizard(false)}
              onGoToImageGenTab={() => handleTabChange('image-gen')}
            />
          </Suspense>
        </div>
      )}

      <ConfirmDialog
        open={deleteConfirm !== null}
        title={
          deleteConfirm?.kind === 'provider'
            ? `删除供应商「${deleteConfirm.provider.name}」`
            : deleteConfirm?.kind === 'key_group'
              ? `删除 Key 分组「${deleteConfirm.group.name}」`
              : deleteConfirm?.kind === 'user_ref_image'
                ? '清除主角参考图'
                : '确认删除'
        }
        description={
          deleteConfirm?.kind === 'provider'
            ? `确定删除供应商「${deleteConfirm.provider.name}」吗？引用它的模型路由需要重新选择。`
            : deleteConfirm?.kind === 'key_group'
              ? (deleteConfirm.provider.key_groups?.length ?? 0) <= 1
                ? `确定删除供应商「${deleteConfirm.provider.name}」的最后一个 Key 分组「${deleteConfirm.group.name}」吗？删除后该供应商将无可用分组密钥，引用该分组的模型路由也会解绑。`
                : `确定删除供应商「${deleteConfirm.provider.name}」下的 Key 分组「${deleteConfirm.group.name}」吗？引用该分组的模型路由会自动解绑为默认分组。`
              : deleteConfirm?.kind === 'user_ref_image'
                ? '确定清除当前主角参考图吗？已提取或手动填写的主角外貌特征词会保留，随时可重新上传。'
                : ''
        }
        confirmLabel={deleteConfirm?.kind === 'user_ref_image' ? '确认清除' : '确认删除'}
        cancelLabel="取消"
        danger
        busy={
          deletingProviderId !== null ||
          deletingKeyGroupId !== null ||
          (deleteConfirm?.kind === 'user_ref_image' && profileFormBusy)
        }
        testId={
          deleteConfirm?.kind === 'user_ref_image'
            ? 'user-ref-confirm-dialog'
            : 'provider-confirm-dialog'
        }
        cancelTestId={
          deleteConfirm?.kind === 'user_ref_image'
            ? 'user-ref-confirm-cancel-btn'
            : 'provider-confirm-cancel-btn'
        }
        confirmTestId={
          deleteConfirm?.kind === 'user_ref_image'
            ? 'user-ref-confirm-ok-btn'
            : 'provider-confirm-ok-btn'
        }
        onCancel={() => setDeleteConfirm(null)}
        onConfirm={() => {
          const pending = deleteConfirm;
          setDeleteConfirm(null);
          if (!pending) return;
          if (pending.kind === 'provider') {
            void executeDeleteProvider(pending.provider);
          } else if (pending.kind === 'key_group') {
            void executeDeleteKeyGroup(pending.provider, pending.group);
          } else {
            void executeDeleteUserRefImage();
          }
        }}
      />

      <ImageLightbox
        src={userRefLightboxOpen ? userRefImageSrc : null}
        alt={`${userName.trim() || '主角'}参考图`}
        caption={
          userAppearanceTags.trim()
            ? `${userName.trim() || '主角'}参考图 · ${userAppearanceTags.trim()}`
            : `${userName.trim() || '主角'}参考图`
        }
        onClose={() => setUserRefLightboxOpen(false)}
      />
    </div>
  );
}
