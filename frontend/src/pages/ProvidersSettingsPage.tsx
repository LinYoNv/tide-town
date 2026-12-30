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
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import {
  SlidersHorizontal,
  Server,
  User,
  Users,
  Plus,
  Zap,
  Edit3,
  Trash2,
  Save,
  KeyRound,
  X,
  Loader2,
  Sparkles,
  Globe2,
  MapPin,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  AlertCircle,
  ShieldAlert,
  ShieldCheck,
  Wand2,
  Volume2,
  Image as ImageIcon,
  Calendar,
  Moon,
  Eye,
  EyeOff,
  Upload,
  Tag,
  Info,
  RotateCcw,
  ArrowRight,
  Tv,
  MessageSquare,
  Clock,
  Database,
  HardDrive,
  LogOut,
  Monitor,
  RefreshCw,
  Smartphone,
  Check,
  PlugZap,
} from 'lucide-react';
import {
  api,
  buildApiUrl,
  DEFAULT_CONTEXT_MAX_INPUT_TOKENS,
  DEFAULT_PHONE_DEBOUNCE_MS,
  validateContextMaxInputTokensInput,
} from '../lib/api';
import { APP_WEB_VERSION, formatAppVersion } from '../lib/appVersion';
import {
  CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH,
  CHAT_ASSIST_PROMPT_PRESETS,
  DEFAULT_CHAT_ASSIST_PRESET,
  getChatAssistPresetMeta,
  normalizeChatAssistPreset,
} from '../lib/chatAssistPresets';
import { normalizeAirRelayConfig } from '../lib/chatStreamMerge';
import { getWorldThemeMeta } from '../lib/worldThemes';
import type {
  AirFollowupMode,
  AuthSessionItem,
  ChatAssistPromptPreset,
  HolidayOverrideValue,
  ImportantDateItem,
  ModelPurpose,
  ModelRoute,
  ModelRouteTestPayload,
  ModelRouteTestPurpose,
  ModelRouteTestResult,
  MultiCharReplyMode,
  Provider,
  ProviderKeyGroup,
  ProviderKeyGroupCreatePayload,
  ProviderKeyGroupUpdatePayload,
  ProviderProtocol,
  ProviderUpsertPayload,
  StorageStatusResponse,
  SystemConfig,
  TimeOfDay,
  UserPersona,
} from '../lib/types';
import { useAppStore } from '../stores/appStore';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { ImageLightbox } from '../components/ImageLightbox';
import { ModelCombobox, type ModelComboboxGroup } from '../components/ModelCombobox';
import { ProviderModelList } from '../components/settings/ProviderModelList';
import {
  DECISION_CAPABILITY_SCOPE_LABEL,
  DECISION_PURPOSES,
  PROTOCOL_CATEGORY_GROUPS,
  extractModelTestWarning,
  formatModelTestFailureDiagnostic,
  formatProtocolBadge,
  formatRouteTestSuccessBadge,
  getDecisionProtocolEndpointHint,
  getProtocolOption,
  getProviderDecisionModels,
  hasAnyDecisionModelSource,
  inferDecisionProtocolForModel,
  isDecisionProtocol,
  isProviderModelCompatibleWithPurpose,
  parseModelIds,
  partitionProvidersForPurpose,
  redactDiagnosticText,
  resolveDecisionReadiness,
  resolveSingleOwnerWriteTarget,
  type ModelCapability,
} from '../lib/providerProtocolHelpers';
import {
  DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S,
  MAX_FIRST_TOKEN_TIMEOUT_S,
  applyFirstTokenTimeoutToParams,
  isFirstTokenTimeoutDirty,
  readFirstTokenTimeoutInput,
  validateFirstTokenTimeoutInput,
} from '../lib/routeTimeoutConfig';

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
const TvSettingsPanel = lazy(() =>
  import('../components/settings/TvSettingsPanel').then((m) => ({
    default: m.TvSettingsPanel,
  })),
);
const QqBridgeSettingsPanel = lazy(() =>
  import('../components/settings/QqBridgeSettingsPanel').then((m) => ({
    default: m.QqBridgeSettingsPanel,
  })),
);

type RouteSlotTarget = 'primary' | 'fallback';

const FALLBACK_DISALLOWED_PURPOSES = new Set<ModelPurpose>(['embedding', 'rerank']);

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

function normalizeModelRouteEntry(item: ModelRoute): ModelRoute {
  return {
    purpose: item.purpose,
    provider_id: item.provider_id ?? null,
    provider_key_id: item.provider_key_id ?? null,
    provider_key_name: item.provider_key_name ?? null,
    model_id: item.model_id ?? null,
    fallback_provider_id: item.fallback_provider_id ?? null,
    fallback_provider_key_id: item.fallback_provider_key_id ?? null,
    fallback_model_id: item.fallback_model_id ?? null,
    fallback_provider_name: item.fallback_provider_name ?? null,
    fallback_provider_key_label: item.fallback_provider_key_label ?? null,
    ...(item.effective_decision_protocol !== undefined
      ? { effective_decision_protocol: item.effective_decision_protocol }
      : {}),
    ...(item.resolved_from_purpose !== undefined
      ? { resolved_from_purpose: item.resolved_from_purpose }
      : {}),
    ...(item.inherited !== undefined ? { inherited: item.inherited } : {}),
    params: item.params ?? {},
    updated_at: item.updated_at,
  };
}

function normalizeRouteParamsForDirtyCheck(
  purpose: ModelPurpose,
  params: Record<string, unknown> | undefined,
): Record<string, unknown> {
  const raw = params ?? {};
  const keys = Object.keys(raw)
    .filter((k) => !(purpose === 'chat_main' && k === 'first_token_timeout_s'))
    .sort();
  const normalized: Record<string, unknown> = {};
  for (const k of keys) {
    normalized[k] = raw[k];
  }
  return normalized;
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
    normalizeRouteParamsForDirtyCheck(route.purpose, route.params),
  ]);
}

interface IncompatibleDecisionModelIssue {
  provider: Provider;
  modelId: string;
}

interface RouteBindingIssues {
  primaryMissingProviderId: string | null;
  primaryIncompatibleProvider: Provider | null;
  primaryIncompatibleDecisionModel: IncompatibleDecisionModelIssue | null;
  fallbackMissingProviderId: string | null;
  fallbackIncompatibleProvider: Provider | null;
  fallbackIncompatibleDecisionModel: IncompatibleDecisionModelIssue | null;
  fallbackIncomplete: boolean;
  fallbackDisallowedWithData: boolean;
  hasPrimaryIssue: boolean;
  hasFallbackIssue: boolean;
  hasHiddenFallbackIssue: boolean;
  hasAnyIssue: boolean;
}

interface RouteSubmissionSnapshot {
  purposes: readonly ModelPurpose[];
  seqByPurpose: Map<ModelPurpose, number>;
  serializedByPurpose: Map<ModelPurpose, string>;
  includesChatMainTimeout: boolean;
  chatMainTimeoutSeq: number;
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

type HolidayDayType = 'workday' | 'holiday' | 'weekend';

interface HolidayOverrideRow {
  date: string;
  dayType: HolidayDayType;
  name: string;
}

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const MAX_HOLIDAY_OVERRIDES = 200;

function normalizeHolidayDayType(raw: unknown): HolidayDayType | null {
  if (typeof raw !== 'string') return null;
  const k = raw.trim().toLowerCase();
  if (k === 'workday' || k === 'holiday' || k === 'weekend') return k;
  return null;
}

function parseHolidayOverridesToRows(
  raw: Record<string, HolidayOverrideValue> | undefined | null,
): HolidayOverrideRow[] {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return [];
  const map = new Map<string, HolidayOverrideRow>();
  for (const [key, val] of Object.entries(raw)) {
    if (key === 'holidays' && Array.isArray(val)) {
      for (const d of val) {
        if (typeof d === 'string' && ISO_DATE_RE.test(d.trim())) {
          const clean = d.trim();
          map.set(clean, { date: clean, dayType: 'holiday', name: '' });
        }
      }
      continue;
    }
    if (key === 'workdays' && Array.isArray(val)) {
      for (const d of val) {
        if (typeof d === 'string' && ISO_DATE_RE.test(d.trim())) {
          const clean = d.trim();
          map.set(clean, { date: clean, dayType: 'workday', name: '' });
        }
      }
      continue;
    }
    if (!ISO_DATE_RE.test(key.trim())) continue;
    const cleanDate = key.trim();
    if (typeof val === 'string') {
      const dt = normalizeHolidayDayType(val);
      if (dt) map.set(cleanDate, { date: cleanDate, dayType: dt, name: '' });
    } else if (val && typeof val === 'object' && !Array.isArray(val)) {
      const dt = normalizeHolidayDayType(val.day_type);
      if (dt) {
        map.set(cleanDate, {
          date: cleanDate,
          dayType: dt,
          name: typeof val.name === 'string' ? val.name : '',
        });
      }
    }
  }
  return Array.from(map.values()).toSorted((a, b) => a.date.localeCompare(b.date));
}

function serializeHolidayOverrideRows(
  rows: HolidayOverrideRow[],
): Record<string, HolidayOverrideValue> {
  const out: Record<string, HolidayOverrideValue> = {};
  for (const row of rows) {
    if (!ISO_DATE_RE.test(row.date)) continue;
    out[row.date] = row.name.trim()
      ? { day_type: row.dayType, name: row.name }
      : row.dayType;
  }
  return out;
}

function formatStorageBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatSessionTimestamp(iso: string | null | undefined): string {
  if (!iso) return '—';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  });
}

const STORAGE_DIR_LABELS: Record<string, string> = {
  'user-assets': '用户参考图 (user-assets)',
  'chat-uploads': '聊天上传图 (chat-uploads)',
  'generated-images': 'AI 生图画廊 (generated-images)',
  'map-assets': '地图与房间底图 (map-assets)',
  'character-assets': '角色立绘与头像 (character-assets)',
  'wardrobe-assets': '衣橱穿搭图 (wardrobe-assets)',
  'tts-cache': '语音缓存 (tts-cache)',
};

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
        <Loader2 className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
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

type SettingsTab =
  | 'providers'
  | 'profile'
  | 'voice-proactive'
  | 'image-gen'
  | 'world'
  | 'tv'
  | 'qq-bridge';

function parseSettingsTab(raw: string | null): SettingsTab | null {
  if (
    raw === 'profile' ||
    raw === 'providers' ||
    raw === 'voice-proactive' ||
    raw === 'image-gen' ||
    raw === 'world' ||
    raw === 'tv' ||
    raw === 'qq-bridge'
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
  if (raw === 'qq' || raw === 'qq_bridge' || raw === 'qqbridge') {
    return 'qq-bridge';
  }
  return null;
}

const AIR_JUDGE_OVERRIDE_SUBTASKS: Array<{
  purpose: 'air_judge_a' | 'air_judge_b';
  label: string;
  desc: string;
}> = [
  {
    purpose: 'air_judge_a',
    label: '读空气裁判 A · 初始选人',
    desc: '留空自动继承默认决策模型；仅需为群聊初始发言选人单独指定模型时填写',
  },
  {
    purpose: 'air_judge_b',
    label: '读空气裁判 B · 接力协调',
    desc: '留空自动继承默认决策模型；仅需为回复后接力与插话协调单独指定模型时填写',
  },
];

const UTILITY_SUBTASKS: Array<{
  purpose: ModelPurpose;
  label: string;
  desc: string;
  isTextUtility: boolean;
  taskKind: 'text' | 'decision' | 'retrieval';
}> = [
  { purpose: 'schedule_planner', label: '日程规划师', desc: 'M2 每日 24 小时作息生成', isTextUtility: true, taskKind: 'text' },
  { purpose: 'schedule_revisor', label: '日程动态改写', desc: 'M2 根据聊天约定实时修改日程；同时负责衣柜/赠衣识图，建议配置支持视觉图片输入的模型（不支持时自动回退主力对话模型）', isTextUtility: true, taskKind: 'text' },
  { purpose: 'memory_summarizer', label: '长期记忆提炼', desc: '长期记忆批量沉淀与一句话纠偏（不含睡前日记）', isTextUtility: true, taskKind: 'text' },
  { purpose: 'persona_judge', label: '人设一致性审核', desc: '主动消息人设审核（已配置默认决策模型时优先自动走决策模型，未配置时回退此文本模型）', isTextUtility: true, taskKind: 'text' },
  { purpose: 'backstage', label: '幕后小剧场', desc: 'M2 角色离线日常互动与日记', isTextUtility: true, taskKind: 'text' },
  {
    purpose: 'chat_image_prompt',
    label: '生图提示词编写',
    desc: '留空自动回落 utility_default / chat_main',
    isTextUtility: true,
    taskKind: 'text',
  },
  {
    purpose: 'embedding',
    label: '记忆向量化 (Embedding)',
    desc: 'M3 语义召回向量计算 · 推荐在上方添加「向量嵌入 · OpenAI Embeddings」供应商，也兼容通用 OpenAI / Gemini 供应商',
    isTextUtility: false,
    taskKind: 'retrieval',
  },
  {
    purpose: 'rerank',
    label: '召回重排 (Rerank)',
    desc: 'M3 混合召回结果精排 · 推荐在上方添加「召回重排 · Rerank」供应商，也兼容通用 OpenAI 供应商',
    isTextUtility: false,
    taskKind: 'retrieval',
  },
];

function getProtocolBadgeClass(protocol: ProviderProtocol): string {
  switch (protocol) {
    case 'openai_embeddings':
      return 'bg-[#EEF1F5] border-[#D4DEE9] text-[#3F566E]';
    case 'openai_rerank':
      return 'bg-[#F3EEF7] border-[#DFD2EA] text-[#5B4570]';
    case 'decision_systemone':
    case 'decision_gemini':
      return 'bg-[#E7F4F1] border-[#C0E0D8] text-[#1E5A50]';
    default:
      return 'bg-[#F2ECE3] border-[#E5DBC9] text-[#5C5048]';
  }
}

const TEXT_UTILITY_PURPOSES: readonly ModelPurpose[] = [
  ...UTILITY_SUBTASKS.filter((t) => t.isTextUtility).map((t) => t.purpose),
  'chat_assist',
];

const TEXT_UTILITY_COUNT = TEXT_UTILITY_PURPOSES.length;

const UTILITY_APPLY_PURPOSES: readonly ModelPurpose[] = [
  'utility_default',
  ...TEXT_UTILITY_PURPOSES,
];

const PURPOSES_WITH_FALLBACK_EDITOR = new Set<ModelPurpose>([
  'chat_main',
  'utility_default',
  'decision_default',
]);

const TESTABLE_ROUTE_PURPOSES = new Set<ModelRouteTestPurpose>([
  'decision_default',
  'air_judge_a',
  'air_judge_b',
  'embedding',
  'rerank',
]);

type RouteTestState =
  | { status: 'testing' }
  | { status: 'done'; result: ModelRouteTestResult };

const ALL_PURPOSES: ModelPurpose[] = [
  'chat_main',
  'utility_default',
  'decision_default',
  'chat_assist',
  ...AIR_JUDGE_OVERRIDE_SUBTASKS.map((t) => t.purpose),
  ...UTILITY_SUBTASKS.map((t) => t.purpose),
];

function getPurposeDisplayLabel(purpose: ModelPurpose): string {
  if (purpose === 'chat_main') return '主对话模型';
  if (purpose === 'utility_default') return '默认便宜小模型';
  if (purpose === 'decision_default') return '默认决策模型';
  if (purpose === 'chat_assist') return 'AI 帮写与扩写';
  const airJudge = AIR_JUDGE_OVERRIDE_SUBTASKS.find((t) => t.purpose === purpose);
  if (airJudge) return airJudge.label;
  return UTILITY_SUBTASKS.find((t) => t.purpose === purpose)?.label ?? purpose;
}

function getFallbackDisplayLabel(purpose: ModelPurpose): string {
  if (purpose === 'chat_main') return '主对话回退模型';
  if (purpose === 'utility_default') return '小功能回退模型';
  if (purpose === 'decision_default') return '默认决策回退模型';
  return `${getPurposeDisplayLabel(purpose)} 回退模型`;
}

function createInitialRoutesMap(): Record<ModelPurpose, ModelRoute> {
  const init = {} as Record<ModelPurpose, ModelRoute>;
  for (const p of ALL_PURPOSES) {
    init[p] = createEmptyModelRoute(p);
  }
  return init;
}

function routesListToMap(list: ModelRoute[]): Record<ModelPurpose, ModelRoute> {
  const next = createInitialRoutesMap();
  for (const item of list) {
    if (ALL_PURPOSES.includes(item.purpose)) {
      next[item.purpose] = normalizeModelRouteEntry(item);
    }
  }
  return next;
}

function createInitialRouteSeqMap(): Record<ModelPurpose, number> {
  const init = {} as Record<ModelPurpose, number>;
  for (const p of ALL_PURPOSES) {
    init[p] = 0;
  }
  return init;
}

function inspectRouteBindingIssues(
  purpose: ModelPurpose,
  route: ModelRoute | undefined,
  providerById: Map<string, Provider>,
): RouteBindingIssues {
  const pPid = route?.provider_id?.trim() || null;
  const pMid = route?.model_id?.trim() || null;
  const fbPid = route?.fallback_provider_id?.trim() || null;
  const fbKeyId = route?.fallback_provider_key_id?.trim() || null;
  const fbMid = route?.fallback_model_id?.trim() || null;
  const isDecision = DECISION_PURPOSES.has(purpose);

  const primaryProv = pPid ? providerById.get(pPid) : undefined;
  const primaryMissingProviderId = pPid && !primaryProv ? pPid : null;
  const primaryProtocolCompatible = primaryProv
    ? isProviderModelCompatibleWithPurpose(primaryProv.protocol, null, purpose)
    : true;
  const primaryIncompatibleProvider =
    primaryProv && !primaryProtocolCompatible ? primaryProv : null;
  const primaryIncompatibleDecisionModel =
    primaryProv &&
    primaryProtocolCompatible &&
    isDecision &&
    pMid &&
    !isProviderModelCompatibleWithPurpose(primaryProv.protocol, pMid, purpose)
      ? { provider: primaryProv, modelId: pMid }
      : null;

  const fallbackDisallowed = FALLBACK_DISALLOWED_PURPOSES.has(purpose);
  const hasAnyFallbackData = Boolean(fbPid || fbKeyId || fbMid);
  const fallbackDisallowedWithData = fallbackDisallowed && hasAnyFallbackData;

  const fallbackProv = !fallbackDisallowed && fbPid ? providerById.get(fbPid) : undefined;
  const fallbackMissingProviderId = !fallbackDisallowed && fbPid && !fallbackProv ? fbPid : null;
  const fallbackProtocolCompatible = fallbackProv
    ? isProviderModelCompatibleWithPurpose(fallbackProv.protocol, null, purpose)
    : true;
  const fallbackIncompatibleProvider =
    !fallbackDisallowed && fallbackProv && !fallbackProtocolCompatible ? fallbackProv : null;
  const fallbackIncompatibleDecisionModel =
    !fallbackDisallowed &&
    fallbackProv &&
    fallbackProtocolCompatible &&
    isDecision &&
    fbMid &&
    !isProviderModelCompatibleWithPurpose(fallbackProv.protocol, fbMid, purpose)
      ? { provider: fallbackProv, modelId: fbMid }
      : null;
  const fallbackIncomplete =
    !fallbackDisallowed &&
    Boolean((fbPid && !fbMid) || (!fbPid && fbMid) || (fbKeyId && !fbPid));

  const hasPrimaryIssue = Boolean(
    primaryMissingProviderId || primaryIncompatibleProvider || primaryIncompatibleDecisionModel,
  );
  const hasFallbackIssue = Boolean(
    fallbackMissingProviderId ||
      fallbackIncompatibleProvider ||
      fallbackIncompatibleDecisionModel ||
      fallbackIncomplete ||
      fallbackDisallowedWithData,
  );
  const hasHiddenFallbackIssue = !PURPOSES_WITH_FALLBACK_EDITOR.has(purpose) && hasFallbackIssue;

  return {
    primaryMissingProviderId,
    primaryIncompatibleProvider,
    primaryIncompatibleDecisionModel,
    fallbackMissingProviderId,
    fallbackIncompatibleProvider,
    fallbackIncompatibleDecisionModel,
    fallbackIncomplete,
    fallbackDisallowedWithData,
    hasPrimaryIssue,
    hasFallbackIssue,
    hasHiddenFallbackIssue,
    hasAnyIssue: hasPrimaryIssue || hasFallbackIssue,
  };
}

function buildRouteInvalidNoticeText(
  purpose: ModelPurpose,
  target: RouteSlotTarget,
  issues: RouteBindingIssues,
  includeIncompleteFallback: boolean,
): string | null {
  const isDecision = DECISION_PURPOSES.has(purpose);
  if (target === 'fallback') {
    const reasons: string[] = [];
    if (issues.fallbackMissingProviderId) {
      reasons.push(`原回退供应商（${issues.fallbackMissingProviderId}）已不存在`);
    } else if (issues.fallbackIncompatibleProvider) {
      reasons.push(
        `原回退供应商「${issues.fallbackIncompatibleProvider.name}」的协议（${formatProtocolBadge(issues.fallbackIncompatibleProvider.protocol)}）不适用于此用途`,
      );
    } else if (issues.fallbackIncompatibleDecisionModel) {
      const { provider, modelId } = issues.fallbackIncompatibleDecisionModel;
      reasons.push(`原回退供应商「${provider.name}」下的模型「${modelId}」不是决策模型`);
    }
    if (includeIncompleteFallback && issues.fallbackIncomplete) {
      reasons.push('历史回退配置不完整（需同时指定供应商与模型 ID）');
    }
    if (reasons.length === 0) return null;
    return `当前${reasons.join('，且')}，保存该路由时会被拒绝；请改选兼容供应商或点击「一键清空」后保存。`;
  }

  const reasons: string[] = [];
  if (issues.primaryMissingProviderId) {
    reasons.push(`原绑定的供应商（${issues.primaryMissingProviderId}）已不存在`);
  } else if (issues.primaryIncompatibleProvider) {
    if (isDecision) {
      reasons.push(
        `原绑定「${issues.primaryIncompatibleProvider.name}」的协议（${formatProtocolBadge(issues.primaryIncompatibleProvider.protocol)}）不支持专职决策模型`,
      );
    } else {
      reasons.push(
        `原绑定「${issues.primaryIncompatibleProvider.name}」的协议（${formatProtocolBadge(issues.primaryIncompatibleProvider.protocol)}）不适用于此用途`,
      );
    }
  } else if (issues.primaryIncompatibleDecisionModel) {
    const { provider, modelId } = issues.primaryIncompatibleDecisionModel;
    if (provider.protocol === 'gemini_native') {
      reasons.push(
        `原绑定「${provider.name}」下的模型「${modelId}」不是 Gemini Native 支持的决策模型`,
      );
    } else {
      reasons.push(
        `原绑定「${provider.name}」下的模型「${modelId}」不是专职决策模型`,
      );
    }
  }

  if (issues.hasHiddenFallbackIssue) {
    if (issues.fallbackDisallowedWithData) {
      reasons.push('残留了该用途不支持的历史回退模型配置');
    } else if (issues.fallbackMissingProviderId) {
      reasons.push(`残留了已不存在的历史回退供应商（${issues.fallbackMissingProviderId}）`);
    } else if (issues.fallbackIncompatibleProvider) {
      reasons.push(
        `残留了协议不兼容的历史回退模型（「${issues.fallbackIncompatibleProvider.name}」）`,
      );
    } else if (issues.fallbackIncompatibleDecisionModel) {
      const { provider, modelId } = issues.fallbackIncompatibleDecisionModel;
      reasons.push(`残留了非决策模型的历史回退配置（「${provider.name}」/「${modelId}」）`);
    } else if (issues.fallbackIncomplete) {
      reasons.push('残留了不完整的历史回退模型配置');
    }
  }

  if (reasons.length === 0) return null;
  if (isDecision) {
    const suggestion =
      issues.primaryIncompatibleDecisionModel?.provider.protocol === 'gemini_native'
        ? '请切换为决策模型（如 gemini-decision-2）或专职决策供应商，或点击「一键清空」后保存。'
        : '请切换为决策模型（如 gemini-decision-2 / jev-latest）或专职决策供应商，或点击「一键清空」后保存。';
    const runtimeNote =
      purpose === 'decision_default'
        ? '现自动退回 0ms 本地规则 / 文本兜底'
        : '留空将自动继承默认决策模型，无默认模型时退回 0ms 本地规则';
    return `当前${reasons.join('，且')}（${runtimeNote}）；${suggestion}`;
  }
  return `当前${reasons.join('，且')}，保存该路由时会被拒绝；请改选兼容供应商或点击「一键清空」后保存。`;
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
  /** `modelsText` as loaded when the form opened; only a real edit against it writes models. */
  initialModelsText: string;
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
  initialModelsText: '',
  has_key: false,
  key_hint: null,
};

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
  | { kind: 'user_ref_image' }
  | { kind: 'auth_session'; session: AuthSessionItem };

/** Models shown/edited as "the provider's list" in the provider form (owner-exact for 0/1 groups). */
function getFormModels(provider: Provider): string[] {
  const owner = resolveSingleOwnerWriteTarget(provider);
  return owner.kind === 'multi' ? provider.models : owner.models;
}

const PROVIDERS_SECTION_COLLAPSED_KEY = 'rp_town_providers_section_collapsed';

function readStoredProvidersSectionCollapsed(): boolean {
  try {
    const raw = localStorage.getItem(PROVIDERS_SECTION_COLLAPSED_KEY);
    return raw === '1' || raw === 'true';
  } catch {
    return false;
  }
}

function persistProvidersSectionCollapsed(collapsed: boolean): void {
  try {
    localStorage.setItem(PROVIDERS_SECTION_COLLAPSED_KEY, collapsed ? '1' : '0');
  } catch {
    // ignore storage errors (e.g. restricted webview or quota exceeded)
  }
}

function countProviderModels(provider: Provider): number {
  const groups = provider.key_groups ?? [];
  const unique = new Set<string>();
  if (groups.length > 0) {
    for (const g of groups) {
      for (const modelId of g.models ?? []) {
        const cleaned = modelId.trim();
        if (cleaned) unique.add(cleaned);
      }
    }
    return unique.size;
  }
  for (const modelId of provider.models ?? []) {
    const cleaned = modelId.trim();
    if (cleaned) unique.add(cleaned);
  }
  return unique.size;
}

function getEnabledKeyGroups(provider?: Provider): ProviderKeyGroup[] {
  if (!provider?.key_groups || provider.key_groups.length === 0) return [];
  return provider.key_groups.filter((g) => g.enabled);
}

function formatProviderOptionLabel(p: Provider): string {
  const enabledGroups = getEnabledKeyGroups(p).length;
  return [
    p.name,
    p.is_aether_tunnel ? ' [中转隧道]' : '',
    enabledGroups >= 2 ? ` (${enabledGroups}分组)` : '',
    !p.enabled ? ' (已停用)' : '',
  ].join('');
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

export interface ContextCompressionFieldState {
  contextBridgeSummaryEnabled: boolean;
  savedContextBridgeSummary: boolean;
  contextBridgeSummaryDirty: boolean;
  contextMaxInputTokensInput: string;
  contextMaxInputTokensBadInput: boolean;
  contextMaxInputTokensTouched: boolean;
  savedContextMaxInputTokens: number;
  contextMaxInputTokensDirty: boolean;
}

export function createContextCompressionFieldState(
  cfg?: Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'> | null,
): ContextCompressionFieldState {
  const bridgeSummary = cfg?.context_bridge_summary_enabled ?? true;
  const maxTokens = cfg?.context_max_input_tokens ?? DEFAULT_CONTEXT_MAX_INPUT_TOKENS;
  return {
    contextBridgeSummaryEnabled: bridgeSummary,
    savedContextBridgeSummary: bridgeSummary,
    contextBridgeSummaryDirty: false,
    contextMaxInputTokensInput: String(maxTokens),
    contextMaxInputTokensBadInput: false,
    contextMaxInputTokensTouched: false,
    savedContextMaxInputTokens: maxTokens,
    contextMaxInputTokensDirty: false,
  };
}

export function updateContextBridgeSummaryField(
  current: ContextCompressionFieldState,
  nextValue: boolean,
  serverBaseline?: boolean,
): ContextCompressionFieldState {
  const baseline = serverBaseline ?? current.savedContextBridgeSummary;
  return {
    ...current,
    contextBridgeSummaryEnabled: nextValue,
    savedContextBridgeSummary: baseline,
    contextBridgeSummaryDirty: nextValue !== baseline,
  };
}

export function updateContextMaxInputTokensField(
  current: ContextCompressionFieldState,
  nextRaw: string,
  badInput: boolean,
  serverBaseline?: number,
): ContextCompressionFieldState {
  const baseline = serverBaseline ?? current.savedContextMaxInputTokens;
  const check = validateContextMaxInputTokensInput(nextRaw, badInput);
  const nextDirty = badInput || !check.ok || check.value !== baseline;
  return {
    ...current,
    contextMaxInputTokensInput: nextRaw,
    contextMaxInputTokensBadInput: badInput,
    savedContextMaxInputTokens: baseline,
    contextMaxInputTokensDirty: nextDirty,
  };
}

export function reconcileContextCompressionHydration(
  current: ContextCompressionFieldState,
  incoming: Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'>,
  isFirstHydration: boolean,
): ContextCompressionFieldState {
  const nextServerBridgeSummary = incoming.context_bridge_summary_enabled ?? true;
  const nextServerMaxTokens =
    incoming.context_max_input_tokens ?? DEFAULT_CONTEXT_MAX_INPUT_TOKENS;

  let nextBridgeSummary = current.contextBridgeSummaryEnabled;
  let nextBridgeSummaryDirty = current.contextBridgeSummaryDirty;
  if (isFirstHydration || !current.contextBridgeSummaryDirty) {
    nextBridgeSummary = nextServerBridgeSummary;
    nextBridgeSummaryDirty = false;
  } else if (current.contextBridgeSummaryEnabled === nextServerBridgeSummary) {
    nextBridgeSummaryDirty = false;
  }

  let nextMaxTokensInput = current.contextMaxInputTokensInput;
  let nextMaxTokensBadInput = current.contextMaxInputTokensBadInput;
  let nextMaxTokensTouched = current.contextMaxInputTokensTouched;
  let nextMaxTokensDirty = current.contextMaxInputTokensDirty;
  if (isFirstHydration || !current.contextMaxInputTokensDirty) {
    nextMaxTokensInput = String(nextServerMaxTokens);
    nextMaxTokensBadInput = false;
    nextMaxTokensTouched = false;
    nextMaxTokensDirty = false;
  } else {
    const draftCheck = validateContextMaxInputTokensInput(
      current.contextMaxInputTokensInput,
      current.contextMaxInputTokensBadInput,
    );
    if (
      !current.contextMaxInputTokensBadInput &&
      draftCheck.ok &&
      draftCheck.value === nextServerMaxTokens
    ) {
      nextMaxTokensDirty = false;
    }
  }

  return {
    contextBridgeSummaryEnabled: nextBridgeSummary,
    savedContextBridgeSummary: nextServerBridgeSummary,
    contextBridgeSummaryDirty: nextBridgeSummaryDirty,
    contextMaxInputTokensInput: nextMaxTokensInput,
    contextMaxInputTokensBadInput: nextMaxTokensBadInput,
    contextMaxInputTokensTouched: nextMaxTokensTouched,
    savedContextMaxInputTokens: nextServerMaxTokens,
    contextMaxInputTokensDirty: nextMaxTokensDirty,
  };
}

export function resetContextCompressionToBaseline(
  cfg: Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'>,
): ContextCompressionFieldState {
  return createContextCompressionFieldState(cfg);
}

export function reconcileContextCompressionAfterSave(
  current: ContextCompressionFieldState,
  persisted: {
    context_bridge_summary_enabled: boolean;
    context_max_input_tokens: number;
  },
  opts: {
    bridgeSummaryUnchangedDuringSave: boolean;
    maxInputTokensUnchangedDuringSave: boolean;
  },
): ContextCompressionFieldState {
  let next: ContextCompressionFieldState = {
    ...current,
    savedContextBridgeSummary: persisted.context_bridge_summary_enabled,
    savedContextMaxInputTokens: persisted.context_max_input_tokens,
  };

  if (opts.bridgeSummaryUnchangedDuringSave) {
    next = {
      ...next,
      contextBridgeSummaryEnabled: persisted.context_bridge_summary_enabled,
      contextBridgeSummaryDirty: false,
    };
  } else {
    next = updateContextBridgeSummaryField(
      next,
      current.contextBridgeSummaryEnabled,
      persisted.context_bridge_summary_enabled,
    );
  }

  if (opts.maxInputTokensUnchangedDuringSave) {
    next = {
      ...next,
      contextMaxInputTokensInput: String(persisted.context_max_input_tokens),
      contextMaxInputTokensBadInput: false,
      contextMaxInputTokensTouched: false,
      contextMaxInputTokensDirty: false,
    };
  } else {
    next = updateContextMaxInputTokensField(
      next,
      current.contextMaxInputTokensInput,
      current.contextMaxInputTokensBadInput,
      persisted.context_max_input_tokens,
    );
  }

  return next;
}

export type ContextCompressionPatchResult =
  | {
      ok: true;
      patch: Partial<
        Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'>
      >;
      includeBridgeSummary: boolean;
      includeMaxInputTokens: boolean;
      validatedMaxInputTokens: number;
    }
  | {
      ok: false;
      error: string;
    };

export function buildContextCompressionPatch(
  state: ContextCompressionFieldState,
): ContextCompressionPatchResult {
  const includeBridgeSummary =
    state.contextBridgeSummaryDirty ||
    state.contextBridgeSummaryEnabled !== state.savedContextBridgeSummary;
  const maxTokensCheck = validateContextMaxInputTokensInput(
    state.contextMaxInputTokensInput,
    state.contextMaxInputTokensBadInput,
  );
  const includeMaxInputTokens =
    state.contextMaxInputTokensDirty ||
    state.contextMaxInputTokensBadInput ||
    !maxTokensCheck.ok ||
    maxTokensCheck.value !== state.savedContextMaxInputTokens;

  if (!maxTokensCheck.ok) {
    return { ok: false, error: maxTokensCheck.error };
  }

  const patch: Partial<
    Pick<SystemConfig, 'context_bridge_summary_enabled' | 'context_max_input_tokens'>
  > = {};
  if (includeBridgeSummary) {
    patch.context_bridge_summary_enabled = state.contextBridgeSummaryEnabled;
  }
  if (includeMaxInputTokens) {
    patch.context_max_input_tokens = maxTokensCheck.value;
  }

  return {
    ok: true,
    patch,
    includeBridgeSummary,
    includeMaxInputTokens,
    validatedMaxInputTokens: maxTokensCheck.value,
  };
}

export interface ChatAssistPromptFieldState {
  chatAssistPreset: ChatAssistPromptPreset;
  chatAssistCustomPrompt: string;
  savedChatAssistPreset: ChatAssistPromptPreset;
  savedChatAssistCustomPrompt: string;
  chatAssistPromptDirty: boolean;
}

export function createChatAssistPromptFieldState(
  cfg?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
): ChatAssistPromptFieldState {
  const preset = normalizeChatAssistPreset(cfg?.chat_assist_prompt_preset);
  const customPrompt =
    typeof cfg?.chat_assist_custom_prompt === 'string' ? cfg.chat_assist_custom_prompt : '';
  return {
    chatAssistPreset: preset,
    chatAssistCustomPrompt: customPrompt,
    savedChatAssistPreset: preset,
    savedChatAssistCustomPrompt: customPrompt,
    chatAssistPromptDirty: false,
  };
}

function resolveChatAssistServerBaseline(
  current: ChatAssistPromptFieldState,
  serverBaseline?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
): { preset: ChatAssistPromptPreset; customPrompt: string } {
  return {
    preset:
      serverBaseline?.chat_assist_prompt_preset !== undefined
        ? normalizeChatAssistPreset(serverBaseline.chat_assist_prompt_preset)
        : current.savedChatAssistPreset,
    customPrompt:
      typeof serverBaseline?.chat_assist_custom_prompt === 'string'
        ? serverBaseline.chat_assist_custom_prompt
        : current.savedChatAssistCustomPrompt,
  };
}

export function updateChatAssistPresetField(
  current: ChatAssistPromptFieldState,
  nextPresetRaw: unknown,
  serverBaseline?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
): ChatAssistPromptFieldState {
  const nextPreset = normalizeChatAssistPreset(nextPresetRaw);
  const baseline = resolveChatAssistServerBaseline(current, serverBaseline);
  return {
    ...current,
    chatAssistPreset: nextPreset,
    savedChatAssistPreset: baseline.preset,
    savedChatAssistCustomPrompt: baseline.customPrompt,
    chatAssistPromptDirty:
      nextPreset !== baseline.preset || current.chatAssistCustomPrompt !== baseline.customPrompt,
  };
}

export function updateChatAssistCustomPromptField(
  current: ChatAssistPromptFieldState,
  nextCustomPrompt: string,
  serverBaseline?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
): ChatAssistPromptFieldState {
  const baseline = resolveChatAssistServerBaseline(current, serverBaseline);
  return {
    ...current,
    chatAssistCustomPrompt: nextCustomPrompt,
    savedChatAssistPreset: baseline.preset,
    savedChatAssistCustomPrompt: baseline.customPrompt,
    chatAssistPromptDirty:
      current.chatAssistPreset !== baseline.preset || nextCustomPrompt !== baseline.customPrompt,
  };
}

export function applyChatAssistPresetAsCustomTemplate(
  current: ChatAssistPromptFieldState,
  templatePrompt: string,
  serverBaseline?: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'> | null,
): ChatAssistPromptFieldState {
  const baseline = resolveChatAssistServerBaseline(current, serverBaseline);
  const nextCustomPrompt = templatePrompt.slice(0, CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH);
  return {
    chatAssistPreset: 'custom',
    chatAssistCustomPrompt: nextCustomPrompt,
    savedChatAssistPreset: baseline.preset,
    savedChatAssistCustomPrompt: baseline.customPrompt,
    chatAssistPromptDirty:
      'custom' !== baseline.preset || nextCustomPrompt !== baseline.customPrompt,
  };
}

export function reconcileChatAssistPromptHydration(
  current: ChatAssistPromptFieldState,
  incoming: Pick<SystemConfig, 'chat_assist_prompt_preset' | 'chat_assist_custom_prompt'>,
  _isFirstHydration = false,
): ChatAssistPromptFieldState {
  const nextServerPreset = normalizeChatAssistPreset(incoming.chat_assist_prompt_preset);
  const nextServerCustomPrompt =
    typeof incoming.chat_assist_custom_prompt === 'string'
      ? incoming.chat_assist_custom_prompt
      : '';

  if (!current.chatAssistPromptDirty) {
    return {
      chatAssistPreset: nextServerPreset,
      chatAssistCustomPrompt: nextServerCustomPrompt,
      savedChatAssistPreset: nextServerPreset,
      savedChatAssistCustomPrompt: nextServerCustomPrompt,
      chatAssistPromptDirty: false,
    };
  }

  return {
    chatAssistPreset: current.chatAssistPreset,
    chatAssistCustomPrompt: current.chatAssistCustomPrompt,
    savedChatAssistPreset: nextServerPreset,
    savedChatAssistCustomPrompt: nextServerCustomPrompt,
    chatAssistPromptDirty:
      current.chatAssistPreset !== nextServerPreset ||
      current.chatAssistCustomPrompt !== nextServerCustomPrompt,
  };
}

export function reconcileChatAssistPromptAfterSave(
  current: ChatAssistPromptFieldState,
  persisted: {
    chat_assist_prompt_preset: ChatAssistPromptPreset;
    chat_assist_custom_prompt: string;
  },
  opts: { unchangedDuringSave: boolean },
): ChatAssistPromptFieldState {
  const savedPreset = normalizeChatAssistPreset(persisted.chat_assist_prompt_preset);
  const savedCustomPrompt = persisted.chat_assist_custom_prompt;

  if (opts.unchangedDuringSave) {
    return {
      chatAssistPreset: savedPreset,
      chatAssistCustomPrompt: savedCustomPrompt,
      savedChatAssistPreset: savedPreset,
      savedChatAssistCustomPrompt: savedCustomPrompt,
      chatAssistPromptDirty: false,
    };
  }

  return {
    chatAssistPreset: current.chatAssistPreset,
    chatAssistCustomPrompt: current.chatAssistCustomPrompt,
    savedChatAssistPreset: savedPreset,
    savedChatAssistCustomPrompt: savedCustomPrompt,
    chatAssistPromptDirty:
      current.chatAssistPreset !== savedPreset ||
      current.chatAssistCustomPrompt !== savedCustomPrompt,
  };
}

export function ProvidersSettingsPage() {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();

  const systemConfig = useAppStore((s) => s.systemConfig);
  const activeWorld = useAppStore((s) => s.activeWorld);
  const nightUiFollowEnabled = useAppStore((s) => s.nightUiFollowEnabled);
  const setNightUiFollowEnabled = useAppStore((s) => s.setNightUiFollowEnabled);
  const effectiveTod = useAppStore((s) => s.effectiveTod);
  const todChoice = useAppStore((s) => s.todChoice);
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
    const shouldScroll =
      (prevSettingsTabRef.current === null && activeTab !== 'providers') ||
      (prevSettingsTabRef.current !== null && prevSettingsTabRef.current !== activeTab);
    if (shouldScroll) {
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
  const chatAssistPresetSelectId = useId();
  const chatAssistCustomPromptId = useId();
  const chatAssistCustomPromptHintId = useId();
  const providersSectionHeadingId = useId();
  const providersSectionBodyId = useId();
  const [providersSectionCollapsed, setProvidersSectionCollapsed] = useState<boolean>(
    readStoredProvidersSectionCollapsed,
  );
  const [providers, setProviders] = useState<Provider[]>([]);
  const [routesMap, setRoutesMap] = useState<Record<ModelPurpose, ModelRoute>>(createInitialRoutesMap);
  const [savedRoutesMap, setSavedRoutesMap] = useState<Record<ModelPurpose, ModelRoute>>(
    createInitialRoutesMap,
  );
  const [chatAssistPreset, setChatAssistPreset] = useState<ChatAssistPromptPreset>(() =>
    normalizeChatAssistPreset(systemConfig?.chat_assist_prompt_preset),
  );
  const [chatAssistCustomPrompt, setChatAssistCustomPrompt] = useState<string>(() =>
    typeof systemConfig?.chat_assist_custom_prompt === 'string'
      ? systemConfig.chat_assist_custom_prompt
      : '',
  );
  const [savedChatAssistPreset, setSavedChatAssistPreset] = useState<ChatAssistPromptPreset>(() =>
    normalizeChatAssistPreset(systemConfig?.chat_assist_prompt_preset),
  );
  const [savedChatAssistCustomPrompt, setSavedChatAssistCustomPrompt] = useState<string>(() =>
    typeof systemConfig?.chat_assist_custom_prompt === 'string'
      ? systemConfig.chat_assist_custom_prompt
      : '',
  );
  const [chatAssistPromptDirty, setChatAssistPromptDirty] = useState(false);
  const chatAssistCustomPromptRef = useRef<HTMLTextAreaElement | null>(null);
  const chatAssistPromptRevRef = useRef(0);
  const chatAssistPromptFieldRef = useRef<ChatAssistPromptFieldState>({
    chatAssistPreset,
    chatAssistCustomPrompt,
    savedChatAssistPreset,
    savedChatAssistCustomPrompt,
    chatAssistPromptDirty,
  });
  chatAssistPromptFieldRef.current = {
    chatAssistPreset,
    chatAssistCustomPrompt,
    savedChatAssistPreset,
    savedChatAssistCustomPrompt,
    chatAssistPromptDirty,
  };

  const applyChatAssistPromptFieldState = useCallback((next: ChatAssistPromptFieldState) => {
    chatAssistPromptFieldRef.current = next;
    setChatAssistPreset(next.chatAssistPreset);
    setChatAssistCustomPrompt(next.chatAssistCustomPrompt);
    setSavedChatAssistPreset(next.savedChatAssistPreset);
    setSavedChatAssistCustomPrompt(next.savedChatAssistCustomPrompt);
    setChatAssistPromptDirty(next.chatAssistPromptDirty);
  }, []);

  const handleChatAssistPresetChange = useCallback(
    (nextPreset: ChatAssistPromptPreset) => {
      chatAssistPromptRevRef.current += 1;
      applyChatAssistPromptFieldState(
        updateChatAssistPresetField(
          chatAssistPromptFieldRef.current,
          nextPreset,
          useAppStore.getState().systemConfig,
        ),
      );
    },
    [applyChatAssistPromptFieldState],
  );

  const handleChatAssistCustomPromptChange = useCallback(
    (nextCustomPrompt: string) => {
      chatAssistPromptRevRef.current += 1;
      applyChatAssistPromptFieldState(
        updateChatAssistCustomPromptField(
          chatAssistPromptFieldRef.current,
          nextCustomPrompt,
          useAppStore.getState().systemConfig,
        ),
      );
    },
    [applyChatAssistPromptFieldState],
  );

  const handleUsePresetAsCustomTemplate = useCallback(
    (templatePrompt: string) => {
      chatAssistPromptRevRef.current += 1;
      applyChatAssistPromptFieldState(
        applyChatAssistPresetAsCustomTemplate(
          chatAssistPromptFieldRef.current,
          templatePrompt,
          useAppStore.getState().systemConfig,
        ),
      );
      requestAnimationFrame(() => {
        chatAssistCustomPromptRef.current?.focus();
      });
    },
    [applyChatAssistPromptFieldState],
  );

  const handleResetChatAssistDefaultPreset = useCallback(() => {
    handleChatAssistPresetChange(DEFAULT_CHAT_ASSIST_PRESET);
  }, [handleChatAssistPresetChange]);

  const activeChatAssistPresetMeta = useMemo(
    () => getChatAssistPresetMeta(chatAssistPreset),
    [chatAssistPreset],
  );
  const [chatMainFirstTokenTimeoutInput, setChatMainFirstTokenTimeoutInput] = useState<string>(
    String(DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S),
  );
  const [chatMainTimeoutBadInput, setChatMainTimeoutBadInput] = useState(false);
  const [chatMainTimeoutTouched, setChatMainTimeoutTouched] = useState(false);
  const chatMainFirstTokenTimeoutInputRef = useRef<HTMLInputElement | null>(null);
  const [loadingProviders, setLoadingProviders] = useState(
    () => initialTab === 'providers' || initialTab === 'profile',
  );
  const providersLoadedRef = useRef(false);
  const providersFetchingRef = useRef(false);
  const providerFormRef = useRef<HTMLFormElement | null>(null);
  const decisionDefaultCardRef = useRef<HTMLDivElement | null>(null);
  const [providerFormOpen, setProviderFormOpen] = useState(false);
  const [providerForm, setProviderForm] = useState<ProviderFormState>(EMPTY_PROVIDER_FORM);
  const [savingProvider, setSavingProvider] = useState(false);
  const [deletingProviderId, setDeletingProviderId] = useState<string | null>(null);
  const [keyGroupForm, setKeyGroupForm] = useState<KeyGroupFormState | null>(null);
  const [savingKeyGroup, setSavingKeyGroup] = useState(false);
  const [deletingKeyGroupId, setDeletingKeyGroupId] = useState<string | null>(null);
  const [savingRoutes, setSavingRoutes] = useState(false);
  const [applyingUtility, setApplyingUtility] = useState(false);
  const [subtasksExpanded, setSubtasksExpanded] = useState(true);
  const [airJudgeOverridesExpanded, setAirJudgeOverridesExpanded] = useState(false);
  const [routeTests, setRouteTests] = useState<
    Partial<Record<ModelRouteTestPurpose, RouteTestState>>
  >({});
  const routeTestSeqRef = useRef<Partial<Record<ModelRouteTestPurpose, number>>>({});
  const [deleteConfirm, setDeleteConfirm] = useState<ProviderDeleteConfirmState | null>(null);
  const routesMapRef = useRef(routesMap);
  routesMapRef.current = routesMap;
  const routeMutationSeqRef = useRef(0);
  const routePurposeSeqRef = useRef<Record<ModelPurpose, number>>(createInitialRouteSeqMap());
  const chatMainTimeoutMutationSeqRef = useRef(0);
  const persistingRoutesRef = useRef(false);
  const isPersistingRoutes = savingRoutes || applyingUtility;

  const clearRouteTestResult = useCallback((purpose: ModelPurpose) => {
    if (!TESTABLE_ROUTE_PURPOSES.has(purpose as ModelRouteTestPurpose)) return;
    const tp = purpose as ModelRouteTestPurpose;
    routeTestSeqRef.current[tp] = (routeTestSeqRef.current[tp] ?? 0) + 1;
    setRouteTests((prev) => {
      if (!(tp in prev)) return prev;
      const next = { ...prev };
      delete next[tp];
      return next;
    });
  }, []);

  const bumpRouteMutationSeq = useCallback(
    (purpose: ModelPurpose) => {
      routeMutationSeqRef.current += 1;
      routePurposeSeqRef.current[purpose] = routeMutationSeqRef.current;
      clearRouteTestResult(purpose);
      // Editing decision_default can also change inherited air_judge_a / b tests.
      if (purpose === 'decision_default') {
        clearRouteTestResult('air_judge_a');
        clearRouteTestResult('air_judge_b');
      }
    },
    [clearRouteTestResult],
  );

  const bumpChatMainTimeoutMutationSeq = useCallback(() => {
    routeMutationSeqRef.current += 1;
    chatMainTimeoutMutationSeqRef.current = routeMutationSeqRef.current;
  }, []);

  const clearAllRouteTestResults = useCallback(() => {
    for (const tp of TESTABLE_ROUTE_PURPOSES) {
      routeTestSeqRef.current[tp] = (routeTestSeqRef.current[tp] ?? 0) + 1;
    }
    setRouteTests({});
  }, []);

  const applyRoutesListToState = useCallback(
    (list: ModelRoute[]) => {
      const next = routesListToMap(list);
      setRoutesMap(next);
      setSavedRoutesMap(next);
      setChatMainFirstTokenTimeoutInput(readFirstTokenTimeoutInput(next.chat_main?.params));
      setChatMainTimeoutBadInput(false);
      setChatMainTimeoutTouched(false);
      clearAllRouteTestResults();
    },
    [clearAllRouteTestResults],
  );

  const captureRouteSubmissionSnapshot = useCallback(
    (purposes: readonly ModelPurpose[]): RouteSubmissionSnapshot => {
      const seqByPurpose = new Map<ModelPurpose, number>();
      const serializedByPurpose = new Map<ModelPurpose, string>();
      for (const p of purposes) {
        seqByPurpose.set(p, routePurposeSeqRef.current[p] ?? 0);
        serializedByPurpose.set(p, normalizeRouteForDirtyCheck(routesMap[p]));
      }
      return {
        purposes: [...purposes],
        seqByPurpose,
        serializedByPurpose,
        includesChatMainTimeout: purposes.includes('chat_main'),
        chatMainTimeoutSeq: chatMainTimeoutMutationSeqRef.current,
      };
    },
    [routesMap],
  );

  const mergeRoutesFromServerResponse = useCallback(
    (serverList: ModelRoute[], snapshot: RouteSubmissionSnapshot) => {
      const serverMap = routesListToMap(serverList);

      setSavedRoutesMap((prev) => {
        if (snapshot.purposes.length === 0) return prev;
        const next = { ...prev };
        for (const p of snapshot.purposes) {
          next[p] = serverMap[p];
        }
        return next;
      });

      setRoutesMap((prev) => {
        let changed = false;
        const next = { ...prev };
        for (const p of snapshot.purposes) {
          const unchangedSinceSubmit =
            (routePurposeSeqRef.current[p] ?? 0) === snapshot.seqByPurpose.get(p) &&
            normalizeRouteForDirtyCheck(prev[p]) === snapshot.serializedByPurpose.get(p);
          if (unchangedSinceSubmit) {
            next[p] = serverMap[p];
            changed = true;
          }
        }
        return changed ? next : prev;
      });

      if (
        snapshot.includesChatMainTimeout &&
        chatMainTimeoutMutationSeqRef.current === snapshot.chatMainTimeoutSeq
      ) {
        setChatMainFirstTokenTimeoutInput(
          readFirstTokenTimeoutInput(serverMap.chat_main?.params),
        );
        setChatMainTimeoutBadInput(false);
        setChatMainTimeoutTouched(false);
      }
    },
    [],
  );

  const chatMainTimeoutValidation = useMemo(
    () =>
      chatMainTimeoutBadInput
        ? validateFirstTokenTimeoutInput('invalid')
        : validateFirstTokenTimeoutInput(chatMainFirstTokenTimeoutInput),
    [chatMainFirstTokenTimeoutInput, chatMainTimeoutBadInput],
  );

  const isRoutePurposeDirty = useCallback(
    (purpose: ModelPurpose): boolean => {
      if (
        normalizeRouteForDirtyCheck(routesMap[purpose]) !==
        normalizeRouteForDirtyCheck(savedRoutesMap[purpose])
      ) {
        return true;
      }
      if (purpose === 'chat_main') {
        return isFirstTokenTimeoutDirty(
          savedRoutesMap.chat_main?.params,
          chatMainFirstTokenTimeoutInput,
          chatMainTimeoutBadInput,
        );
      }
      return false;
    },
    [routesMap, savedRoutesMap, chatMainFirstTokenTimeoutInput, chatMainTimeoutBadInput],
  );

  const dirtyRoutePurposes = useMemo(
    () => ALL_PURPOSES.filter((p) => isRoutePurposeDirty(p)),
    [isRoutePurposeDirty],
  );

  const routesDirty = dirtyRoutePurposes.length > 0 || chatAssistPromptDirty;

  useEffect(() => {
    if (isLegacyCharactersRedirect || activeTab !== 'providers' || systemConfig) return;
    void loadBootstrap();
  }, [activeTab, isLegacyCharactersRedirect, loadBootstrap, systemConfig]);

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
    if (isLegacyCharactersRedirect || (activeTab !== 'providers' && activeTab !== 'profile')) return;
    if (providersLoadedRef.current) return;
    void loadProvidersAndRoutes();
  }, [activeTab, isLegacyCharactersRedirect, loadProvidersAndRoutes]);

  const providerById = useMemo(
    () => new Map(providers.map((p) => [p.id, p])),
    [providers],
  );

  const hasDecisionSource = useMemo(() => hasAnyDecisionModelSource(providers), [providers]);

  const savedDecisionReadiness = useMemo(
    () => resolveDecisionReadiness(savedRoutesMap, providers),
    [savedRoutesMap, providers],
  );

  const draftDecisionReadiness = useMemo(
    () => resolveDecisionReadiness(routesMap, providers),
    [routesMap, providers],
  );

  const providersSummary = useMemo(() => {
    let totalModels = 0;
    const previewItems: Array<{
      id: string;
      name: string;
      protocol: ProviderProtocol;
      protocolBadge: string;
      modelCount: number;
      enabled: boolean;
    }> = [];
    for (const p of providers) {
      const modelCount = countProviderModels(p);
      totalModels += modelCount;
      if (previewItems.length < 4) {
        previewItems.push({
          id: p.id,
          name: p.name,
          protocol: p.protocol,
          protocolBadge: formatProtocolBadge(p.protocol),
          modelCount,
          enabled: p.enabled,
        });
      }
    }
    return {
      providerCount: providers.length,
      totalModels,
      previewItems,
      overflowCount: Math.max(0, providers.length - previewItems.length),
    };
  }, [providers]);

  const setProvidersSectionCollapsedPersisted = useCallback((collapsed: boolean) => {
    setProvidersSectionCollapsed(collapsed);
    persistProvidersSectionCollapsed(collapsed);
  }, []);

  const handleToggleProvidersSection = () => {
    setProvidersSectionCollapsedPersisted(!providersSectionCollapsed);
  };

  const openNewProviderForm = () => {
    if (providersSectionCollapsed) {
      setProvidersSectionCollapsedPersisted(false);
    }
    setProviderForm({ ...EMPTY_PROVIDER_FORM });
    setProviderFormOpen(true);
  };

  const openNewDecisionProviderForm = () => {
    if (providersSectionCollapsed) {
      setProvidersSectionCollapsedPersisted(false);
    }
    setProviderForm({
      ...EMPTY_PROVIDER_FORM,
      protocol: 'decision_gemini',
    });
    setProviderFormOpen(true);
    requestAnimationFrame(() => {
      providerFormRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  };

  const handleJumpToDecisionRouteConfig = () => {
    if (activeTab !== 'providers') {
      handleTabChange('providers');
    }
    window.setTimeout(() => {
      decisionDefaultCardRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 80);
  };

  const handleSetAsDefaultDecision = (
    provider: Provider,
    keyId: string | null,
    modelId: string,
  ) => {
    const enabledGroups = getEnabledKeyGroups(provider);
    const isMultiKey = enabledGroups.length >= 2;
    const matchedGroup = keyId
      ? (provider.key_groups ?? []).find((g) => g.id === keyId)
      : undefined;
    const resolvedKeyId = isMultiKey ? (matchedGroup?.id ?? keyId ?? null) : null;
    const resolvedKeyLabel = isMultiKey ? (matchedGroup?.name ?? null) : null;

    bumpRouteMutationSeq('decision_default');
    setRoutesMap((prev) => {
      const curr = prev.decision_default ?? createEmptyModelRoute('decision_default');
      return {
        ...prev,
        decision_default: patchRouteSlot(curr, 'primary', {
          providerId: provider.id,
          providerName: provider.name,
          keyId: resolvedKeyId,
          keyLabel: resolvedKeyLabel,
          modelId,
        }),
      };
    });

    const isDisabled = !provider.enabled || Boolean(matchedGroup && !matchedGroup.enabled);
    pushToast({
      type: 'success',
      message: isDisabled
        ? `已填入「默认决策模型」草稿（${provider.name} / ${modelId}），请先启用该供应商/分组并点击「保存模型分配」生效`
        : `已填入「默认决策模型」草稿（${provider.name} / ${modelId}），请点击「保存模型分配」生效`,
    });
  };

  const handleTestModelRoute = async (purpose: ModelRouteTestPurpose) => {
    const ownRoute = routesMap[purpose];
    const ownPid = ownRoute?.provider_id?.trim() || null;
    const ownMid = ownRoute?.model_id?.trim() || null;

    // For air_judge_a / air_judge_b left blank, test the current decision_default draft
    // so users can verify the effective inherited model before saving.
    const shouldInheritDecisionDraft =
      (purpose === 'air_judge_a' || purpose === 'air_judge_b') && !ownPid && !ownMid;
    const effectiveRoute = shouldInheritDecisionDraft ? routesMap.decision_default : ownRoute;
    const pid = effectiveRoute?.provider_id?.trim() || null;
    const mid = effectiveRoute?.model_id?.trim() || null;
    const keyId = effectiveRoute?.provider_key_id?.trim() || null;

    const seq = (routeTestSeqRef.current[purpose] ?? 0) + 1;
    routeTestSeqRef.current[purpose] = seq;
    setRouteTests((prev) => ({ ...prev, [purpose]: { status: 'testing' } }));

    let result: ModelRouteTestResult;
    try {
      const payload: ModelRouteTestPayload =
        pid || mid
          ? {
              provider_id: pid,
              provider_key_id: pid ? keyId : null,
              model_id: mid,
            }
          : {};
      result = await api.testModelRoute(purpose, payload);
    } catch (err) {
      const status = (err as { status?: unknown } | null)?.status;
      result = {
        ok: false,
        purpose,
        provider_id: pid,
        model_id: mid,
        endpoint_url: null,
        latency_ms: null,
        status_code: typeof status === 'number' && status > 0 ? status : null,
        error: err instanceof Error && err.message ? err.message : '测试连通失败，请检查网络或配置',
      };
    }

    if (routeTestSeqRef.current[purpose] !== seq) return;
    setRouteTests((prev) => ({ ...prev, [purpose]: { status: 'done', result } }));
  };

  const openEditProviderForm = (p: Provider) => {
    if (providersSectionCollapsed) {
      setProvidersSectionCollapsedPersisted(false);
    }
    const modelsText = getFormModels(p).join('\n');
    setProviderForm({
      editingId: p.id,
      name: p.name,
      protocol: p.protocol,
      base_url: p.base_url,
      api_key: '',
      clear_api_key: false,
      is_aether_tunnel: p.is_aether_tunnel,
      enabled: p.enabled,
      modelsText,
      initialModelsText: modelsText,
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

    const models = parseModelIds(providerForm.modelsText);
    setSavingProvider(true);
    try {
      if (providerForm.editingId) {
        const editingId = providerForm.editingId;
        const existingProv = providerById.get(editingId);
        const owner = existingProv ? resolveSingleOwnerWriteTarget(existingProv) : null;
        // Multi-key providers keep key/models per group (edited on the card); the form never
        // sends them, so nothing can leak into the backend's "first enabled group" fallback.
        const ownerPatch: ProviderKeyGroupUpdatePayload = {};
        if (owner?.kind !== 'multi') {
          if (providerForm.modelsText !== providerForm.initialModelsText) {
            ownerPatch.models = models;
          }
          if (providerForm.clear_api_key) {
            ownerPatch.clear_api_key = true;
          } else if (providerForm.api_key.trim()) {
            ownerPatch.api_key = providerForm.api_key.trim();
          }
        }
        const payload: Partial<ProviderUpsertPayload> = {
          name,
          protocol: providerForm.protocol,
          base_url: baseUrl,
          is_aether_tunnel: providerForm.is_aether_tunnel,
          enabled: providerForm.enabled,
        };
        const writesSoleGroup = owner?.kind === 'key_group' && Object.keys(ownerPatch).length > 0;
        if (owner?.kind === 'provider') Object.assign(payload, ownerPatch);
        const replaceProvider = (next: Provider) =>
          setProviders((prev) => prev.map((p) => (p.id === next.id ? next : p)));
        // Provider PUT first: if it is rejected (e.g. protocol/route mismatch), key/models stay untouched.
        let updated = await api.updateProvider(editingId, payload);
        replaceProvider(updated);
        if (writesSoleGroup && owner?.kind === 'key_group') {
          // Sole key group: write key/models to that exact group, never the "first enabled group" heuristic.
          updated = (await api.updateProviderKey(editingId, owner.keyId, ownerPatch)).provider;
          replaceProvider(updated);
        }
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
        clearAllRouteTestResults();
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
      for (const purpose of ALL_PURPOSES) {
        const r = routesMapRef.current[purpose];
        if (r && (r.provider_id === p.id || r.fallback_provider_id === p.id)) {
          bumpRouteMutationSeq(purpose);
        }
      }
      setRoutesMap(cleanupDeletedProvider);
      setSavedRoutesMap(cleanupDeletedProvider);
      clearAllRouteTestResults();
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

  /** Writes one owner's full model list: a key group when `keyId` is set, else provider-level. */
  const persistOwnerModels = async (
    provider: Provider,
    keyId: string | null,
    models: string[],
    summary: string,
  ): Promise<boolean> => {
    try {
      const updated = keyId
        ? (await api.updateProviderKey(provider.id, keyId, { models })).provider
        : await api.updateProvider(provider.id, { models });
      setProviders((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
      pushToast({ type: 'success', message: `「${updated.name}」${summary}` });
      return true;
    } catch (err) {
      pushApiError(err, `保存「${provider.name}」模型列表失败`);
      return false;
    }
  };

  const testProviderModel = (
    providerId: string,
    keyId: string | null,
    modelId: string,
    mode: ModelCapability,
  ) => api.testProviderModel(providerId, { model_id: modelId, key_id: keyId, test_mode: mode });

  // --- Provider Key Group CRUD Handlers (4A) ---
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

    const models = parseModelIds(keyGroupForm.modelsText);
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
        clearAllRouteTestResults();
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
      for (const purpose of ALL_PURPOSES) {
        const r = routesMapRef.current[purpose];
        if (r && (r.provider_key_id === g.id || r.fallback_provider_key_id === g.id)) {
          bumpRouteMutationSeq(purpose);
        }
      }
      setRoutesMap(cleanupDeletedKeyGroup);
      setSavedRoutesMap(cleanupDeletedKeyGroup);
      clearAllRouteTestResults();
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

  // Model Routes Handlers (4A multi-key aware + 1B primary/fallback unified)
  const updateRouteProvider = (
    purpose: ModelPurpose,
    value: string,
    target: RouteSlotTarget = 'primary',
  ) => {
    bumpRouteMutationSeq(purpose);
    setRoutesMap((prev) => {
      const curr = prev[purpose] ?? createEmptyModelRoute(purpose);
      const slot = readRouteSlot(curr, target);
      const nextPid = value || null;
      if (nextPid === slot.providerId) {
        return prev;
      }
      // If a card without a visible fallback editor carried a broken/legacy fallback, drop it on primary edit.
      const baseRoute =
        target === 'primary' &&
        !PURPOSES_WITH_FALLBACK_EDITOR.has(purpose) &&
        inspectRouteBindingIssues(purpose, curr, providerById).hasHiddenFallbackIssue
          ? patchRouteSlot(curr, 'fallback', {
              providerId: null,
              providerName: null,
              keyId: null,
              keyLabel: null,
              modelId: null,
            })
          : curr;

      if (!nextPid) {
        return {
          ...prev,
          [purpose]: patchRouteSlot(baseRoute, target, {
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
      const isDecision = DECISION_PURPOSES.has(purpose);
      const isModelEligible = (modelId: string): boolean =>
        !isDecision || !prov || inferDecisionProtocolForModel(prov.protocol, modelId) !== null;
      const currModel = slot.modelId?.trim() || '';
      const currModelEligible = currModel.length > 0 && isModelEligible(currModel);
      const canCarryDecisionModel = Boolean(
        currModel &&
          prov &&
          inferDecisionProtocolForModel(prov.protocol, currModel) !== null &&
          (!isDecisionProtocol(prov.protocol) ||
            inferDecisionProtocolForModel('openai_chat', currModel) === prov.protocol),
      );

      if (enabledGroups.length >= 2) {
        const matchingGroups = currModelEligible
          ? enabledGroups.filter((g) => g.models.includes(currModel))
          : [];
        if (matchingGroups.length === 1) {
          return {
            ...prev,
            [purpose]: patchRouteSlot(baseRoute, target, {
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
            [purpose]: patchRouteSlot(baseRoute, target, {
              providerId: nextPid,
              providerName: provName,
              keyId: null,
              keyLabel: null,
              modelId: currModel,
            }),
          };
        }
        const firstGroupWithEligibleModel = enabledGroups
          .map((g) => ({
            group: g,
            firstModel: g.models.find(isModelEligible) ?? null,
          }))
          .find((item) => item.firstModel !== null);
        if (firstGroupWithEligibleModel) {
          return {
            ...prev,
            [purpose]: patchRouteSlot(baseRoute, target, {
              providerId: nextPid,
              providerName: provName,
              keyId: firstGroupWithEligibleModel.group.id,
              keyLabel: firstGroupWithEligibleModel.group.name,
              modelId: firstGroupWithEligibleModel.firstModel,
            }),
          };
        }
        const firstProvEligibleModel = prov?.models.find(isModelEligible) ?? null;
        return {
          ...prev,
          [purpose]: patchRouteSlot(baseRoute, target, {
            providerId: nextPid,
            providerName: provName,
            keyId: null,
            keyLabel: null,
            modelId:
              firstProvEligibleModel ??
              (isDecision ? (canCarryDecisionModel ? currModel : null) : slot.modelId ?? null),
          }),
        };
      }

      // Single-group / legacy provider: always clear stale keyId from previous provider
      const firstEligibleModel = prov?.models.find(isModelEligible) ?? null;
      const nextModel =
        currModelEligible && prov?.models.includes(currModel)
          ? currModel
          : firstEligibleModel ??
            (isDecision ? (canCarryDecisionModel ? currModel : null) : slot.modelId ?? null);
      return {
        ...prev,
        [purpose]: patchRouteSlot(baseRoute, target, {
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
    bumpRouteMutationSeq(purpose);
    setRoutesMap((prev) => {
      const curr = prev[purpose] ?? createEmptyModelRoute(purpose);
      const baseRoute =
        target === 'primary' &&
        !PURPOSES_WITH_FALLBACK_EDITOR.has(purpose) &&
        inspectRouteBindingIssues(purpose, curr, providerById).hasHiddenFallbackIssue
          ? patchRouteSlot(curr, 'fallback', {
              providerId: null,
              providerName: null,
              keyId: null,
              keyLabel: null,
              modelId: null,
            })
          : curr;
      const slot = readRouteSlot(baseRoute, target);
      const nextModel = value || null;
      const prov = slot.providerId ? providerById.get(slot.providerId) : undefined;
      const enabledGroups = getEnabledKeyGroups(prov);

      if (enabledGroups.length < 2) {
        return {
          ...prev,
          [purpose]: patchRouteSlot(baseRoute, target, {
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
          [purpose]: patchRouteSlot(baseRoute, target, {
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
          [purpose]: patchRouteSlot(baseRoute, target, {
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
          [purpose]: patchRouteSlot(baseRoute, target, {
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
        [purpose]: patchRouteSlot(baseRoute, target, {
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
    bumpRouteMutationSeq(purpose);
    setRoutesMap((prev) => {
      const curr = prev[purpose] ?? createEmptyModelRoute(purpose);
      const baseRoute =
        target === 'primary' &&
        !PURPOSES_WITH_FALLBACK_EDITOR.has(purpose) &&
        inspectRouteBindingIssues(purpose, curr, providerById).hasHiddenFallbackIssue
          ? patchRouteSlot(curr, 'fallback', {
              providerId: null,
              providerName: null,
              keyId: null,
              keyLabel: null,
              modelId: null,
            })
          : curr;
      const slot = readRouteSlot(baseRoute, target);
      const prov = slot.providerId ? providerById.get(slot.providerId) : undefined;
      const enabledGroups = getEnabledKeyGroups(prov);
      const matched = groupId ? enabledGroups.find((g) => g.id === groupId) : undefined;
      return {
        ...prev,
        [purpose]: patchRouteSlot(baseRoute, target, {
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
    bumpRouteMutationSeq(purpose);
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

  const updateRouteGeminiDisableSafety = (purpose: ModelPurpose, checked: boolean) => {
    bumpRouteMutationSeq(purpose);
    setRoutesMap((prev) => ({
      ...prev,
      [purpose]: {
        ...(prev[purpose] ?? createEmptyModelRoute(purpose)),
        params: { ...(prev[purpose]?.params ?? {}), gemini_disable_safety: checked },
      },
    }));
  };

  const clearRouteFallback = (purpose: ModelPurpose) => {
    bumpRouteMutationSeq(purpose);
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

  const clearRouteBinding = (purpose: ModelPurpose) => {
    bumpRouteMutationSeq(purpose);
    setRoutesMap((prev) => ({
      ...prev,
      [purpose]: {
        ...createEmptyModelRoute(purpose),
        params: prev[purpose]?.params ?? {},
      },
    }));
  };

  const validateRoutesForPurposes = (
    purposes: readonly ModelPurpose[],
  ): { error: string; focusChatMainTimeout?: boolean } | null => {
    for (const p of purposes) {
      const r = routesMap[p];
      const issues = inspectRouteBindingIssues(p, r, providerById);
      const label = getPurposeDisplayLabel(p);
      const fbLabel = getFallbackDisplayLabel(p);
      const isDecision = DECISION_PURPOSES.has(p);

      if (issues.primaryMissingProviderId) {
        return {
          error: `「${label}」引用的供应商（${issues.primaryMissingProviderId}）已不存在，请改选有效供应商或点击「一键清空」后再保存`,
        };
      }
      if (issues.primaryIncompatibleProvider) {
        return {
          error: isDecision
            ? `「${label}」不支持协议「${formatProtocolBadge(issues.primaryIncompatibleProvider.protocol)}」，请切换为专职决策供应商或通用协议供应商下的决策模型，或点击「一键清空」后再保存`
            : `「${label}」所选供应商「${issues.primaryIncompatibleProvider.name}」的协议不适用于此用途，请改选兼容供应商或点击「一键清空」后再保存`,
        };
      }
      if (issues.primaryIncompatibleDecisionModel) {
        const { provider, modelId } = issues.primaryIncompatibleDecisionModel;
        return {
          error:
            provider.protocol === 'gemini_native'
              ? `「${label}」所选模型「${modelId}」不是 Gemini Native 支持的决策模型（仅支持 gemini-decision-*），请切换为决策模型或专职决策供应商，或点击「一键清空」后再保存`
              : `「${label}」所选模型「${modelId}」不是决策模型，请切换为决策模型（如 gemini-decision-2 / jev-latest）或专职决策供应商，或点击「一键清空」后再保存`,
        };
      }
      if (isDecision && r?.provider_id?.trim() && !r?.model_id?.trim()) {
        const primaryProv = providerById.get(r.provider_id.trim());
        if (primaryProv && !isDecisionProtocol(primaryProv.protocol)) {
          return {
            error:
              primaryProv.protocol === 'gemini_native'
                ? `「${label}」选择了通用供应商「${primaryProv.name}」，请填写决策模型 ID（如 gemini-decision-2）或点击「一键清空」后再保存`
                : `「${label}」选择了通用供应商「${primaryProv.name}」，请填写决策模型 ID（如 gemini-decision-2 / jev-latest）或点击「一键清空」后再保存`,
          };
        }
      }
      if (issues.fallbackMissingProviderId) {
        return {
          error: `「${fbLabel}」引用的供应商（${issues.fallbackMissingProviderId}）已不存在，请改选有效供应商或点击「${PURPOSES_WITH_FALLBACK_EDITOR.has(p) ? '清空' : '一键清空'}」后再保存`,
        };
      }
      if (issues.fallbackIncompatibleProvider) {
        return {
          error: isDecision
            ? `「${label}」的回退模型不支持协议「${formatProtocolBadge(issues.fallbackIncompatibleProvider.protocol)}」，请点击「${PURPOSES_WITH_FALLBACK_EDITOR.has(p) ? '清空' : '一键清空'}」或切换决策供应商后再保存`
            : `「${fbLabel}」所选供应商「${issues.fallbackIncompatibleProvider.name}」的协议不适用于此用途，请改选或清空后再保存`,
        };
      }
      if (issues.fallbackIncompatibleDecisionModel) {
        const { provider, modelId } = issues.fallbackIncompatibleDecisionModel;
        return {
          error: `「${label}」的回退模型「${modelId}」（供应商「${provider.name}」）不是决策模型，请点击「${PURPOSES_WITH_FALLBACK_EDITOR.has(p) ? '清空' : '一键清空'}」或改选决策模型后再保存`,
        };
      }
      if (issues.fallbackIncomplete) {
        return {
          error: `「${fbLabel}」需同时选择供应商和模型 ID，或点击「${PURPOSES_WITH_FALLBACK_EDITOR.has(p) ? '清空' : '一键清空'}」取消配置`,
        };
      }
      if (p === 'chat_main' && !chatMainTimeoutValidation.ok) {
        return {
          error: chatMainTimeoutValidation.error,
          focusChatMainTimeout: true,
        };
      }
    }
    return null;
  };

  const buildRoutePayloadItem = (p: ModelPurpose): ModelRoute => {
    const r = routesMap[p];
    const pid = r?.provider_id?.trim() || null;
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
      !allowFallback || !fbPid || !r?.fallback_provider_key_id
        ? null
        : !fbHasKeyGroupsMeta ||
            fbProv!.key_groups!.some((g) => g.id === r.fallback_provider_key_id)
          ? r.fallback_provider_key_id
          : null;

    const baseParams = r?.params ?? {};
    const nextParams =
      p === 'chat_main' && chatMainTimeoutValidation.ok
        ? applyFirstTokenTimeoutToParams(baseParams, chatMainTimeoutValidation.value)
        : baseParams;

    return {
      purpose: p,
      provider_id: pid,
      provider_key_id: validKeyId,
      model_id: r?.model_id?.trim() || null,
      fallback_provider_id: fbPid,
      fallback_provider_key_id: validFbKeyId,
      fallback_model_id: fbMid,
      params: nextParams,
    };
  };

  const handleSaveRoutes = async () => {
    if (persistingRoutesRef.current || isPersistingRoutes || loadingProviders) return;
    const dirtyPurposes = dirtyRoutePurposes;
    const shouldSaveChatAssistPrompt = chatAssistPromptDirty;
    if (dirtyPurposes.length === 0 && !shouldSaveChatAssistPrompt) {
      pushToast({ type: 'info', message: '模型分配配置暂无未保存变更' });
      return;
    }
    if (dirtyPurposes.length > 0) {
      const validation = validateRoutesForPurposes(dirtyPurposes);
      if (validation) {
        if (validation.focusChatMainTimeout) {
          setChatMainTimeoutTouched(true);
          chatMainFirstTokenTimeoutInputRef.current?.focus();
        }
        pushToast({ type: 'error', code: 'VALIDATION_ERROR', message: validation.error });
        return;
      }
    }
    if (
      shouldSaveChatAssistPrompt &&
      chatAssistCustomPrompt.length > CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH
    ) {
      chatAssistCustomPromptRef.current?.focus();
      pushToast({
        type: 'error',
        code: 'VALIDATION_ERROR',
        message: `自定义扩写提示词不能超过 ${CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH} 字`,
      });
      return;
    }

    const snapshot =
      dirtyPurposes.length > 0 ? captureRouteSubmissionSnapshot(dirtyPurposes) : null;
    const payload =
      dirtyPurposes.length > 0 ? dirtyPurposes.map((p) => buildRoutePayloadItem(p)) : [];
    const promptSaveRev = chatAssistPromptRevRef.current;
    const submittedPreset = chatAssistPreset;
    const submittedCustomPrompt = chatAssistCustomPrompt;

    persistingRoutesRef.current = true;
    setSavingRoutes(true);
    let routesSaved = false;
    let promptSaved = false;
    try {
      if (payload.length > 0 && snapshot) {
        const updated = await api.updateModelRoutes(payload);
        mergeRoutesFromServerResponse(updated, snapshot);
        routesSaved = true;
      }
      if (shouldSaveChatAssistPrompt) {
        const updatedCfg = await api.updateSystemConfig({
          chat_assist_prompt_preset: submittedPreset,
          chat_assist_custom_prompt: submittedCustomPrompt,
        });
        const currentCfg = useAppStore.getState().systemConfig;
        const persistedPreset = normalizeChatAssistPreset(
          updatedCfg.chat_assist_prompt_preset ?? submittedPreset,
        );
        const persistedCustomPrompt =
          typeof updatedCfg.chat_assist_custom_prompt === 'string'
            ? updatedCfg.chat_assist_custom_prompt
            : submittedCustomPrompt;
        const nextCfg: SystemConfig = currentCfg
          ? {
              ...currentCfg,
              chat_assist_prompt_preset: persistedPreset,
              chat_assist_custom_prompt: persistedCustomPrompt,
            }
          : updatedCfg;
        if (hydratedSystemConfigOnceRef.current) {
          selfPatchedSystemConfigRef.current = nextCfg;
        }
        useAppStore.setState({ systemConfig: nextCfg });
        applyChatAssistPromptFieldState(
          reconcileChatAssistPromptAfterSave(
            chatAssistPromptFieldRef.current,
            {
              chat_assist_prompt_preset: persistedPreset,
              chat_assist_custom_prompt: persistedCustomPrompt,
            },
            {
              unchangedDuringSave: chatAssistPromptRevRef.current === promptSaveRev,
            },
          ),
        );
        promptSaved = true;
      }
      pushToast({
        type: 'success',
        message:
          routesSaved && promptSaved
            ? '模型分配与 AI 帮写提示词已保存'
            : promptSaved
              ? 'AI 帮写提示词已保存'
              : '模型分配配置已保存',
      });
    } catch (err) {
      if (routesSaved && !promptSaved) {
        pushApiError(err, '模型分配已保存，但保存 AI 帮写提示词失败');
      } else if (!routesSaved && shouldSaveChatAssistPrompt && payload.length === 0) {
        pushApiError(err, '保存 AI 帮写提示词失败');
      } else {
        pushApiError(err, '保存模型分配失败');
      }
    } finally {
      persistingRoutesRef.current = false;
      setSavingRoutes(false);
    }
  };

  const handleApplyUtilityDefault = async () => {
    if (persistingRoutesRef.current || isPersistingRoutes || loadingProviders) return;
    const util = routesMap.utility_default;
    if (!util?.provider_id?.trim() || !util?.model_id?.trim()) {
      pushToast({
        type: 'error',
        code: 'ERR_UTILITY_DEFAULT_UNCONFIGURED',
        message: '请先为「默认便宜小模型 (utility_default)」选择供应商与模型 ID',
      });
      return;
    }
    const utilValidation = validateRoutesForPurposes(['utility_default']);
    if (utilValidation) {
      pushToast({ type: 'error', code: 'VALIDATION_ERROR', message: utilValidation.error });
      return;
    }

    const utilDirty = isRoutePurposeDirty('utility_default');
    const utilSnapshot = captureRouteSubmissionSnapshot(['utility_default']);
    const textUtilitiesSnapshot = captureRouteSubmissionSnapshot(TEXT_UTILITY_PURPOSES);
    const applyAllSnapshot = captureRouteSubmissionSnapshot(UTILITY_APPLY_PURPOSES);

    persistingRoutesRef.current = true;
    setApplyingUtility(true);
    try {
      // Only persist utility_default itself when dirty; never validate or submit air_judge_a/b or other drafts.
      if (utilDirty) {
        const updatedUtil = await api.updateModelRoutes([
          buildRoutePayloadItem('utility_default'),
        ]);
        mergeRoutesFromServerResponse(updatedUtil, utilSnapshot);
      }
      const applied = await api.applyUtilityDefault();
      mergeRoutesFromServerResponse(applied, utilDirty ? textUtilitiesSnapshot : applyAllSnapshot);
      pushToast({
        type: 'success',
        message: `已将默认便宜小模型一键套用到全部 ${TEXT_UTILITY_COUNT} 项文本小功能（不含专职决策模型、向量化与重排）`,
      });
    } catch (err) {
      pushApiError(err, '一键套用默认便宜小模型失败');
    } finally {
      persistingRoutesRef.current = false;
      setApplyingUtility(false);
    }
  };

  // --- TAB 2: PROFILE & SCENES ---
  const nightUiFollowToggleId = useId();
  const nightUiFollowDescId = useId();
  const contextBridgeSummaryToggleId = useId();
  const contextBridgeSummaryDescId = useId();
  const contextMaxInputTokensId = useId();
  const contextMaxInputTokensDescId = useId();
  const contextMaxInputTokensErrorId = useId();
  const phoneCasualToggleId = useId();
  const phoneCasualDescId = useId();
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
  const contextMaxInputTokensInputRef = useRef<HTMLInputElement | null>(null);
  const selfPatchedSystemConfigRef = useRef<SystemConfig | null>(null);
  const hydratedSystemConfigOnceRef = useRef(false);
  const lastHydratedProfileCfgRef = useRef<SystemConfig | null>(null);
  const importantDatesRevRef = useRef(0);
  const holidayRevRef = useRef(0);
  const contextBridgeSummaryRevRef = useRef(0);
  const contextMaxInputTokensRevRef = useRef(0);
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
  const [phoneDebounceMs, setPhoneDebounceMs] = useState(DEFAULT_PHONE_DEBOUNCE_MS);
  const [phoneCasualMode, setPhoneCasualMode] = useState(true);
  const [historyMaxChars, setHistoryMaxChars] = useState(12000);
  const [worldbookMaxChars, setWorldbookMaxChars] = useState(2500);
  const [contextBridgeSummaryEnabled, setContextBridgeSummaryEnabled] = useState(true);
  const [savedContextBridgeSummary, setSavedContextBridgeSummary] = useState(true);
  const [contextBridgeSummaryDirty, setContextBridgeSummaryDirty] = useState(false);
  const [contextMaxInputTokensInput, setContextMaxInputTokensInput] = useState(
    String(DEFAULT_CONTEXT_MAX_INPUT_TOKENS),
  );
  const [savedContextMaxInputTokens, setSavedContextMaxInputTokens] = useState(
    DEFAULT_CONTEXT_MAX_INPUT_TOKENS,
  );
  const [contextMaxInputTokensBadInput, setContextMaxInputTokensBadInput] = useState(false);
  const [contextMaxInputTokensTouched, setContextMaxInputTokensTouched] = useState(false);
  const [contextMaxInputTokensDirty, setContextMaxInputTokensDirty] = useState(false);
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

  // Holiday overrides (调休覆盖)
  const holidayDateInputId = useId();
  const holidayTypeSelectId = useId();
  const holidayNameInputId = useId();
  const [holidayRows, setHolidayRows] = useState<HolidayOverrideRow[]>([]);
  const [holidayDirty, setHolidayDirty] = useState(false);
  const [savingHolidays, setSavingHolidays] = useState(false);
  const [newHolidayDate, setNewHolidayDate] = useState('');
  const [newHolidayType, setNewHolidayType] = useState<HolidayDayType>('holiday');
  const [newHolidayName, setNewHolidayName] = useState('');
  const [holidayError, setHolidayError] = useState<string | null>(null);

  const importantDatesDirtyRef = useRef(importantDatesDirty);
  importantDatesDirtyRef.current = importantDatesDirty;
  const holidayDirtyRef = useRef(holidayDirty);
  holidayDirtyRef.current = holidayDirty;
  const contextCompressionFieldRef = useRef<ContextCompressionFieldState>({
    contextBridgeSummaryEnabled,
    savedContextBridgeSummary,
    contextBridgeSummaryDirty,
    contextMaxInputTokensInput,
    contextMaxInputTokensBadInput,
    contextMaxInputTokensTouched,
    savedContextMaxInputTokens,
    contextMaxInputTokensDirty,
  });
  contextCompressionFieldRef.current = {
    contextBridgeSummaryEnabled,
    savedContextBridgeSummary,
    contextBridgeSummaryDirty,
    contextMaxInputTokensInput,
    contextMaxInputTokensBadInput,
    contextMaxInputTokensTouched,
    savedContextMaxInputTokens,
    contextMaxInputTokensDirty,
  };
  const profileDraftRef = useRef({
    userName,
    userDesc,
    userAppearanceTags,
    filterEnglishCot,
    phoneDebounceEnabled,
    phoneDebounceMs,
    phoneCasualMode,
    historyMaxChars,
    worldbookMaxChars,
    sleepGateEnabled,
    multiCharReplyMode,
    airMaxBotChain,
    airAllowBanter,
    airFollowupMode,
  });
  profileDraftRef.current = {
    userName,
    userDesc,
    userAppearanceTags,
    filterEnglishCot,
    phoneDebounceEnabled,
    phoneDebounceMs,
    phoneCasualMode,
    historyMaxChars,
    worldbookMaxChars,
    sleepGateEnabled,
    multiCharReplyMode,
    airMaxBotChain,
    airAllowBanter,
    airFollowupMode,
  };

  const applyContextCompressionFieldState = useCallback(
    (next: ContextCompressionFieldState) => {
      contextCompressionFieldRef.current = next;
      setContextBridgeSummaryEnabled(next.contextBridgeSummaryEnabled);
      setSavedContextBridgeSummary(next.savedContextBridgeSummary);
      setContextBridgeSummaryDirty(next.contextBridgeSummaryDirty);
      setContextMaxInputTokensInput(next.contextMaxInputTokensInput);
      setContextMaxInputTokensBadInput(next.contextMaxInputTokensBadInput);
      setContextMaxInputTokensTouched(next.contextMaxInputTokensTouched);
      setSavedContextMaxInputTokens(next.savedContextMaxInputTokens);
      setContextMaxInputTokensDirty(next.contextMaxInputTokensDirty);
    },
    [],
  );

  const handleContextBridgeSummaryChange = useCallback(
    (nextValue: boolean) => {
      contextBridgeSummaryRevRef.current += 1;
      const serverBaseline =
        useAppStore.getState().systemConfig?.context_bridge_summary_enabled;
      applyContextCompressionFieldState(
        updateContextBridgeSummaryField(
          contextCompressionFieldRef.current,
          nextValue,
          serverBaseline,
        ),
      );
    },
    [applyContextCompressionFieldState],
  );

  const handleContextMaxInputTokensChange = useCallback(
    (nextRaw: string, badInput: boolean) => {
      contextMaxInputTokensRevRef.current += 1;
      const serverBaseline =
        useAppStore.getState().systemConfig?.context_max_input_tokens;
      applyContextCompressionFieldState(
        updateContextMaxInputTokensField(
          contextCompressionFieldRef.current,
          nextRaw,
          badInput,
          serverBaseline,
        ),
      );
    },
    [applyContextCompressionFieldState],
  );

  // C2 Account Security & Sessions
  const oldPwdId = useId();
  const newPwdId = useId();
  const newPwdHintId = useId();
  const confirmPwdId = useId();
  const revokeOthersId = useId();
  const securityCardRef = useRef<HTMLElement | null>(null);
  const oldPasswordInputRef = useRef<HTMLInputElement | null>(null);

  const [isDefaultPassword, setIsDefaultPassword] = useState(false);
  const [oldPassword, setOldPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showOldPassword, setShowOldPassword] = useState(false);
  const [showNewPassword, setShowNewPassword] = useState(false);
  const [revokeOtherSessions, setRevokeOtherSessions] = useState(true);
  const [changingPassword, setChangingPassword] = useState(false);
  const [passwordFormError, setPasswordFormError] = useState<string | null>(null);

  const [authSessions, setAuthSessions] = useState<AuthSessionItem[]>([]);
  const [loadingSessions, setLoadingSessions] = useState(false);
  const [revokingSessionId, setRevokingSessionId] = useState<string | null>(null);

  // C1 Instance Storage & Maintenance Status
  const [storageStatus, setStorageStatus] = useState<StorageStatusResponse | null>(null);
  const [loadingStorage, setLoadingStorage] = useState(false);
  const [storageError, setStorageError] = useState<string | null>(null);

  const refreshAuthStatus = useCallback(async () => {
    try {
      const me = await api.authMe();
      setIsDefaultPassword(Boolean(me.is_default_password));
    } catch {
      // ignore non-fatal auth status check
    }
  }, []);

  const fetchAuthSessions = useCallback(async () => {
    setLoadingSessions(true);
    try {
      const res = await api.listAuthSessions();
      setAuthSessions(res.sessions);
    } catch (err) {
      pushApiError(err, '加载已登录设备列表失败');
    } finally {
      setLoadingSessions(false);
    }
  }, [pushApiError]);

  const fetchStorageStatus = useCallback(async () => {
    setLoadingStorage(true);
    setStorageError(null);
    try {
      const res = await api.getStorageStatus();
      setStorageStatus(res);
    } catch (err) {
      setStorageError(err instanceof Error ? err.message : '加载存储状态失败');
    } finally {
      setLoadingStorage(false);
    }
  }, []);

  useEffect(() => {
    void refreshAuthStatus();
  }, [refreshAuthStatus]);

  useEffect(() => {
    if (activeTab !== 'profile') return;
    void fetchAuthSessions();
    void fetchStorageStatus();
  }, [activeTab, fetchAuthSessions, fetchStorageStatus]);

  const handleJumpToPasswordForm = () => {
    if (activeTab !== 'profile') {
      handleTabChange('profile');
    }
    window.setTimeout(() => {
      const reduced =
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      securityCardRef.current?.scrollIntoView({
        behavior: reduced ? 'auto' : 'smooth',
        block: 'start',
      });
      oldPasswordInputRef.current?.focus();
    }, 80);
  };

  const handleChangePasswordSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (changingPassword) return;
    setPasswordFormError(null);

    if (!oldPassword) {
      setPasswordFormError('请输入当前登录密码');
      return;
    }
    if (newPassword.length < 8) {
      setPasswordFormError('新密码长度至少需要 8 位');
      return;
    }
    if (newPassword === 'rp-town-dev') {
      setPasswordFormError('不可继续使用默认弱口令 rp-town-dev');
      return;
    }
    if (newPassword === oldPassword) {
      setPasswordFormError('新密码不能与当前密码相同');
      return;
    }
    if (newPassword !== confirmPassword) {
      setPasswordFormError('两次输入的新密码不一致');
      return;
    }

    setChangingPassword(true);
    try {
      const res = await api.changePassword({
        old_password: oldPassword,
        new_password: newPassword,
        revoke_other_sessions: revokeOtherSessions,
      });
      setOldPassword('');
      setNewPassword('');
      setConfirmPassword('');
      setShowOldPassword(false);
      setShowNewPassword(false);
      setIsDefaultPassword(Boolean(res.is_default_password));
      await Promise.all([refreshAuthStatus(), fetchAuthSessions()]);
      const revokedText =
        typeof res.revoked_sessions_count === 'number' && res.revoked_sessions_count > 0
          ? `，并已下线 ${res.revoked_sessions_count} 台其他设备`
          : '';
      pushToast({
        type: 'success',
        message: `登录密码已更新${revokedText}`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : '修改密码失败';
      setPasswordFormError(msg);
      pushApiError(err, '修改密码失败');
    } finally {
      setChangingPassword(false);
    }
  };

  const executeRevokeAuthSession = async (session: AuthSessionItem) => {
    if (revokingSessionId) return;
    setRevokingSessionId(session.id);
    try {
      await api.revokeAuthSession(session.id);
      setAuthSessions((prev) => prev.filter((s) => s.id !== session.id));
      pushToast({
        type: 'success',
        message: `已将设备「${session.device_name || session.device_type}」踢下线`,
      });
    } catch (err) {
      pushApiError(err, '下线设备失败');
    } finally {
      setRevokingSessionId(null);
    }
  };

  const handleAddHolidayOverride = () => {
    const cleanDate = newHolidayDate.trim();
    if (!ISO_DATE_RE.test(cleanDate)) {
      setHolidayError('请选择有效日期（YYYY-MM-DD）');
      return;
    }
    if (holidayRows.length >= MAX_HOLIDAY_OVERRIDES && !holidayRows.some((r) => r.date === cleanDate)) {
      setHolidayError(`最多支持配置 ${MAX_HOLIDAY_OVERRIDES} 条节假日调休覆盖`);
      return;
    }
    holidayRevRef.current += 1;
    setHolidayRows((prev) => {
      const filtered = prev.filter((r) => r.date !== cleanDate);
      return [...filtered, { date: cleanDate, dayType: newHolidayType, name: newHolidayName }].toSorted(
        (a, b) => a.date.localeCompare(b.date),
      );
    });
    setHolidayDirty(true);
    setNewHolidayDate('');
    setNewHolidayName('');
    setHolidayError(null);
  };

  const handleRemoveHolidayOverride = (date: string) => {
    holidayRevRef.current += 1;
    setHolidayRows((prev) => prev.filter((r) => r.date !== date));
    setHolidayDirty(true);
  };

  const handleSaveHolidayOverrides = async () => {
    if (savingHolidays) return;
    setSavingHolidays(true);
    const saveRev = holidayRevRef.current;
    const serialized = serializeHolidayOverrideRows(holidayRows);
    try {
      const updatedCfg = await api.updateSystemConfig({
        holiday_overrides: serialized,
      });
      const savedOverrides = updatedCfg.holiday_overrides ?? serialized;
      const savedRows = parseHolidayOverridesToRows(savedOverrides);
      const currentCfg = useAppStore.getState().systemConfig;
      const nextCfg: SystemConfig = currentCfg
        ? { ...currentCfg, holiday_overrides: savedOverrides }
        : updatedCfg;
      selfPatchedSystemConfigRef.current = nextCfg;
      useAppStore.setState({ systemConfig: nextCfg });
      if (holidayRevRef.current === saveRev) {
        setHolidayRows(savedRows);
        setHolidayDirty(false);
      }
      pushToast({
        type: 'success',
        message: `节假日调休覆盖已保存（共 ${savedRows.length} 条）`,
      });
    } catch (err) {
      pushApiError(err, '保存节假日调休覆盖失败');
    } finally {
      setSavingHolidays(false);
    }
  };

  useEffect(() => {
    if (!systemConfig) return;
    if (systemConfig === selfPatchedSystemConfigRef.current) {
      return;
    }
    selfPatchedSystemConfigRef.current = null;
    const isFirstHydration = !hydratedSystemConfigOnceRef.current;
    const prevProfileCfg = lastHydratedProfileCfgRef.current;
    const curDraft = profileDraftRef.current;
    let isProfileDirty = false;
    if (!isFirstHydration && prevProfileCfg) {
      const prevMode: MultiCharReplyMode =
        prevProfileCfg.multi_char_reply_mode === 'parallel' ? 'parallel' : 'serial';
      const prevRelay = normalizeAirRelayConfig(
        prevProfileCfg as unknown as Record<string, unknown>,
      );
      isProfileDirty =
        curDraft.userName !== (prevProfileCfg.user_persona?.name ?? '') ||
        curDraft.userDesc !== (prevProfileCfg.user_persona?.description ?? '') ||
        curDraft.userAppearanceTags !== (prevProfileCfg.user_persona?.appearance_tags ?? '') ||
        curDraft.filterEnglishCot !== Boolean(prevProfileCfg.aether_filter_english_cot) ||
        curDraft.phoneDebounceEnabled !== Boolean(prevProfileCfg.phone_debounce_enabled) ||
        curDraft.phoneDebounceMs !== Number(prevProfileCfg.phone_debounce_ms ?? DEFAULT_PHONE_DEBOUNCE_MS) ||
        curDraft.phoneCasualMode !== (prevProfileCfg.phone_casual_mode ?? true) ||
        curDraft.historyMaxChars !== Number(prevProfileCfg.history_max_chars ?? 12000) ||
        curDraft.worldbookMaxChars !== Number(prevProfileCfg.worldbook_max_chars ?? 2500) ||
        curDraft.sleepGateEnabled !== Boolean(prevProfileCfg.sleep_gate_enabled) ||
        curDraft.multiCharReplyMode !== prevMode ||
        curDraft.airMaxBotChain !== prevRelay.air_max_bot_chain ||
        curDraft.airAllowBanter !== prevRelay.air_allow_banter ||
        curDraft.airFollowupMode !== prevRelay.air_followup_mode;
    }

    setUserRefImageUrl(systemConfig.user_persona?.ref_image_url ?? null);
    if (!isProfileDirty) {
      setUserName(systemConfig.user_persona?.name ?? '');
      setUserDesc(systemConfig.user_persona?.description ?? '');
      setUserAppearanceTags(systemConfig.user_persona?.appearance_tags ?? '');
      setFilterEnglishCot(Boolean(systemConfig.aether_filter_english_cot));
      setPhoneDebounceEnabled(Boolean(systemConfig.phone_debounce_enabled));
      setPhoneDebounceMs(Number(systemConfig.phone_debounce_ms ?? DEFAULT_PHONE_DEBOUNCE_MS));
      setPhoneCasualMode(systemConfig.phone_casual_mode ?? true);
      setHistoryMaxChars(Number(systemConfig.history_max_chars ?? 12000));
      setWorldbookMaxChars(Number(systemConfig.worldbook_max_chars ?? 2500));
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
      lastHydratedProfileCfgRef.current = systemConfig;
    }

    // Independent field-level hydration for context compression settings so editing user bio/persona
    // never blocks remote updates to untouched context settings (and never causes stale overwrites).
    applyContextCompressionFieldState(
      reconcileContextCompressionHydration(
        contextCompressionFieldRef.current,
        systemConfig,
        isFirstHydration,
      ),
    );

    // Independent field-level hydration for Tab 1 chat assist prompt config so Tab 2 profile edits
    // never lock Tab 1 prompt sync, and unsaved Tab 1 edits are never clobbered.
    applyChatAssistPromptFieldState(
      reconcileChatAssistPromptHydration(
        chatAssistPromptFieldRef.current,
        systemConfig,
        isFirstHydration,
      ),
    );

    if (isFirstHydration || !importantDatesDirtyRef.current) {
      setImportantDates(
        Array.isArray(systemConfig.important_dates)
          ? systemConfig.important_dates.map((item) => ({ ...item }))
          : [],
      );
      setImportantDatesDirty(false);
    }

    if (isFirstHydration || !holidayDirtyRef.current) {
      setHolidayRows(parseHolidayOverridesToRows(systemConfig.holiday_overrides));
      setHolidayDirty(false);
    }

    hydratedSystemConfigOnceRef.current = true;
  }, [systemConfig, applyContextCompressionFieldState, applyChatAssistPromptFieldState]);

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
    importantDatesRevRef.current += 1;
    setImportantDates((prev) => [...prev, nextItem]);
    setImportantDatesDirty(true);
    setNewDateTitle('');
    setNewDateNote('');
    setNewDateError(null);
  };

  const handleRemoveImportantDate = (index: number) => {
    importantDatesRevRef.current += 1;
    setImportantDates((prev) => prev.filter((_, idx) => idx !== index));
    setImportantDatesDirty(true);
  };

  const handleSaveImportantDates = async () => {
    if (savingImportantDates) return;
    setSavingImportantDates(true);
    const saveRev = importantDatesRevRef.current;
    const serialized = serializeImportantDates(importantDates);
    try {
      const updatedCfg = await api.updateSystemConfig({
        important_dates: serialized,
      });
      const savedDates = Array.isArray(updatedCfg.important_dates)
        ? updatedCfg.important_dates.map((item) => ({ ...item }))
        : serialized;
      const currentCfg = useAppStore.getState().systemConfig;
      const nextCfg: SystemConfig = currentCfg
        ? { ...currentCfg, important_dates: savedDates }
        : updatedCfg;
      selfPatchedSystemConfigRef.current = nextCfg;
      useAppStore.setState({ systemConfig: nextCfg });
      if (importantDatesRevRef.current === saveRev) {
        setImportantDates(savedDates);
        setImportantDatesDirty(false);
      }
      pushToast({
        type: 'success',
        message: `小镇日历纪念日已保存（共 ${savedDates.length} 条），潮汐晨报与日程将立即感知`,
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

  const contextMaxInputTokensValidation = useMemo(
    () =>
      validateContextMaxInputTokensInput(
        contextMaxInputTokensInput,
        contextMaxInputTokensBadInput,
      ),
    [contextMaxInputTokensInput, contextMaxInputTokensBadInput],
  );
  const showContextMaxInputTokensError =
    !contextMaxInputTokensValidation.ok &&
    (contextMaxInputTokensTouched || contextMaxInputTokensBadInput);
  const showContextMaxInputTokensReset =
    contextMaxInputTokensBadInput ||
    !contextMaxInputTokensValidation.ok ||
    contextMaxInputTokensValidation.value !== DEFAULT_CONTEXT_MAX_INPUT_TOKENS;
  const contextMaxInputTokensDescribedBy = showContextMaxInputTokensError
    ? `${contextMaxInputTokensDescId} ${contextMaxInputTokensErrorId}`
    : contextMaxInputTokensDescId;

  const activeWorldThemeMeta = useMemo(
    () => getWorldThemeMeta(activeWorld?.theme_key),
    [activeWorld?.theme_key],
  );
  const nightUiFollowStatusText = useMemo(() => {
    const todLabelMap: Record<TimeOfDay, string> = {
      morning: '清晨',
      afternoon: '午后',
      dusk: '黄昏',
      night: '深夜',
    };
    if (activeWorldThemeMeta.isDark) {
      return `当前世界「${activeWorldThemeMeta.name}」使用专属深色皮肤，全天保持深色；切回「暖纸绘本 / 青山水墨」世界后按天色生效`;
    }
    const todLabel = todLabelMap[effectiveTod];
    const todSourceHint = todChoice !== 'auto' ? '（手动指定）' : '';
    const nightPaletteLabel =
      activeWorldThemeMeta.key === 'ink_wash' ? '月夜青墨深色' : '护眼暖夜色';
    if (effectiveTod === 'night') {
      return nightUiFollowEnabled
        ? `当前天色：${todLabel}${todSourceHint} · 已自动切换${nightPaletteLabel}`
        : `当前天色：${todLabel}${todSourceHint} · 已关闭自动联动，继续保持浅色界面`;
    }
    return nightUiFollowEnabled
      ? `当前天色：${todLabel}${todSourceHint} · 入夜后将自动切换${nightPaletteLabel}`
      : `当前天色：${todLabel}${todSourceHint} · 入夜后仍保持浅色界面`;
  }, [activeWorldThemeMeta, effectiveTod, todChoice, nightUiFollowEnabled]);

  const profilePrefsDirty = useMemo(() => {
    if (!systemConfig) return false;
    const contextBridgeDirty =
      contextBridgeSummaryDirty ||
      contextBridgeSummaryEnabled !== savedContextBridgeSummary;
    const contextMaxTokensDirty =
      contextMaxInputTokensDirty ||
      contextMaxInputTokensBadInput ||
      !contextMaxInputTokensValidation.ok ||
      contextMaxInputTokensValidation.value !== savedContextMaxInputTokens;
    return (
      filterEnglishCot !== Boolean(systemConfig.aether_filter_english_cot) ||
      phoneDebounceEnabled !== Boolean(systemConfig.phone_debounce_enabled) ||
      phoneDebounceMs !== Number(systemConfig.phone_debounce_ms ?? DEFAULT_PHONE_DEBOUNCE_MS) ||
      phoneCasualMode !== (systemConfig.phone_casual_mode ?? true) ||
      historyMaxChars !== Number(systemConfig.history_max_chars ?? 12000) ||
      worldbookMaxChars !== Number(systemConfig.worldbook_max_chars ?? 2500) ||
      contextBridgeDirty ||
      contextMaxTokensDirty ||
      sleepGateEnabled !== Boolean(systemConfig.sleep_gate_enabled) ||
      multiCharPrefsDirty
    );
  }, [
    systemConfig,
    filterEnglishCot,
    phoneDebounceEnabled,
    phoneDebounceMs,
    phoneCasualMode,
    historyMaxChars,
    worldbookMaxChars,
    contextBridgeSummaryDirty,
    contextBridgeSummaryEnabled,
    savedContextBridgeSummary,
    contextMaxInputTokensDirty,
    contextMaxInputTokensBadInput,
    contextMaxInputTokensValidation,
    savedContextMaxInputTokens,
    sleepGateEnabled,
    multiCharPrefsDirty,
  ]);

  const handleResetProfilePrefs = useCallback(() => {
    if (!systemConfig) return;
    setFilterEnglishCot(Boolean(systemConfig.aether_filter_english_cot));
    setPhoneDebounceEnabled(Boolean(systemConfig.phone_debounce_enabled));
    setPhoneDebounceMs(Number(systemConfig.phone_debounce_ms ?? DEFAULT_PHONE_DEBOUNCE_MS));
    setPhoneCasualMode(systemConfig.phone_casual_mode ?? true);
    setHistoryMaxChars(Number(systemConfig.history_max_chars ?? 12000));
    setWorldbookMaxChars(Number(systemConfig.worldbook_max_chars ?? 2500));
    contextBridgeSummaryRevRef.current += 1;
    contextMaxInputTokensRevRef.current += 1;
    applyContextCompressionFieldState(resetContextCompressionToBaseline(systemConfig));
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
    // Sync hydrated baseline for reset preference fields while preserving any unsaved user_persona baseline.
    const prevBaseline = lastHydratedProfileCfgRef.current;
    lastHydratedProfileCfgRef.current = prevBaseline
      ? {
          ...systemConfig,
          user_persona: prevBaseline.user_persona,
        }
      : systemConfig;
  }, [systemConfig, applyContextCompressionFieldState]);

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
      if (lastHydratedProfileCfgRef.current) {
        lastHydratedProfileCfgRef.current = {
          ...lastHydratedProfileCfgRef.current,
          user_persona: {
            ...lastHydratedProfileCfgRef.current.user_persona,
            ref_image_asset_id: nextPersona.ref_image_asset_id ?? null,
            ref_image_etag: nextPersona.ref_image_etag ?? null,
            ref_image_url: nextPersona.ref_image_url ?? null,
            ...(options?.syncPersistedAppearanceTags
              ? { appearance_tags: nextPersona.appearance_tags ?? '' }
              : {}),
          },
        };
      }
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
    const contextCompressionPatchResult = buildContextCompressionPatch(
      contextCompressionFieldRef.current,
    );
    if (!contextCompressionPatchResult.ok) {
      setContextMaxInputTokensTouched(true);
      contextMaxInputTokensInputRef.current?.focus();
      pushToast({
        type: 'error',
        code: 'ERR_INVALID_CONFIG',
        message: contextCompressionPatchResult.error,
      });
      return;
    }
    profileMutationInFlightRef.current = true;
    setSavingProfile(true);
    const includeImportantDates = importantDatesDirty;
    const datesSaveRev = importantDatesRevRef.current;
    const bridgeSummarySaveRev = contextBridgeSummaryRevRef.current;
    const maxTokensSaveRev = contextMaxInputTokensRevRef.current;
    const serializedDates = includeImportantDates
      ? serializeImportantDates(importantDates)
      : undefined;
    try {
      const updatedCfg = await api.updateSystemConfig({
        user_persona: {
          name: userName,
          description: userDesc,
          appearance_tags: userAppearanceTags,
        },
        aether_filter_english_cot: filterEnglishCot,
        phone_debounce_enabled: phoneDebounceEnabled,
        phone_debounce_ms: Math.max(
          200,
          Math.min(10000, Number(phoneDebounceMs) || DEFAULT_PHONE_DEBOUNCE_MS),
        ),
        phone_casual_mode: phoneCasualMode,
        history_max_chars: Math.max(500, Math.min(100000, Number(historyMaxChars) || 12000)),
        worldbook_max_chars: Math.max(500, Math.min(100000, Number(worldbookMaxChars) || 2500)),
        ...contextCompressionPatchResult.patch,
        sleep_gate_enabled: sleepGateEnabled,
        multi_char_reply_mode: multiCharReplyMode,
        air_max_bot_chain: airMaxBotChain,
        air_allow_banter: airAllowBanter,
        air_followup_mode: airFollowupMode,
        ...(includeImportantDates ? { important_dates: serializedDates } : {}),
      });
      const currentCfg = useAppStore.getState().systemConfig;
      const persistedBridgeSummary =
        updatedCfg.context_bridge_summary_enabled ??
        (contextCompressionPatchResult.includeBridgeSummary
          ? contextBridgeSummaryEnabled
          : (currentCfg?.context_bridge_summary_enabled ?? savedContextBridgeSummary));
      const persistedMaxTokens =
        updatedCfg.context_max_input_tokens ??
        (contextCompressionPatchResult.includeMaxInputTokens
          ? contextCompressionPatchResult.validatedMaxInputTokens
          : (currentCfg?.context_max_input_tokens ?? savedContextMaxInputTokens));
      const nextCfg: SystemConfig = currentCfg
        ? {
            ...currentCfg,
            user_persona: {
              ...currentCfg.user_persona,
              ...updatedCfg.user_persona,
            },
            aether_filter_english_cot: updatedCfg.aether_filter_english_cot,
            phone_debounce_enabled: updatedCfg.phone_debounce_enabled,
            phone_debounce_ms: updatedCfg.phone_debounce_ms,
            phone_casual_mode: updatedCfg.phone_casual_mode ?? phoneCasualMode,
            history_max_chars: updatedCfg.history_max_chars,
            worldbook_max_chars: updatedCfg.worldbook_max_chars,
            context_bridge_summary_enabled: persistedBridgeSummary,
            context_max_input_tokens: persistedMaxTokens,
            sleep_gate_enabled: updatedCfg.sleep_gate_enabled,
            multi_char_reply_mode: updatedCfg.multi_char_reply_mode,
            air_max_bot_chain: updatedCfg.air_max_bot_chain,
            air_allow_banter: updatedCfg.air_allow_banter,
            air_followup_mode: updatedCfg.air_followup_mode,
            ...(includeImportantDates ? { important_dates: updatedCfg.important_dates } : {}),
          }
        : updatedCfg;
      selfPatchedSystemConfigRef.current = nextCfg;
      useAppStore.setState({ systemConfig: nextCfg });

      setUserName(nextCfg.user_persona?.name ?? '');
      setUserDesc(nextCfg.user_persona?.description ?? '');
      setUserAppearanceTags(nextCfg.user_persona?.appearance_tags ?? '');
      setUserRefImageUrl(nextCfg.user_persona?.ref_image_url ?? null);
      setFilterEnglishCot(Boolean(nextCfg.aether_filter_english_cot));
      setPhoneDebounceEnabled(Boolean(nextCfg.phone_debounce_enabled));
      setPhoneDebounceMs(Number(nextCfg.phone_debounce_ms ?? DEFAULT_PHONE_DEBOUNCE_MS));
      setPhoneCasualMode(nextCfg.phone_casual_mode ?? true);
      setHistoryMaxChars(Number(nextCfg.history_max_chars ?? 12000));
      setWorldbookMaxChars(Number(nextCfg.worldbook_max_chars ?? 2500));

      applyContextCompressionFieldState(
        reconcileContextCompressionAfterSave(
          contextCompressionFieldRef.current,
          {
            context_bridge_summary_enabled: persistedBridgeSummary,
            context_max_input_tokens: persistedMaxTokens,
          },
          {
            bridgeSummaryUnchangedDuringSave:
              contextBridgeSummaryRevRef.current === bridgeSummarySaveRev,
            maxInputTokensUnchangedDuringSave:
              contextMaxInputTokensRevRef.current === maxTokensSaveRev,
          },
        ),
      );

      setSleepGateEnabled(Boolean(nextCfg.sleep_gate_enabled));
      setMultiCharReplyMode(
        nextCfg.multi_char_reply_mode === 'parallel' ? 'parallel' : 'serial',
      );
      const normalizedRelay = normalizeAirRelayConfig(
        nextCfg as unknown as Record<string, unknown>,
      );
      setAirMaxBotChain(normalizedRelay.air_max_bot_chain);
      setAirAllowBanter(normalizedRelay.air_allow_banter);
      setAirFollowupMode(normalizedRelay.air_followup_mode);
      lastHydratedProfileCfgRef.current = nextCfg;

      if (includeImportantDates && importantDatesRevRef.current === datesSaveRev) {
        setImportantDates(
          Array.isArray(nextCfg.important_dates)
            ? nextCfg.important_dates.map((item) => ({ ...item }))
            : [],
        );
        setImportantDatesDirty(false);
      }
      setUserRefNotice(null);
      pushToast({ type: 'success', message: '我的资料与对话偏好已保存' });
    } catch (err) {
      pushApiError(err, '保存资料与偏好失败');
    } finally {
      profileMutationInFlightRef.current = false;
      setSavingProfile(false);
    }
  };

  const renderRouteTestAction = (purpose: 'decision_default' | 'air_judge_a' | 'air_judge_b') => {
    const ownRoute = routesMap[purpose];
    const ownConfigured = Boolean(ownRoute?.provider_id?.trim() && ownRoute?.model_id?.trim());
    const inheritedConfigured =
      purpose !== 'decision_default' &&
      !ownRoute?.provider_id?.trim() &&
      !ownRoute?.model_id?.trim() &&
      Boolean(
        routesMap.decision_default?.provider_id?.trim() &&
          routesMap.decision_default?.model_id?.trim(),
      );
    const canTest = ownConfigured || inheritedConfigured;
    const testState = routeTests[purpose];
    const isTesting = testState?.status === 'testing';
    const buttonTitle = !canTest
      ? purpose === 'decision_default'
        ? '请先选择供应商并填写决策模型 ID'
        : '请先配置默认决策模型，或在此处填写覆盖模型'
      : inheritedConfigured
        ? '实测当前继承的默认决策模型草稿（无需先保存）'
        : '直接实测当前草稿连通性（无需先保存）';

    return (
      <button
        type="button"
        data-testid={`route-test-btn-${purpose}`}
        disabled={isTesting || loadingProviders || !canTest}
        aria-busy={isTesting || undefined}
        title={buttonTitle}
        onClick={() => void handleTestModelRoute(purpose)}
        className="shrink-0 inline-flex items-center gap-1.5 min-h-[32px] pointer-coarse:min-h-11 px-3 py-1.5 rounded-xl bg-[#ECF7F4] hover:bg-[#DDF0EB] border border-[#BDE0D6] text-xs font-medium text-[#1E5A50] disabled:opacity-45 disabled:cursor-not-allowed motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2F6F62] cursor-pointer"
      >
        {isTesting ? (
          <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
        ) : (
          <PlugZap className="w-3.5 h-3.5" aria-hidden="true" />
        )}
        <span>{isTesting ? '测试中…' : '测试连通'}</span>
      </button>
    );
  };

  const renderRouteTestFeedback = (
    purpose: 'decision_default' | 'air_judge_a' | 'air_judge_b',
  ) => {
    const testState = routeTests[purpose];
    if (!testState) return null;

    if (testState.status === 'testing') {
      return (
        <div
          role="status"
          aria-live="polite"
          data-testid={`route-test-result-${purpose}`}
          className="inline-flex items-center gap-1.5 text-[11px] text-[#5C5048]"
        >
          <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#2F6F62]" aria-hidden="true" />
          <span>正在向决策端点发送轻量探针…</span>
        </div>
      );
    }

    const { result } = testState;
    if (result.ok) {
      const endpointText =
        typeof result.endpoint_url === 'string' && result.endpoint_url.trim()
          ? redactDiagnosticText(result.endpoint_url.trim())
          : null;
      const warningText = extractModelTestWarning(result);
      return (
        <div
          role="status"
          aria-live="polite"
          data-testid={`route-test-result-${purpose}`}
          className="rounded-xl bg-[#ECF4EE] border border-[#C9E0CF] px-3 py-2 text-[11px] text-[#2F543E] space-y-1.5 min-w-0"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold tabular-nums break-words">
              {formatRouteTestSuccessBadge(result)}
            </span>
            {result.protocol && (
              <span className="px-1.5 py-px rounded bg-white/80 border border-[#C9E0CF] font-mono text-[10px] text-[#1E5A50] shrink-0">
                {result.protocol}
              </span>
            )}
          </div>
          {warningText && (
            <div
              data-testid={`route-test-warning-${purpose}`}
              className="flex items-start gap-1.5 rounded-lg bg-[#FEF6E7] border border-[#ECC88B] px-2.5 py-1.5 text-[11px] leading-relaxed text-[#7C4612] break-words"
            >
              <AlertCircle
                className="w-3.5 h-3.5 text-[#B86A14] shrink-0 mt-0.5"
                aria-hidden="true"
              />
              <span>{warningText}</span>
            </div>
          )}
          {endpointText && (
            <p className="font-mono text-[10px] text-[#456B54] break-all leading-snug">
              端点：{endpointText}
            </p>
          )}
        </div>
      );
    }

    const diag = formatModelTestFailureDiagnostic(result);
    return (
      <div
        role="status"
        aria-live="polite"
        data-testid={`route-test-result-${purpose}`}
        className="rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] px-3 py-2.5 text-[11px] text-[#9E2F2A] space-y-1 min-w-0"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
            <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span className="font-semibold">连通测试失败</span>
            {diag.statusLabel && (
              <span className="px-1.5 py-px rounded bg-white/80 border border-[#F3C4C1] font-mono text-[10px] font-semibold tabular-nums">
                {diag.statusLabel}
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={() => void handleTestModelRoute(purpose)}
            className="px-2 py-0.5 rounded-lg bg-white/85 hover:bg-white border border-[#EAB7B3] text-[10px] font-medium text-[#9E2F2A] shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
          >
            重试
          </button>
        </div>
        <p className="leading-relaxed break-words whitespace-pre-wrap text-[#7E231F]">
          {diag.errorText}
        </p>
        {diag.endpointUrl && (
          <p className="font-mono text-[10px] text-[#8C4A46] break-all leading-snug">
            端点：{diag.endpointUrl}
          </p>
        )}
      </div>
    );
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
    const providerMismatchId = `${providerSelectId}-mismatch`;
    const isDecisionPurpose = DECISION_PURPOSES.has(purpose);
    const providerOptions = partitionProvidersForPurpose(providers, purpose, slot.providerId);
    const routeIssues = inspectRouteBindingIssues(purpose, route, providerById);
    const savedRouteIssues = inspectRouteBindingIssues(
      purpose,
      savedRoutesMap[purpose],
      providerById,
    );
    const slotMissingProviderId =
      target === 'fallback'
        ? routeIssues.fallbackMissingProviderId
        : routeIssues.primaryMissingProviderId;
    const includeIncompleteFallbackInNotice =
      target === 'fallback' ? savedRouteIssues.fallbackIncomplete : true;
    const invalidNoticeText = buildRouteInvalidNoticeText(
      purpose,
      target,
      routeIssues,
      includeIncompleteFallbackInNotice,
    );
    const showInvalidNotice = Boolean(invalidNoticeText);
    const hasSlotInvalidProvider = Boolean(slotMissingProviderId || providerOptions.mismatch);
    const invalidNoticeTestId =
      target === 'fallback'
        ? `route-fallback-invalid-notice-${purpose}`
        : isDecisionPurpose
          ? `route-legacy-decision-notice-${purpose}`
          : `route-invalid-binding-notice-${purpose}`;
    const clearInvalidTestId =
      target === 'fallback'
        ? `route-fallback-clear-legacy-${purpose}`
        : `route-clear-legacy-${purpose}`;
    const clearInvalidAriaLabel =
      target === 'fallback'
        ? `一键清空 ${getPurposeDisplayLabel(purpose)} 回退绑定`
        : `一键清空 ${getPurposeDisplayLabel(purpose)} 绑定`;

    const selectedProv = slot.providerId ? providerById.get(slot.providerId) : undefined;
    const savedModels = selectedProv?.models ?? [];
    const enabledKeyGroups = getEnabledKeyGroups(selectedProv);
    const isMultiKeyProvider = enabledKeyGroups.length >= 2;
    const isGeneralDecisionProvider = Boolean(
      isDecisionPurpose && selectedProv && !isDecisionProtocol(selectedProv.protocol),
    );
    const selectableModels =
      isGeneralDecisionProvider && selectedProv
        ? savedModels.filter((m) => inferDecisionProtocolForModel(selectedProv.protocol, m) !== null)
        : savedModels;
    const groupedOptions: ModelComboboxGroup[] | undefined = isMultiKeyProvider
      ? enabledKeyGroups.map((g) => ({
          groupId: g.id,
          groupLabel: g.name,
          options:
            isGeneralDecisionProvider && selectedProv
              ? g.models.filter(
                  (m) => inferDecisionProtocolForModel(selectedProv.protocol, m) !== null,
                )
              : g.models,
        }))
      : undefined;

    const trimmedModel = (slot.modelId ?? '').trim();
    const inferredDecisionProtocol =
      isDecisionPurpose && selectedProv && trimmedModel
        ? inferDecisionProtocolForModel(selectedProv.protocol, trimmedModel)
        : null;
    const crossProtocolDecisionEndpoint =
      isGeneralDecisionProvider && inferredDecisionProtocol
        ? getDecisionProtocolEndpointHint(inferredDecisionProtocol)
        : null;
    const hasSlotIncompatibleDecisionModel = Boolean(
      target === 'fallback'
        ? routeIssues.fallbackIncompatibleDecisionModel
        : routeIssues.primaryIncompatibleDecisionModel,
    );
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

    const modelCountHint = isGeneralDecisionProvider
      ? selectableModels.length > 0
        ? `${selectableModels.length} 个可用`
        : savedModels.length > 0
          ? '可手输'
          : null
      : savedModels.length > 0
        ? `已存 ${savedModels.length}`
        : null;
    const hasModelMetaBadges = Boolean(
      crossProtocolDecisionEndpoint || hasSlotIncompatibleDecisionModel || effectiveGroupBadge,
    );

    return (
      <>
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
            aria-invalid={hasSlotInvalidProvider ? 'true' : undefined}
            aria-describedby={showInvalidNotice ? providerMismatchId : undefined}
            onChange={(e) => updateRouteProvider(purpose, e.target.value, target)}
            className={`w-full px-3 py-2 rounded-xl border text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
              hasSlotInvalidProvider
                ? 'bg-[#FFFDF7] border-[#E0B973]'
                : 'bg-[#FAF7F2] border-[#E8E0D5]'
            }`}
          >
            <option value="">
              {target === 'fallback'
                ? '（不启用回退）'
                : purpose === 'decision_default'
                  ? '（未分配 · 退回 0ms 本地规则 / 文本兜底）'
                  : isDecisionPurpose
                    ? '（留空 · 自动继承默认决策模型）'
                    : purpose === 'chat_assist'
                      ? '（留空 · 自动回落默认小模型或主对话模型）'
                      : '（未分配）'}
            </option>
            {slotMissingProviderId && (
              <option value={slotMissingProviderId}>
                {target === 'fallback' && route.fallback_provider_name
                  ? `${route.fallback_provider_name}（供应商已不存在，请改选或清空）`
                  : `已失效供应商 (${slotMissingProviderId})（请改选或清空）`}
              </option>
            )}
            {providerOptions.mismatch && (
              <option value={providerOptions.mismatch.id}>
                {formatProviderOptionLabel(providerOptions.mismatch)}
                {isDecisionPurpose ? '（协议不支持决策，请改选或清空）' : '（协议不匹配，请改选或清空）'}
              </option>
            )}
            {providerOptions.groups.map((group) => {
              const options = group.providers.map((p) => {
                const decisionCount =
                  isDecisionPurpose && group.key === 'compatible'
                    ? getProviderDecisionModels(p).length
                    : 0;
                return (
                  <option key={p.id} value={p.id}>
                    {formatProviderOptionLabel(p)}
                    {decisionCount > 0 ? ` · 含 ${decisionCount} 个决策模型` : ''}
                  </option>
                );
              });
              return group.label ? (
                <optgroup key={group.key} label={group.label}>
                  {options}
                </optgroup>
              ) : (
                options
              );
            })}
          </select>
        </div>

        <div className="min-w-0">
          <div className="flex items-center justify-between gap-2 mb-1 min-w-0">
            <span className="text-[11px] text-[#6E6259] whitespace-nowrap">
              模型 ID
            </span>
            {modelCountHint && (
              <span className="text-[10px] text-[#8C7F74] tabular-nums whitespace-nowrap shrink-0">
                {modelCountHint}
              </span>
            )}
          </div>
          <ModelCombobox
            value={slot.modelId ?? ''}
            onChange={(nextVal) => updateRouteModelInput(purpose, nextVal, target)}
            options={selectableModels}
            groupedOptions={groupedOptions}
            selectedGroupId={isMultiKeyProvider ? (slot.keyId ?? null) : undefined}
            onSelectOption={
              isMultiKeyProvider
                ? (modelId, groupId) =>
                    handleSelectRouteModelOption(purpose, modelId, groupId, target)
                : undefined
            }
            testId={`${testIdPrefix}-model-${purpose}`}
            placeholder={
              isGeneralDecisionProvider ? '下拉选择决策模型或手输模型 ID' : '下拉选择或手输模型 ID'
            }
            emptyPlaceholder={
              target === 'fallback'
                ? '选择供应商后指定回退模型 ID'
                : isDecisionPurpose
                  ? selectedProv?.protocol === 'gemini_native'
                    ? '输入 Gemini 决策模型 ID（如 gemini-decision-2、gemini-decision-1）'
                    : '输入决策模型 ID（如 jev-latest、Decider-Flash-v1.3、gemini-decision-2）'
                  : purpose === 'embedding'
                    ? '输入嵌入模型 ID（如 BAAI/bge-m3、text-embedding-3-small）'
                    : purpose === 'rerank'
                      ? '输入重排模型 ID（如 BAAI/bge-reranker-v2-m3、jina-reranker-v2）'
                      : '输入模型 ID（如 gemini-2.5-pro）'
            }
            ariaLabel={`${slotLabelPrefix} 模型 ID`}
          />
          {hasModelMetaBadges && (
            <div
              data-testid={`${testIdPrefix}-model-meta-${purpose}`}
              className="mt-1.5 flex flex-wrap items-center gap-1.5 min-w-0"
            >
              {crossProtocolDecisionEndpoint && (
                <span
                  data-testid={`${testIdPrefix}-decision-endpoint-badge-${purpose}`}
                  title={`通用协议下自动识别为${DECISION_CAPABILITY_SCOPE_LABEL}，将自动走 ${crossProtocolDecisionEndpoint}`}
                  className="px-1.5 py-0.5 rounded-md bg-[#E7F4F1] border border-[#C0E0D8] text-[#1E5A50] text-[10px] font-mono font-medium shrink-0"
                >
                  决策 · {crossProtocolDecisionEndpoint}
                </span>
              )}
              {hasSlotIncompatibleDecisionModel && (
                <span className="px-1.5 py-0.5 rounded-md bg-[#FEF3E6] border border-[#F3D1A7] text-[#8F4B0C] text-[10px] font-medium shrink-0">
                  非决策模型
                </span>
              )}
              {effectiveGroupBadge}
            </div>
          )}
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
      {showInvalidNotice && invalidNoticeText && (
        <div
          role="status"
          data-testid={invalidNoticeTestId}
          className="rounded-xl bg-[#FEF6E7] border border-[#ECC88B] px-3 py-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5"
        >
          <div className="flex items-start gap-2 min-w-0 text-[11px] leading-relaxed text-[#7C4612]">
            <AlertCircle className="w-4 h-4 text-[#B86A14] shrink-0 mt-0.5" aria-hidden="true" />
            <span id={providerMismatchId}>{invalidNoticeText}</span>
          </div>
          <button
            type="button"
            data-testid={clearInvalidTestId}
            aria-label={clearInvalidAriaLabel}
            onClick={() =>
              target === 'fallback' ? clearRouteFallback(purpose) : clearRouteBinding(purpose)
            }
            className="shrink-0 self-end sm:self-center inline-flex items-center gap-1 min-h-[32px] pointer-coarse:min-h-11 px-2.5 py-1 rounded-lg bg-white hover:bg-[#FFF9EE] border border-[#E0B973] text-[11px] font-semibold text-[#7C4612] motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
          >
            <X className="w-3.5 h-3.5" aria-hidden="true" />
            <span>一键清空</span>
          </button>
        </div>
      )}
      {target === 'primary' &&
        isGeneralDecisionProvider &&
        !showInvalidNotice &&
        !trimmedModel &&
        selectedProv && (
          <p className="text-[11px] leading-relaxed text-[#6E6259]">
            当前为通用协议供应商，请选择或输入可识别的决策模型 ID（
            {selectedProv.protocol === 'gemini_native'
              ? '如 gemini-decision-2，将自动走 /v1beta/decisions'
              : '如 gemini-decision-2 自动走 /v1beta/decisions，jev-latest / Decider-Flash 自动走 /systemone'}
            ）；普通对话模型不可用于专职决策。
          </p>
        )}
      {target === 'primary' &&
        purpose === 'decision_default' &&
        !loadingProviders &&
        !showInvalidNotice &&
        !hasDecisionSource &&
        !(selectedProv && inferredDecisionProtocol) && (
          <div
            data-testid="decision-onboarding-guide"
            className="rounded-xl bg-[#F3FAF7] border border-[#CBE5DE] px-3.5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5"
          >
            <div className="flex items-start gap-2 min-w-0 text-[11px] leading-relaxed text-[#255249]">
              <Info className="w-4 h-4 text-[#2F6F62] shrink-0 mt-0.5" aria-hidden="true" />
              <div className="min-w-0 space-y-0.5">
                <p className="font-semibold text-[#1E5A50]">
                  尚未检测到专职决策供应商或已存决策模型
                </p>
                <p className="text-[#3C6A60]">
                  可一键新增「决策 · Gemini Decisions」或「决策 · SystemOne / Jev」供应商，或在通用协议供应商下添加{' '}
                  <span className="font-mono">gemini-decision-*</span> /{' '}
                  <span className="font-mono">jev-*</span> 模型；未配置时将自动退回 0ms 本地规则或文本兜底。
                </p>
              </div>
            </div>
            <button
              type="button"
              data-testid="decision-onboarding-add-provider-btn"
              onClick={openNewDecisionProviderForm}
              className="shrink-0 self-end sm:self-center inline-flex items-center gap-1.5 min-h-[34px] pointer-coarse:min-h-11 px-3 py-1.5 rounded-xl bg-[#2F6F62] hover:bg-[#24594E] text-white text-xs font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2F6F62] cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" aria-hidden="true" />
              <span>新增决策供应商</span>
            </button>
          </div>
        )}
      {target === 'primary' && !isDecisionPurpose && selectedProv?.protocol === 'gemini_native' && (
        <label className="flex items-start gap-2 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] px-3 py-2 text-xs text-[#4E443D]">
          <input
            type="checkbox"
            data-testid={`route-gemini-safety-${purpose}`}
            checked={route.params?.gemini_disable_safety === true}
            onChange={(e) => updateRouteGeminiDisableSafety(purpose, e.target.checked)}
            className="mt-0.5 h-4 w-4 shrink-0 accent-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
          />
          <span>放宽 Gemini 默认安全拦截（注入 BLOCK_NONE）</span>
        </label>
      )}
      </>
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
            管理独立模型供应商与多 Key 分组、模型分配、我的资料、语音推送、生图引擎、多世界地图、电视扩展与 QQ 手机桥接
          </p>
        </div>

        {/* 7 Segmented Tabs (Single-Row Accessible Tablist) */}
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

          <button
            id={`${settingsTabIdPrefix}-tv`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'tv'}
            tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : activeTab === 'tv' ? 0 : -1}
            data-testid="settings-tab-tv"
            onClick={() => handleTabChange('tv')}
            onFocus={(e) => scrollTabIntoView(e.currentTarget)}
            {...(activeTab === 'tv' ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
            className={`tide-tab shrink-0 min-h-[44px] inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
              activeTab === 'tv'
                ? 'bg-white text-[#2C2520] shadow-xs'
                : 'text-[#6E6259] hover:text-[#2C2520]'
            }`}
          >
            <Tv className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
            <span>电视</span>
          </button>

          <button
            id={`${settingsTabIdPrefix}-qq-bridge`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'qq-bridge'}
            tabIndex={HAS_NATIVE_FOCUSGROUP ? undefined : activeTab === 'qq-bridge' ? 0 : -1}
            data-testid="settings-tab-qq-bridge"
            onClick={() => handleTabChange('qq-bridge')}
            onFocus={(e) => scrollTabIntoView(e.currentTarget)}
            {...(activeTab === 'qq-bridge' ? ({ focusgroupstart: '' } as Record<string, unknown>) : {})}
            className={`tide-tab shrink-0 min-h-[44px] inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-2 rounded-xl text-xs font-medium whitespace-nowrap motion-safe:transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] ${
              activeTab === 'qq-bridge'
                ? 'bg-white text-[#2C2520] shadow-xs'
                : 'text-[#6E6259] hover:text-[#2C2520]'
            }`}
          >
            <MessageSquare className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
            <span>QQ 手机桥接</span>
          </button>
        </div>
      </div>

      {/* C2 Default Weak Password Warning Banner */}
      {isDefaultPassword && (
        <div
          role="alert"
          data-testid="settings-default-password-banner"
          className="rounded-2xl border border-[#EAB57F] bg-gradient-to-r from-[#FFF6EA] via-[#FFF1DE] to-[#FCEEE8] px-4 py-3.5 shadow-[0_2px_12px_rgba(179,91,61,0.08)] flex flex-col sm:flex-row sm:items-center justify-between gap-3"
        >
          <div className="flex items-start gap-2.5 min-w-0">
            <ShieldAlert className="w-5 h-5 text-[#C86D4E] shrink-0 mt-0.5" aria-hidden="true" />
            <div className="min-w-0 space-y-0.5">
              <p className="text-xs sm:text-sm font-bold text-[#7C391E]">
                当前仍在使用默认开发密码 <code className="px-1.5 py-0.5 rounded bg-white/80 font-mono text-[11px]">rp-town-dev</code>
              </p>
              <p className="text-[11px] sm:text-xs text-[#8C4D2E] leading-relaxed">
                若本实例暴露于局域网或公网，建议立即修改为 8 位以上独立强密码并下线陌生设备。
              </p>
            </div>
          </div>
          <button
            type="button"
            data-testid="settings-default-password-jump-btn"
            onClick={handleJumpToPasswordForm}
            className="inline-flex items-center justify-center gap-1.5 min-h-9 px-3.5 py-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-semibold shrink-0 cursor-pointer motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
          >
            <KeyRound className="w-3.5 h-3.5" aria-hidden="true" />
            <span>立即修改密码</span>
          </button>
        </div>
      )}

      {/* ===================================================================== */}
      {/* TAB 1: PROVIDERS & MODEL ROUTES                                       */}
      {/* ===================================================================== */}
      {activeTab === 'providers' && (
        <div role="tabpanel" aria-labelledby={`${settingsTabIdPrefix}-providers`} className="space-y-6">
          {/* UPPER SECTION: INDEPENDENT MODEL PROVIDERS */}
          <section
            aria-labelledby={providersSectionHeadingId}
            className={`bg-white border border-[#E8E0D5] rounded-3xl shadow-[0_2px_14px_rgba(44,37,32,0.04)] ${
              providersSectionCollapsed ? 'px-5 py-4 sm:px-6 sm:py-4' : 'p-5 sm:p-6'
            }`}
          >
            <div
              className={`flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
                providersSectionCollapsed ? '' : 'pb-3 border-b border-[#F2ECE3]'
              }`}
            >
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2
                    id={providersSectionHeadingId}
                    className="text-base font-semibold text-[#2C2520] flex items-center gap-2"
                  >
                    <Server className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span>独立模型供应商</span>
                  </h2>
                  <span
                    data-testid="providers-section-summary"
                    className="inline-flex items-center px-2.5 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] font-medium text-[#6E6259]"
                  >
                    {loadingProviders && providers.length === 0
                      ? '加载中…'
                      : `已配 ${providersSummary.providerCount} 个供应商 · 共 ${providersSummary.totalModels} 个模型`}
                  </span>
                  {providersSectionCollapsed && providerFormOpen && (
                    <span className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[10px] font-medium text-[#9C4A2F]">
                      表单编辑中
                    </span>
                  )}
                </div>

                {providersSectionCollapsed ? (
                  loadingProviders && providers.length === 0 ? (
                    <p className="text-xs text-[#6E6259] mt-1">正在加载供应商列表…</p>
                  ) : providers.length === 0 ? (
                    <p className="text-xs text-[#6E6259] mt-1">
                      尚未配置任何模型供应商，点击右侧「新增供应商」开始配置
                    </p>
                  ) : (
                    <div
                      data-testid="providers-collapsed-preview"
                      className="flex flex-wrap items-center gap-1.5 mt-1.5"
                    >
                      {providersSummary.previewItems.map((item) => (
                        <span
                          key={item.id}
                          title={`${item.name}（${item.protocolBadge} · ${item.modelCount} 个模型${item.enabled ? '' : ' · 已停用'}）`}
                          className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-lg border text-[11px] max-w-[260px] ${
                            item.enabled
                              ? 'bg-[#FCFBF8] border-[#EAE2D7] text-[#4A4038]'
                              : 'bg-[#FAF7F2] border-[#ECE5DA] text-[#6E6259] opacity-80'
                          }`}
                        >
                          <span
                            className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                              item.enabled ? 'bg-[#5E836D]' : 'bg-[#B8ACA0]'
                            }`}
                            aria-hidden="true"
                          />
                          <span className="truncate font-medium">{item.name}</span>
                          <span
                            className={`px-1.5 py-px rounded border text-[10px] font-medium shrink-0 ${getProtocolBadgeClass(item.protocol)}`}
                          >
                            {item.protocolBadge}
                          </span>
                          <span className="text-[10px] text-[#6E6259] shrink-0 tabular-nums">
                            {item.modelCount}
                          </span>
                        </span>
                      ))}
                      {providersSummary.overflowCount > 0 && (
                        <span className="text-[11px] text-[#6E6259] px-1">
                          +{providersSummary.overflowCount} 个
                        </span>
                      )}
                    </div>
                  )
                ) : (
                  <p className="text-xs text-[#6E6259] mt-0.5">
                    支持 OpenAI Chat / Responses / Gemini Native 对话协议、向量嵌入与召回重排协议、SystemOne / Gemini Decisions 专职决策协议及兼容中转/隧道，密钥在服务端加密存储
                  </p>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <button
                  type="button"
                  data-testid="provider-add-btn"
                  onClick={openNewProviderForm}
                  className="inline-flex items-center gap-1.5 min-h-[36px] pointer-coarse:min-h-11 px-3.5 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] text-white text-xs font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>新增供应商</span>
                </button>

                <button
                  type="button"
                  data-testid="providers-section-toggle"
                  aria-expanded={!providersSectionCollapsed}
                  aria-controls={providersSectionBodyId}
                  title={providersSectionCollapsed ? '展开独立模型供应商列表' : '收起独立模型供应商列表'}
                  onClick={handleToggleProvidersSection}
                  className="inline-flex items-center gap-1.5 min-h-[36px] pointer-coarse:min-h-11 px-3 py-2 rounded-xl bg-[#FAF7F2] hover:bg-[#F2ECE3] border border-[#E5DBC9] text-xs font-medium text-[#5C5048] hover:text-[#2C2520] motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                >
                  <span>{providersSectionCollapsed ? '展开' : '收起'}</span>
                  <ChevronDown
                    className={`w-3.5 h-3.5 text-[#6E6259] motion-safe:transition-transform duration-200 ${
                      providersSectionCollapsed ? '' : 'rotate-180'
                    }`}
                    aria-hidden="true"
                  />
                </button>
              </div>
            </div>

            <div
              id={providersSectionBodyId}
              data-testid="providers-section-body"
              hidden={providersSectionCollapsed}
              className={providersSectionCollapsed ? undefined : 'mt-4 space-y-4'}
            >
              {!providersSectionCollapsed && (
                <>
            {/* Provider Add / Edit Form */}
            {providerFormOpen && (() => {
              const selectedProtocolOption = getProtocolOption(providerForm.protocol);
              const providerNameId = `${routeFieldIdPrefix}-provider-name`;
              const providerProtocolHintId = `${routeFieldIdPrefix}-protocol-hint`;
              const providerBaseUrlId = `${routeFieldIdPrefix}-provider-baseurl`;
              const providerBaseUrlHintId = `${routeFieldIdPrefix}-provider-baseurl-hint`;
              const providerApiKeyId = `${routeFieldIdPrefix}-provider-apikey`;
              const providerModelsId = `${routeFieldIdPrefix}-provider-models`;

              return (
              <form
                ref={providerFormRef}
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
                    aria-label="关闭供应商表单"
                    onClick={() => {
                      setProviderFormOpen(false);
                      setProviderForm(EMPTY_PROVIDER_FORM);
                    }}
                    className="p-1.5 rounded-lg text-[#6E6259] hover:bg-[#EFE9DF] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                  >
                    <X className="w-4 h-4" aria-hidden="true" />
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                  <div className="sm:col-span-2 min-w-0">
                    <label
                      htmlFor={providerNameId}
                      className="block text-xs font-medium text-[#5C5048] mb-1"
                    >
                      供应商名称 <span aria-hidden="true">*</span>
                    </label>
                    <input
                      id={providerNameId}
                      type="text"
                      data-testid="provider-input-name"
                      required
                      value={providerForm.name}
                      onChange={(e) => setProviderForm((f) => ({ ...f, name: e.target.value }))}
                      placeholder="例如 OpenAI / Gemini / 决策中转 / 兼容渠道"
                      className="w-full px-3 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <fieldset
                    data-testid="provider-input-protocol"
                    aria-describedby={providerProtocolHintId}
                    className="sm:col-span-2 min-w-0 space-y-2.5"
                  >
                    <legend className="block text-xs font-medium text-[#5C5048] mb-1">
                      协议 <span aria-hidden="true">*</span>
                    </legend>
                    <div className="space-y-2.5">
                      {PROTOCOL_CATEGORY_GROUPS.map((group) => (
                        <div key={group.category} className="space-y-1.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-[11px] font-semibold text-[#5C5048]">
                              {group.label}
                            </span>
                            {group.category === 'decision' && (
                              <span className="px-1.5 py-0.5 rounded bg-[#E7F4F1] border border-[#C0E0D8] text-[#1E5A50] text-[10px] font-medium">
                                {DECISION_CAPABILITY_SCOPE_LABEL}
                              </span>
                            )}
                          </div>
                          <div
                            className={`grid grid-cols-1 gap-2 ${
                              group.options.length === 3 ? 'sm:grid-cols-3' : 'sm:grid-cols-2'
                            }`}
                          >
                            {group.options.map((opt) => {
                              const optId = `${routeFieldIdPrefix}-protocol-${opt.value}`;
                              const checked = providerForm.protocol === opt.value;
                              const selectedCardCls =
                                opt.category === 'decision'
                                  ? 'bg-[#EEF7F4] border-[#2F6F62] ring-1 ring-[#2F6F62]/20'
                                  : opt.category === 'retrieval'
                                    ? 'bg-[#F4F7FB] border-[#4A6B8A] ring-1 ring-[#4A6B8A]/20'
                                    : 'bg-white border-[#C86D4E] ring-1 ring-[#C86D4E]/20';
                              const accentCls =
                                opt.category === 'decision'
                                  ? 'accent-[#2F6F62]'
                                  : opt.category === 'retrieval'
                                    ? 'accent-[#4A6B8A]'
                                    : 'accent-[#C86D4E]';
                              return (
                                <label
                                  key={opt.value}
                                  htmlFor={optId}
                                  className={`flex items-start gap-2.5 min-h-[44px] p-2.5 rounded-xl border cursor-pointer motion-safe:transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-[#B35B3D] ${
                                    checked
                                      ? selectedCardCls
                                      : 'bg-white border-[#E4DACB] hover:border-[#D4C3AE]'
                                  }`}
                                >
                                  <input
                                    id={optId}
                                    type="radio"
                                    name="provider_protocol"
                                    value={opt.value}
                                    data-testid={`provider-protocol-${opt.value}`}
                                    checked={checked}
                                    onChange={() =>
                                      setProviderForm((f) => ({ ...f, protocol: opt.value }))
                                    }
                                    className={`mt-0.5 w-4 h-4 shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] ${accentCls}`}
                                  />
                                  <span className="min-w-0 flex-1 space-y-0.5">
                                    <span className="flex flex-wrap items-center gap-1.5">
                                      <span className="text-xs font-semibold text-[#2C2520] leading-snug">
                                        {opt.label}
                                      </span>
                                      <span className="px-1.5 py-0.5 rounded bg-[#F5F0E8] text-[#5C5048] text-[10px] font-mono">
                                        {opt.hint}
                                      </span>
                                    </span>
                                    <span className="block text-[11px] leading-relaxed text-[#5C5048]">
                                      {opt.subtitle}
                                    </span>
                                  </span>
                                </label>
                              );
                            })}
                          </div>
                        </div>
                      ))}
                    </div>
                    <p
                      id={providerProtocolHintId}
                      data-testid="provider-protocol-endpoint-hint"
                      className="text-[11px] leading-relaxed text-[#6E6259]"
                    >
                      对话模型选第一行（也支持直接混挂向量 / 重排 / gemini-decision-* / jev-* 决策模型自动分流）；专用向量与重排选第二行；专用决策模型（读空气 / 质检 / 门控）选第三行（后端自动按协议拼接对应后缀，不会重复拼接）。
                    </p>
                  </fieldset>

                  <div className="sm:col-span-2">
                    <label
                      htmlFor={providerBaseUrlId}
                      className="block text-xs font-medium text-[#5C5048] mb-1"
                    >
                      Base URL <span aria-hidden="true">*</span>
                    </label>
                    <input
                      id={providerBaseUrlId}
                      type="url"
                      data-testid="provider-input-baseurl"
                      required
                      aria-describedby={providerBaseUrlHintId}
                      value={providerForm.base_url}
                      onChange={(e) => setProviderForm((f) => ({ ...f, base_url: e.target.value }))}
                      placeholder={selectedProtocolOption.baseUrlPlaceholder}
                      className="w-full px-3 py-2.5 rounded-xl bg-white border border-[#E8E0D5] text-sm font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    <p
                      id={providerBaseUrlHintId}
                      className="mt-1 text-[11px] leading-relaxed text-[#6E6259]"
                    >
                      {selectedProtocolOption.baseUrlHelp}
                    </p>
                  </div>

                  {providerForm.editingId &&
                  (providerById.get(providerForm.editingId)?.key_groups?.length ?? 0) >= 2 ? (
                    <div
                      data-testid="provider-multikey-readonly-notice"
                      className="sm:col-span-2 rounded-xl bg-[#FEF8F2] border border-[#F0D9C2] px-3 py-2.5 text-xs text-[#8A5A2B] leading-relaxed"
                    >
                      该供应商已启用多 Key 分组：各分组的独立 API Key 与模型列表请直接修改下方「Key 分组管理」中对应分组，此处仅编辑名称、协议与 Base URL 等公共属性。
                    </div>
                  ) : (
                    <>
                      <div className="sm:col-span-2">
                        <label
                          htmlFor={providerApiKeyId}
                          className="block text-xs font-medium text-[#5C5048] mb-1"
                        >
                          API Key
                          {providerForm.editingId && providerForm.has_key && (
                            <span className="ml-2 font-mono text-[11px] text-[#5E836D]">
                              （当前已加密存储 {providerForm.key_hint || '****'}，留空保持不变）
                            </span>
                          )}
                        </label>
                        <input
                          id={providerApiKeyId}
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
                              className="accent-[#A63530] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                            />
                            <span>清除当前已保存的 API Key</span>
                          </label>
                        )}
                      </div>

                      <div className="sm:col-span-2">
                        <label
                          htmlFor={providerModelsId}
                          className="block text-xs font-medium text-[#5C5048] mb-1"
                        >
                          手动模型列表（每行一个或逗号分隔；也可保存后在卡片中点「获取模型列表」勾选）
                        </label>
                        <textarea
                          id={providerModelsId}
                          rows={2}
                          data-testid="provider-input-models"
                          value={providerForm.modelsText}
                          onChange={(e) =>
                            setProviderForm((f) => ({ ...f, modelsText: e.target.value }))
                          }
                          placeholder={selectedProtocolOption.modelPlaceholder}
                          className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-mono text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                        />
                      </div>
                    </>
                  )}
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
                        className="w-4 h-4 accent-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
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
                        className="w-4 h-4 accent-[#5E836D] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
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
                      className="px-3.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs font-medium text-[#5C5048] hover:bg-[#F5EFE6] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                    >
                      取消
                    </button>
                    <button
                      type="submit"
                      data-testid="provider-submit-btn"
                      disabled={savingProvider}
                      className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                    >
                      {savingProvider ? (
                        <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                      ) : (
                        <Save className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>{providerForm.editingId ? '保存修改' : '创建供应商'}</span>
                    </button>
                  </div>
                </div>
              </form>
              );
            })()}

            {/* Provider List */}
            {loadingProviders ? (
              <div className="py-8 flex items-center justify-center gap-2 text-sm text-[#6E6259]">
                <Loader2 className="w-5 h-5 motion-safe:animate-spin text-[#C86D4E]" />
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
                  const keyGroups = p.key_groups ?? [];
                  const owner = resolveSingleOwnerWriteTarget(p);
                  // Compact single-owner card: no key group yet, or exactly one enabled group.
                  const compactOwner =
                    owner.kind === 'provider' || (owner.kind === 'key_group' && owner.group.enabled)
                      ? owner
                      : null;
                  const compactKeyId = compactOwner?.kind === 'key_group' ? compactOwner.keyId : null;
                  const enabledKeyGroupCount = keyGroups.filter((g) => g.enabled).length;
                  const isAddingKeyGroup =
                    keyGroupForm?.providerId === p.id && keyGroupForm.editingKeyId === null;
                  const keySummary =
                    compactOwner?.kind === 'key_group'
                      ? {
                          hasKey: compactOwner.group.has_api_key,
                          hint: compactOwner.group.api_key_masked,
                        }
                      : compactOwner
                        ? { hasKey: p.has_key, hint: p.key_hint }
                        : null;

                  return (
                    <div
                      key={p.id}
                      data-testid={`provider-card-${p.id}`}
                      className={`rounded-2xl border border-[#EAE2D7] p-4 space-y-3 motion-safe:transition-colors ${
                        p.enabled ? 'bg-[#FCFBF8]' : 'bg-[#FAF7F2]/60 opacity-75'
                      }`}
                    >
                      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                        <div className="min-w-0 space-y-1.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-semibold text-[#2C2520] break-words">{p.name}</span>
                            <span
                              className={`px-2 py-0.5 rounded-md border text-[11px] font-medium ${getProtocolBadgeClass(p.protocol)}`}
                            >
                              {formatProtocolBadge(p.protocol)}
                            </span>
                            {keyGroups.length >= 2 && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#ECF4EE] text-[#355A44] text-[11px] font-medium">
                                <KeyRound className="w-3 h-3" aria-hidden="true" />
                                多 Key · {enabledKeyGroupCount}/{keyGroups.length} 组
                              </span>
                            )}
                            {p.is_aether_tunnel && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#FCEEE8] text-[#9C4A2F] text-[11px] font-medium">
                                <Zap className="w-3 h-3" aria-hidden="true" />
                                中转隧道
                              </span>
                            )}
                            {!p.enabled && (
                              <span className="px-2 py-0.5 rounded-md bg-[#EFE9DF] text-[#5C5048] text-[11px]">
                                已停用
                              </span>
                            )}
                          </div>

                          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[#6E6259]">
                            <span className="font-mono break-all">{p.base_url}</span>
                            {keySummary && (
                              <span className="inline-flex items-center gap-1 shrink-0">
                                <KeyRound className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
                                {keySummary.hasKey ? (
                                  <span className="font-mono text-[#355A44]">
                                    已设密钥 ({keySummary.hint || '****'})
                                  </span>
                                ) : (
                                  <span className="text-[#6E6259]">未配置密钥</span>
                                )}
                              </span>
                            )}
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                          <button
                            type="button"
                            data-testid={`provider-edit-${p.id}`}
                            onClick={() => openEditProviderForm(p)}
                            className="inline-flex items-center gap-1 min-h-[32px] pointer-coarse:min-h-11 px-2.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-xs text-[#5C5048] motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                          >
                            <Edit3 className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>编辑</span>
                          </button>

                          <button
                            type="button"
                            data-testid={`provider-add-key-${p.id}`}
                            aria-expanded={isAddingKeyGroup}
                            onClick={() => openNewKeyGroupForm(p.id)}
                            className="inline-flex items-center gap-1 min-h-[32px] pointer-coarse:min-h-11 px-2.5 rounded-xl bg-white hover:bg-[#FCEEE8] border border-[#E5DBC9] hover:border-[#E8BFA9] text-xs font-medium text-[#9C4A2F] motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                          >
                            <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>新增分组 Key</span>
                          </button>

                          <button
                            type="button"
                            data-testid={`provider-delete-${p.id}`}
                            disabled={deletingProviderId === p.id}
                            onClick={() => void handleDeleteProvider(p)}
                            className="inline-flex items-center gap-1 min-h-[32px] pointer-coarse:min-h-11 px-2.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-xs text-[#A63530] disabled:opacity-50 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>删除</span>
                          </button>
                        </div>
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
                                可选模型列表（每行一个或逗号分隔；也可保存后点该组「获取模型列表」勾选）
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
                                placeholder={getProtocolOption(p.protocol).modelPlaceholder}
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
                                  <Loader2 className="w-3 h-3 motion-safe:animate-spin" />
                                ) : (
                                  <Save className="w-3 h-3" />
                                )}
                                <span>保存分组</span>
                              </button>
                            </div>
                          </div>
                        </form>
                      )}

                      {compactOwner ? (
                        <ProviderModelList
                          key={`${p.id}:${compactKeyId ?? 'provider'}:${keySummary?.hasKey ? '1' : '0'}:${keySummary?.hint ?? ''}:${p.protocol}:${p.base_url}`}
                          providerId={p.id}
                          protocol={p.protocol}
                          models={compactOwner.models}
                          onSaveModels={(models, summary) =>
                            persistOwnerModels(p, compactKeyId, models, summary)
                          }
                          onProbe={() =>
                            compactKeyId
                              ? api.probeProviderKey(p.id, compactKeyId)
                              : api.probeProvider(p.id)
                          }
                          onTestModel={(modelId, mode) =>
                            testProviderModel(p.id, compactKeyId, modelId, mode)
                          }
                          onSetAsDefaultDecision={(modelId) =>
                            handleSetAsDefaultDecision(p, compactKeyId, modelId)
                          }
                          activeDefaultDecisionModelId={
                            routesMap.decision_default?.provider_id === p.id
                              ? (routesMap.decision_default.model_id?.trim() || null)
                              : null
                          }
                          testIds={{
                            probe: `provider-probe-${p.id}`,
                            probePanel: `provider-probe-panel-${p.id}`,
                            saveProbed: `provider-save-models-${p.id}`,
                          }}
                        />
                      ) : (
                        <div
                          data-testid={`provider-key-groups-${p.id}`}
                          className="rounded-xl border border-[#EFE8DC] bg-[#FAF7F2]/80 p-3 space-y-2.5"
                        >
                          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                            <KeyRound className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
                            <span className="text-xs font-semibold text-[#2C2520]">
                              Key 分组管理 ({keyGroups.length})
                            </span>
                            {keyGroups.length >= 2 && (
                              <span className="px-1.5 py-0.5 rounded-md bg-[#FCEEE8] text-[#9C4A2F] text-[10px] font-medium">
                                多 Key 独立路由
                              </span>
                            )}
                          </div>

                          <div className="space-y-2">
                            {keyGroups.map((g) => {
                              const isEditingThisKey =
                                keyGroupForm?.providerId === p.id &&
                                keyGroupForm.editingKeyId === g.id;

                              return (
                                <div
                                  key={g.id}
                                  data-testid={`provider-key-item-${g.id}`}
                                  className={`rounded-xl border border-[#EAE2D7] px-3 py-2.5 space-y-2.5 ${
                                    g.enabled ? 'bg-white' : 'bg-[#FAF7F2]'
                                  }`}
                                >
                                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                                    <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                                      <span className="text-xs font-semibold text-[#2C2520] break-words">
                                        {g.name}
                                      </span>
                                      {g.has_api_key ? (
                                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#ECF4EE] text-[#355A44] text-[10px] font-mono">
                                          <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                                          <span>{g.api_key_masked || '****'}</span>
                                        </span>
                                      ) : (
                                        <span className="px-1.5 py-0.5 rounded-md bg-[#F2ECE3] text-[#5C5048] text-[10px]">
                                          未设密钥
                                        </span>
                                      )}
                                      {!g.enabled && (
                                        <span className="px-1.5 py-0.5 rounded-md bg-[#EFE9DF] text-[#5C5048] text-[10px]">
                                          已停用
                                        </span>
                                      )}
                                    </div>

                                    <div className="flex flex-wrap items-center gap-1 shrink-0">
                                      <button
                                        type="button"
                                        data-testid={`provider-key-edit-${g.id}`}
                                        onClick={() => openEditKeyGroupForm(p.id, g)}
                                        className="inline-flex items-center gap-1 min-h-[32px] pointer-coarse:min-h-11 px-2 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E8E0D5] text-[11px] text-[#5C5048] motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                                      >
                                        <Edit3 className="w-3 h-3" aria-hidden="true" />
                                        <span>编辑</span>
                                      </button>

                                      <button
                                        type="button"
                                        data-testid={`provider-key-delete-${g.id}`}
                                        disabled={deletingKeyGroupId === g.id}
                                        onClick={() => void handleDeleteKeyGroup(p, g)}
                                        className="inline-flex items-center gap-1 min-h-[32px] pointer-coarse:min-h-11 px-2 rounded-lg bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] text-[11px] text-[#A63530] disabled:opacity-50 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                                      >
                                        <Trash2 className="w-3 h-3" aria-hidden="true" />
                                        <span>删除</span>
                                      </button>
                                    </div>
                                  </div>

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
                                            placeholder={getProtocolOption(p.protocol).modelPlaceholder}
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
                                              <Loader2 className="w-3 h-3 motion-safe:animate-spin" />
                                            ) : (
                                              <Save className="w-3 h-3" />
                                            )}
                                            <span>保存修改</span>
                                          </button>
                                        </div>
                                      </div>
                                    </form>
                                  )}

                                  <ProviderModelList
                                    key={`${p.id}:${g.id}:${g.has_api_key ? '1' : '0'}:${g.api_key_masked ?? ''}:${p.protocol}:${p.base_url}`}
                                    providerId={p.id}
                                    keyId={keyGroups.length >= 2 ? g.id : undefined}
                                    protocol={p.protocol}
                                    models={g.models}
                                    onSaveModels={(models, summary) =>
                                      persistOwnerModels(p, g.id, models, summary)
                                    }
                                    onProbe={() => api.probeProviderKey(p.id, g.id)}
                                    onTestModel={(modelId, mode) =>
                                      testProviderModel(p.id, g.id, modelId, mode)
                                    }
                                    onSetAsDefaultDecision={(modelId) =>
                                      handleSetAsDefaultDecision(p, g.id, modelId)
                                    }
                                    activeDefaultDecisionModelId={(() => {
                                      const decRoute = routesMap.decision_default;
                                      const decMid = decRoute?.model_id?.trim() || null;
                                      if (decRoute?.provider_id !== p.id || !decMid) return null;
                                      if (decRoute.provider_key_id === g.id) return decMid;
                                      if (
                                        !decRoute.provider_key_id &&
                                        resolveEffectiveKeyId(p, null, decMid) === g.id
                                      ) {
                                        return decMid;
                                      }
                                      return null;
                                    })()}
                                    testIds={{
                                      probe: `provider-key-probe-${g.id}`,
                                      probePanel: `provider-key-probe-panel-${g.id}`,
                                      saveProbed: `provider-key-save-models-${g.id}`,
                                    }}
                                  />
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
            )}
                </>
              )}
            </div>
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
                  主对话（chat_main）、便宜小模型（utility_default）与默认决策模型（decision_default）各自独立，均支持配置可选回退模型
                </p>
              </div>

              <button
                type="button"
                data-testid="save-model-routes"
                disabled={isPersistingRoutes || loadingProviders}
                aria-busy={savingRoutes || undefined}
                onClick={() => void handleSaveRoutes()}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
              >
                {savingRoutes ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>{savingRoutes ? '保存中…' : '保存模型分配'}</span>
              </button>
            </div>

            {(() => {
              const chatMainRoute = routesMap.chat_main;
              const hasChatMainFallback = Boolean(
                chatMainRoute?.fallback_provider_id ||
                  chatMainRoute?.fallback_provider_key_id ||
                  chatMainRoute?.fallback_model_id,
              );
              const chatMainFallbackSameAsPrimary = isRouteFallbackSameAsPrimary(
                chatMainRoute,
                providerById,
              );
              const utilityRoute = routesMap.utility_default;
              const hasUtilityFallback = Boolean(
                utilityRoute?.fallback_provider_id ||
                  utilityRoute?.fallback_provider_key_id ||
                  utilityRoute?.fallback_model_id,
              );
              const utilityFallbackSameAsPrimary = isRouteFallbackSameAsPrimary(
                utilityRoute,
                providerById,
              );
              const decisionRoute = routesMap.decision_default;
              const hasDecisionFallback = Boolean(
                decisionRoute?.fallback_provider_id ||
                  decisionRoute?.fallback_provider_key_id ||
                  decisionRoute?.fallback_model_id,
              );
              const decisionFallbackSameAsPrimary = isRouteFallbackSameAsPrimary(
                decisionRoute,
                providerById,
              );
              const decisionDefaultSummary =
                decisionRoute?.provider_id && decisionRoute?.model_id
                  ? `${providerById.get(decisionRoute.provider_id)?.name ?? decisionRoute.provider_id} / ${decisionRoute.model_id}`
                  : null;
              const airJudgeCustomCount = AIR_JUDGE_OVERRIDE_SUBTASKS.filter(
                (t) =>
                  Boolean(
                    routesMap[t.purpose]?.provider_id?.trim() ||
                      routesMap[t.purpose]?.model_id?.trim(),
                  ),
              ).length;
              const airJudgeHasIssue = AIR_JUDGE_OVERRIDE_SUBTASKS.some(
                (t) => inspectRouteBindingIssues(t.purpose, routesMap[t.purpose], providerById).hasAnyIssue,
              );
              const chatMainTimeoutHintId = 'chat-main-first-token-timeout-hint';
              const chatMainTimeoutErrorId = 'chat-main-first-token-timeout-error';
              const showChatMainTimeoutError =
                chatMainTimeoutTouched && !chatMainTimeoutValidation.ok;
              const chatMainTimeoutDescribedBy = showChatMainTimeoutError
                ? `${chatMainTimeoutHintId} ${chatMainTimeoutErrorId}`
                : chatMainTimeoutHintId;
              const isChatMainTimeoutDisabled =
                chatMainTimeoutValidation.ok && chatMainTimeoutValidation.value === 0;
              const isChatMainTimeoutDefault =
                chatMainTimeoutValidation.ok &&
                (chatMainTimeoutValidation.value === undefined ||
                  chatMainTimeoutValidation.value === DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S);
              const showChatMainTimeoutReset =
                chatMainTimeoutBadInput ||
                chatMainFirstTokenTimeoutInput.trim() !==
                  String(DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S);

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

                      <div className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] p-3 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                            <label
                              htmlFor="chat-main-first-token-timeout"
                              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#2C2520] cursor-pointer"
                            >
                              <Clock
                                className="w-3.5 h-3.5 text-[#C86D4E] shrink-0"
                                aria-hidden="true"
                              />
                              <span>首字生成超时</span>
                            </label>
                            {isChatMainTimeoutDisabled && (
                              <span className="px-2 py-0.5 rounded-full bg-[#EFE9DF] border border-[#DFD5C7] text-[#5C5149] text-[10px] font-medium">
                                已关闭
                              </span>
                            )}
                            {isChatMainTimeoutDefault && (
                              <span className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[#B35B3D] text-[10px] font-medium">
                                默认 {DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S}s
                              </span>
                            )}
                          </div>

                          <div className="flex items-center gap-1.5 shrink-0">
                            <input
                              ref={chatMainFirstTokenTimeoutInputRef}
                              id="chat-main-first-token-timeout"
                              name="chat_main_first_token_timeout_s"
                              data-testid="route-first-token-timeout-chat_main"
                              type="number"
                              inputMode="numeric"
                              autoComplete="off"
                              min={0}
                              max={MAX_FIRST_TOKEN_TIMEOUT_S}
                              step={5}
                              value={chatMainFirstTokenTimeoutInput}
                              aria-invalid={showChatMainTimeoutError ? 'true' : 'false'}
                              aria-describedby={chatMainTimeoutDescribedBy}
                              onChange={(e) => {
                                bumpChatMainTimeoutMutationSeq();
                                setChatMainFirstTokenTimeoutInput(e.target.value);
                                setChatMainTimeoutBadInput(e.target.validity.badInput);
                              }}
                              onBlur={() => setChatMainTimeoutTouched(true)}
                              className={`w-20 min-h-[34px] pointer-coarse:min-h-11 px-2.5 py-1 rounded-lg bg-white border text-xs font-mono text-[#2C2520] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] ${
                                showChatMainTimeoutError
                                  ? 'border-[#A63530] bg-[#FEF5F4] focus:border-[#A63530]'
                                  : 'border-[#E8E0D5] focus:border-[#C86D4E]'
                              }`}
                            />
                            <span className="text-xs text-[#6E6259]">秒</span>
                            {showChatMainTimeoutReset && (
                              <button
                                type="button"
                                data-testid="route-first-token-timeout-reset-chat_main"
                                aria-label="重置默认首字生成超时"
                                onClick={() => {
                                  bumpChatMainTimeoutMutationSeq();
                                  setChatMainFirstTokenTimeoutInput(
                                    String(DEFAULT_CHAT_MAIN_FIRST_TOKEN_TIMEOUT_S),
                                  );
                                  setChatMainTimeoutBadInput(false);
                                  setChatMainTimeoutTouched(false);
                                }}
                                className="min-h-[30px] pointer-coarse:min-h-11 px-2 py-1 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E4D8C8] text-[11px] font-medium text-[#6E6259] hover:text-[#2C2520] motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                              >
                                重置默认
                              </button>
                            )}
                          </div>
                        </div>

                        <p
                          id={chatMainTimeoutHintId}
                          className="text-[11px] text-[#6E6259] leading-relaxed"
                        >
                          默认 30 秒（填 0 关闭）。超过该时间仍未开始生成（含思考或正文），配了回退模型将直接切换，未配回退时原线路重试 1 次。
                        </p>

                        {showChatMainTimeoutError && !chatMainTimeoutValidation.ok && (
                          <p
                            id={chatMainTimeoutErrorId}
                            role="alert"
                            data-testid="route-first-token-timeout-error-chat_main"
                            className="flex items-center gap-1.5 text-[11px] text-[#A63530] leading-relaxed"
                          >
                            <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span>{chatMainTimeoutValidation.error}</span>
                          </p>
                        )}
                      </div>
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
                            主模型报错或首字超时未开始生成时，自动切换此备用模型重新生成（流式中途断流也会自动清空半截气泡重来）
                          </p>
                        </div>

                        <button
                          type="button"
                          data-testid="route-fallback-clear-chat_main"
                          aria-label="清空主对话回退模型"
                          disabled={!hasChatMainFallback || isPersistingRoutes}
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

                  {/* SECONDARY COLUMN: utility_default, decision_default (+ fallback & air_judge overrides), & 8 subtasks */}
                  <div className="lg:col-span-7 space-y-5 min-w-0">
                    {/* 1. Utility Default Primary Card */}
                    <div
                      data-testid="route-section-utilities"
                      className="rounded-2xl bg-[#FCFBF8] border border-[#E8E0D5] p-4 sm:p-5 space-y-3.5 min-w-0"
                    >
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
                          disabled={isPersistingRoutes || loadingProviders}
                          aria-busy={applyingUtility || undefined}
                          onClick={() => void handleApplyUtilityDefault()}
                          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#456B54] cursor-pointer"
                        >
                          {applyingUtility ? (
                            <Loader2
                              className="w-3.5 h-3.5 motion-safe:animate-spin"
                              aria-hidden="true"
                            />
                          ) : (
                            <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
                          )}
                          <span>{applyingUtility ? '套用中…' : '一键套用到全部文本小功能'}</span>
                        </button>
                      </div>

                      <p className="text-[11px] leading-relaxed text-[#6E6259]">
                        兼作记忆召回查询改写（限时 ≤3 秒，超时自动回退原查询词），建议配置低延迟快速模型。一键套用仅作用于 {TEXT_UTILITY_COUNT} 项文本小功能，不会覆盖专职决策模型、向量化与重排。
                      </p>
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
                              统一兜底 {TEXT_UTILITY_COUNT} 项文本小功能；专职决策模型（decision_default / air_judge_a / b）、向量化（Embedding）与重排（Rerank）不参与
                            </p>
                          </div>

                          <button
                            type="button"
                            data-testid="route-fallback-clear-utility_default"
                            aria-label="清空小功能回退模型"
                            disabled={!hasUtilityFallback || isPersistingRoutes}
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

                    {/* 2. Decision Default Primary Card (+ Fallback + Collapsible Air Judge Overrides) */}
                    <div
                      ref={decisionDefaultCardRef}
                      data-testid="route-section-decision-default"
                      className="rounded-2xl bg-[#F9FCFB] border-2 border-[#CBE5DE] p-4 sm:p-5 space-y-3.5 min-w-0"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2.5">
                        <div className="min-w-0 space-y-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#E7F4F1] border border-[#C0E0D8] text-[#1E5A50] text-[11px] font-semibold">
                              <span>专职决策模型 · decision_default</span>
                            </span>
                            {savedDecisionReadiness.ready ? (
                              <span
                                data-testid="decision-default-status-pill"
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#ECF4EE] border border-[#C9E0CF] text-[#2F543E] text-[10px] font-medium"
                              >
                                <Check className="w-2.5 h-2.5" aria-hidden="true" />
                                <span>
                                  {isRoutePurposeDirty('decision_default') ? '已生效（草稿已修改）' : '已生效'}
                                </span>
                              </span>
                            ) : draftDecisionReadiness.ready ? (
                              <span
                                data-testid="decision-default-status-pill"
                                className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[#B35B3D] text-[10px] font-medium"
                              >
                                草稿待保存
                              </span>
                            ) : savedDecisionReadiness.hasDisabledOrInvalidBinding ||
                              draftDecisionReadiness.hasDisabledOrInvalidBinding ? (
                              <span
                                data-testid="decision-default-status-pill"
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FEF6E7] border border-[#ECC88B] text-[#7C4612] text-[10px] font-medium"
                              >
                                <AlertCircle className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
                                <span>路由未生效 · 自动退回规则</span>
                              </span>
                            ) : (
                              <span
                                data-testid="decision-default-status-pill"
                                className="px-2 py-0.5 rounded-full bg-[#F2ECE3] border border-[#E5DBC9] text-[#6E6259] text-[10px] font-medium"
                              >
                                未配置 · 自动退回规则
                              </span>
                            )}
                          </div>
                          <h3 className="text-sm font-semibold text-[#2C2520]">默认决策模型</h3>
                        </div>

                        {renderRouteTestAction('decision_default')}
                      </div>

                      <p className="text-[11px] leading-relaxed text-[#4D635E]">
                        全局专职决策模型（用于群聊读空气、主动消息人设质检、日程/换装/生图/情绪智能门控、电视伴看选片等结构化判读，0 思考输出，延迟约 1~2 秒）。支持专职决策协议或在通用协议中直接混挂{' '}
                        <span className="font-mono text-[#1E5A50]">gemini-decision-*</span> /{' '}
                        <span className="font-mono text-[#1E5A50]">jev-*</span>，点击「测试连通」可直接实测当前草稿。
                      </p>

                      {renderRouteSelectors('decision_default')}
                      {renderRouteTestFeedback('decision_default')}

                      {/* Decision Default Optional Fallback Slot */}
                      <div
                        data-testid="route-fallback-decision_default"
                        className="rounded-xl bg-[#F1F8F6] border border-[#D1E8E2] p-3 sm:p-3.5 space-y-2.5"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="space-y-0.5 min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <h4 className="text-xs font-semibold text-[#2C2520] inline-flex items-center gap-1.5">
                                <RotateCcw
                                  className="w-3.5 h-3.5 text-[#2F6F62] shrink-0"
                                  aria-hidden="true"
                                />
                                <span>默认决策回退模型（可选）</span>
                              </h4>
                              {hasDecisionFallback && (
                                <span className="px-1.5 py-0.5 rounded-full bg-[#E7F4F1] border border-[#C0E0D8] text-[#1E5A50] text-[10px] font-medium">
                                  已配置
                                </span>
                              )}
                            </div>
                            <p className="text-[11px] text-[#556B66] leading-relaxed">
                              主决策模型报错、超时或触发短暂熔断时，自动切换此备用决策模型（同步兜底未单独配回退的群聊裁判）
                            </p>
                          </div>

                          <button
                            type="button"
                            data-testid="route-fallback-clear-decision_default"
                            aria-label="清空默认决策回退模型"
                            disabled={!hasDecisionFallback || isPersistingRoutes}
                            onClick={() => clearRouteFallback('decision_default')}
                            className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white hover:bg-[#E7F4F1] border border-[#CBE5DE] text-[11px] font-medium text-[#2F5E54] hover:text-[#1E5A50] disabled:opacity-40 disabled:cursor-not-allowed motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2F6F62] cursor-pointer"
                          >
                            <X className="w-3 h-3" aria-hidden="true" />
                            <span>清空</span>
                          </button>
                        </div>

                        {renderRouteSelectors('decision_default', false, 'fallback')}

                        {decisionFallbackSameAsPrimary && (
                          <p
                            role="status"
                            className="text-[11px] text-[#A85D16] bg-[#FEF3E6] border border-[#F3D1A7] rounded-lg px-2.5 py-1.5 leading-relaxed"
                          >
                            当前回退模型与默认决策模型指向相同端点，运行时将自动跳过回退，建议更换其他供应商或决策模型。
                          </p>
                        )}
                      </div>

                      {/* Collapsible Advanced: Air Judge Dual-Path Overrides (air_judge_a / air_judge_b) */}
                      <div className="pt-2 border-t border-[#DCEEE9] space-y-2.5">
                        <button
                          type="button"
                          data-testid="air-judge-overrides-toggle"
                          aria-expanded={airJudgeOverridesExpanded}
                          onClick={() => setAirJudgeOverridesExpanded((v) => !v)}
                          className="w-full flex flex-wrap items-center justify-between gap-2 py-1 text-left text-xs font-semibold text-[#3C5C55] hover:text-[#1E5A50] rounded-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2F6F62] cursor-pointer"
                        >
                          <span className="flex flex-wrap items-center gap-1.5 min-w-0">
                            <span>高级 · 群聊双路竞速覆盖（可选，留空自动继承默认决策模型）</span>
                            {airJudgeCustomCount > 0 && (
                              <span className="px-1.5 py-0.5 rounded-full bg-[#E7F4F1] border border-[#C0E0D8] text-[#1E5A50] text-[10px] font-medium">
                                已自定义 {airJudgeCustomCount}/2
                              </span>
                            )}
                            {airJudgeHasIssue && (
                              <span className="px-1.5 py-0.5 rounded-full bg-[#FEF3E6] border border-[#F3D1A7] text-[#A85D16] text-[10px] font-medium">
                                有待修正绑定
                              </span>
                            )}
                          </span>
                          {airJudgeOverridesExpanded ? (
                            <ChevronUp className="w-4 h-4 shrink-0" aria-hidden="true" />
                          ) : (
                            <ChevronDown className="w-4 h-4 shrink-0" aria-hidden="true" />
                          )}
                        </button>

                        {airJudgeOverridesExpanded && (
                          <div
                            data-testid="air-judge-overrides-panel"
                            className="space-y-3"
                          >
                            {AIR_JUDGE_OVERRIDE_SUBTASKS.map((task) => {
                              const ownBound = Boolean(
                                routesMap[task.purpose]?.provider_id?.trim() ||
                                  routesMap[task.purpose]?.model_id?.trim(),
                              );
                              return (
                                <div
                                  key={task.purpose}
                                  data-testid={`route-row-${task.purpose}`}
                                  className="p-3 rounded-2xl bg-white border border-[#DCEEE9] space-y-2.5 min-w-0"
                                >
                                  <div className="flex flex-wrap items-start justify-between gap-2">
                                    <div className="min-w-0 space-y-0.5">
                                      <div className="flex flex-wrap items-center gap-1.5">
                                        <span className="text-xs font-semibold text-[#2C2520]">
                                          {task.label}
                                        </span>
                                        <span className="px-1.5 py-0.5 rounded bg-[#F2ECE3] text-[#5C5048] text-[10px] font-mono">
                                          {task.purpose}
                                        </span>
                                        {!ownBound && decisionDefaultSummary && (
                                          <span className="px-1.5 py-0.5 rounded bg-[#E7F4F1] border border-[#C0E0D8] text-[#1E5A50] text-[10px] font-medium">
                                            继承默认决策
                                          </span>
                                        )}
                                      </div>
                                      <p className="text-[11px] text-[#6E6259] leading-relaxed">
                                        {task.desc}
                                      </p>
                                    </div>

                                    {renderRouteTestAction(task.purpose)}
                                  </div>

                                  {renderRouteSelectors(task.purpose)}
                                  {renderRouteTestFeedback(task.purpose)}
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>

                    {/* 3. AI Chat Assist & Draft Expansion Card (chat_assist) */}
                    <div
                      data-testid="route-card-chat-assist"
                      className="rounded-2xl bg-[#FCF9F4] border border-[#E7D4C5] p-4 sm:p-5 space-y-3.5 min-w-0"
                    >
                      <div className="space-y-1.5 min-w-0">
                        <div className="flex flex-wrap items-center gap-2 min-w-0">
                          <h3 className="text-sm font-semibold text-[#2C2520] inline-flex items-center gap-1.5 min-w-0">
                            <Wand2 className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                            <span>AI 帮写与扩写</span>
                          </h3>
                          <span className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#F2D9CC] text-[#B35B3D] text-[10px] font-mono font-semibold">
                            chat_assist
                          </span>
                          {chatAssistPromptDirty && (
                            <span
                              data-testid="chat-assist-prompt-dirty-pill"
                              className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[#B35B3D] text-[10px] font-medium"
                            >
                              提示词待保存
                            </span>
                          )}
                        </div>
                        <p className="text-[11px] leading-relaxed text-[#6E6259]">
                          在聊天输入框旁一键代答或扩写草稿；留空模型时自动回落默认小模型或主对话模型
                        </p>
                      </div>

                      {renderRouteSelectors('chat_assist')}

                      <div className="rounded-xl bg-[#FAF7F2] border border-[#EFE8DC] p-3 sm:p-3.5 space-y-3 min-w-0">
                        <div className="space-y-1.5 min-w-0">
                          <label
                            htmlFor={chatAssistPresetSelectId}
                            className="block text-xs font-semibold text-[#2C2520]"
                          >
                            扩写 / 帮写提示词风格
                          </label>
                          <select
                            id={chatAssistPresetSelectId}
                            data-testid="chat-assist-preset-select"
                            value={chatAssistPreset}
                            disabled={isPersistingRoutes}
                            onChange={(e) =>
                              handleChatAssistPresetChange(
                                normalizeChatAssistPreset(e.target.value),
                              )
                            }
                            className="w-full min-h-[38px] pointer-coarse:min-h-11 px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] disabled:opacity-60"
                          >
                            {CHAT_ASSIST_PROMPT_PRESETS.map((preset) => (
                              <option key={preset.id} value={preset.id}>
                                {preset.label}
                              </option>
                            ))}
                          </select>
                        </div>

                        {chatAssistPreset !== 'custom' ? (
                          <div
                            data-testid="chat-assist-preset-preview"
                            className="rounded-xl bg-white border border-[#EFE8DC] p-3 space-y-2 min-w-0"
                          >
                            <div className="flex flex-wrap items-start justify-between gap-2 min-w-0">
                              <div className="space-y-0.5 min-w-0 flex-1">
                                <p className="text-xs font-medium text-[#2C2520]">
                                  {activeChatAssistPresetMeta.label}
                                </p>
                                <p className="text-[11px] leading-relaxed text-[#6E6259] break-words">
                                  {activeChatAssistPresetMeta.description}
                                </p>
                              </div>
                              <button
                                type="button"
                                data-testid="chat-assist-use-preset-template"
                                disabled={isPersistingRoutes}
                                onClick={() =>
                                  handleUsePresetAsCustomTemplate(
                                    activeChatAssistPresetMeta.templatePrompt,
                                  )
                                }
                                className="shrink-0 inline-flex items-center gap-1 min-h-[30px] pointer-coarse:min-h-11 px-2.5 py-1 rounded-lg bg-[#FAF7F2] hover:bg-[#FCEEE8] border border-[#E4D8C8] hover:border-[#E8BFA9] text-[11px] font-medium text-[#6E6259] hover:text-[#B35B3D] disabled:opacity-50 disabled:cursor-not-allowed motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                              >
                                <Edit3 className="w-3 h-3 shrink-0" aria-hidden="true" />
                                <span>以此为模板自定义</span>
                              </button>
                            </div>
                            {activeChatAssistPresetMeta.templatePrompt && (
                              <div className="rounded-lg bg-[#FAF7F2] border border-[#EFE8DC] px-2.5 py-2 space-y-1 min-w-0">
                                <p className="text-[10px] font-medium text-[#8C7F74]">
                                  参考风格指引
                                </p>
                                <p className="text-[11px] leading-relaxed text-[#4E443D] whitespace-pre-wrap break-words">
                                  {activeChatAssistPresetMeta.templatePrompt}
                                </p>
                              </div>
                            )}
                          </div>
                        ) : (
                          <div
                            data-testid="chat-assist-custom-editor"
                            className="space-y-2 min-w-0"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2 min-w-0">
                              <label
                                htmlFor={chatAssistCustomPromptId}
                                className="text-xs font-medium text-[#2C2520]"
                              >
                                自定义扩写提示词
                              </label>
                              <div className="flex flex-wrap items-center gap-2 shrink-0">
                                <span
                                  data-testid="chat-assist-custom-prompt-count"
                                  className={`text-[11px] tabular-nums ${
                                    chatAssistCustomPrompt.length >=
                                    CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH
                                      ? 'text-[#B35B3D] font-medium'
                                      : 'text-[#8C7F74]'
                                  }`}
                                >
                                  {chatAssistCustomPrompt.length} /{' '}
                                  {CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH}
                                </span>
                                <button
                                  type="button"
                                  data-testid="chat-assist-reset-default-preset"
                                  disabled={isPersistingRoutes}
                                  onClick={handleResetChatAssistDefaultPreset}
                                  className="inline-flex items-center gap-1 min-h-[28px] pointer-coarse:min-h-11 px-2.5 py-1 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E4D8C8] text-[11px] font-medium text-[#6E6259] hover:text-[#2C2520] disabled:opacity-50 disabled:cursor-not-allowed motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                                >
                                  <RotateCcw className="w-3 h-3 shrink-0" aria-hidden="true" />
                                  <span>恢复默认预设</span>
                                </button>
                              </div>
                            </div>
                            <textarea
                              ref={chatAssistCustomPromptRef}
                              id={chatAssistCustomPromptId}
                              data-testid="chat-assist-custom-prompt"
                              rows={4}
                              maxLength={CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH}
                              value={chatAssistCustomPrompt}
                              disabled={isPersistingRoutes}
                              aria-describedby={chatAssistCustomPromptHintId}
                              onChange={(e) => handleChatAssistCustomPromptChange(e.target.value)}
                              placeholder="例如：用温柔克制的第一人称口语回复，适当带一点简短动作或语气停顿，不写旁白解释，直接输出我要发的话。"
                              className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-xs text-[#2C2520] placeholder:text-[#8C7F74] leading-relaxed resize-y focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] disabled:opacity-60"
                            />
                            <p
                              id={chatAssistCustomPromptHintId}
                              className="text-[11px] text-[#6E6259] leading-relaxed"
                            >
                              自定义要求会作为帮写/扩写时的风格指导（保留换行与缩进，最多{' '}
                              {CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH} 字；留空时自动回落默认风格）。
                            </p>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* 4. Remaining 8 Utility & Retrieval Subtasks */}
                    <div
                      data-testid="route-section-subtasks"
                      className="rounded-2xl bg-[#FCFBF8] border border-[#E8E0D5] p-4 sm:p-5 space-y-3 min-w-0"
                    >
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
                          {UTILITY_SUBTASKS.map((task) => (
                            <div
                              key={task.purpose}
                              data-testid={`route-row-${task.purpose}`}
                              className="p-3 rounded-2xl bg-white border border-[#EFE8DC] space-y-2 min-w-0"
                            >
                              {task.isTextUtility ? (
                                <div className="flex flex-wrap items-center justify-between gap-1.5">
                                  <div className="flex items-center gap-2 flex-wrap">
                                    <span className="text-xs font-semibold text-[#2C2520]">
                                      {task.label}
                                    </span>
                                    <span className="px-1.5 py-0.5 rounded bg-[#F2ECE3] text-[#5C5048] text-[10px] font-mono">
                                      {task.purpose}
                                    </span>
                                  </div>
                                  <span className="text-[11px] text-[#6E6259]">{task.desc}</span>
                                </div>
                              ) : (
                                <div className="space-y-1">
                                  <div className="flex items-center gap-1.5 sm:gap-2 flex-wrap min-w-0">
                                    <span className="text-xs font-semibold text-[#2C2520]">
                                      {task.label}
                                    </span>
                                    <span className="px-1.5 py-0.5 rounded bg-[#F2ECE3] text-[#5C5048] text-[10px] font-mono">
                                      {task.purpose}
                                    </span>
                                    <span className="px-1.5 py-0.5 rounded bg-[#EEF1F5] text-[#3F566E] text-[10px]">
                                      专用模型
                                    </span>
                                  </div>
                                  <p className="text-[11px] text-[#6E6259] leading-relaxed">{task.desc}</p>
                                </div>
                              )}

                              {renderRouteSelectors(task.purpose)}
                            </div>
                          ))}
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
          {/* Local Appearance & Night Theme Auto-Follow Card (instant localStorage apply) */}
          <section
            data-testid="settings-appearance-card"
            className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-3 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#F2ECE3]">
              <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                <Moon className="w-4 h-4 text-[#5E836D] shrink-0" aria-hidden="true" />
                <span>界面外观与天色联动</span>
              </h2>
              <span className="px-2 py-0.5 rounded-full bg-[#EEF5F0] border border-[#CFE3D6] text-[10px] font-medium text-[#355A44]">
                本机即时生效
              </span>
            </div>

            <div className="p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] flex flex-col sm:flex-row sm:items-center justify-between gap-3 min-w-0">
              <div className="flex items-start gap-2.5 min-w-0">
                <div className="w-8 h-8 rounded-xl bg-[#EEF5F0] border border-[#CFE3D6] text-[#355A44] flex items-center justify-center shrink-0 mt-0.5">
                  <Moon className="w-4 h-4" aria-hidden="true" />
                </div>
                <div className="text-xs min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <label
                      htmlFor={nightUiFollowToggleId}
                      className="font-semibold text-[#2C2520] cursor-pointer"
                    >
                      世界入夜自动切换全站深色
                    </label>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                        nightUiFollowEnabled
                          ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]'
                          : 'bg-white border-[#E4DACB] text-[#7C7066]'
                      }`}
                    >
                      {nightUiFollowEnabled ? '已开启' : '已关闭'}
                    </span>
                    {activeWorldThemeMeta.isDark && (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-medium border bg-white border-[#E4DACB] text-[#7C7066]">
                        专属深色世界
                      </span>
                    )}
                  </div>
                  <div
                    id={nightUiFollowDescId}
                    className="text-[#6E6259] mt-1 space-y-1 leading-relaxed break-words"
                  >
                    <p
                      data-testid="pref-night-ui-follow-status"
                      className="font-medium text-[#534A43]"
                    >
                      {nightUiFollowStatusText}
                    </p>
                    <p>
                      浅色世界在进入深夜时段或手动切换深夜天色时自动转为护眼深色界面；仅保存在当前设备，切换后立即可见、无需点击保存。
                    </p>
                  </div>
                </div>
              </div>
              <div className="flex items-center gap-2 shrink-0 pl-10 sm:pl-0">
                <input
                  id={nightUiFollowToggleId}
                  type="checkbox"
                  role="switch"
                  aria-checked={nightUiFollowEnabled}
                  aria-describedby={nightUiFollowDescId}
                  data-testid="pref-night-ui-follow"
                  checked={nightUiFollowEnabled}
                  onChange={() => setNightUiFollowEnabled(!nightUiFollowEnabled)}
                  className="w-4 h-4 accent-[#5E836D] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                />
                <span
                  aria-hidden="true"
                  onClick={() => setNightUiFollowEnabled(!nightUiFollowEnabled)}
                  className="text-xs font-medium text-[#2C2520] cursor-pointer select-none"
                >
                  {nightUiFollowEnabled ? '已启用' : '未启用'}
                </span>
              </div>
            </div>
          </section>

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
              <div className="pb-3 border-b border-[#F2ECE3] flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                  <Globe2 className="w-4 h-4 text-[#5E836D]" aria-hidden="true" />
                  <span>对话与作息偏好</span>
                </h2>
                {profilePrefsDirty && (
                  <span
                    role="status"
                    data-testid="profile-prefs-dirty-badge"
                    className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[10px] font-medium text-[#B35B3D]"
                  >
                    有未保存变更
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                <label className="block min-w-0 p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] text-xs space-y-2">
                  <span className="font-semibold text-[#2C2520]">全局历史字数上限（history_max_chars）</span>
                  <input type="number" min={500} max={100000} step={500} value={historyMaxChars} onChange={(e) => setHistoryMaxChars(Number(e.target.value) || 0)} className="w-full min-w-0 rounded-lg border border-[#E8E0D5] bg-white px-3 py-2 font-mono focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]" />
                  <span className="block text-[11px] leading-relaxed text-[#6E6259]">若在「提示词调试 → history 栏位」设置了大于 0 的 max_chars，将以栏位上限优先；将栏位留空则沿用此处全局上限。</span>
                </label>
                <label className="block min-w-0 p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] text-xs space-y-2">
                  <span className="font-semibold text-[#2C2520]">世界书最大注入字数（worldbook_max_chars）</span>
                  <input data-testid="input-worldbook-max-chars" type="number" min={500} max={100000} step={500} value={worldbookMaxChars} onChange={(e) => setWorldbookMaxChars(Number(e.target.value) || 0)} className="w-full min-w-0 rounded-lg border border-[#E8E0D5] bg-white px-3 py-2 font-mono focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]" />
                  <span className="block text-[11px] text-[#6E6259]">范围 500–100000，默认 2500 字。</span>
                </label>

                {/* Context Compression & Token Safety Budget */}
                <div
                  data-testid="settings-context-compression-group"
                  className="sm:col-span-2 p-3.5 sm:p-4 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] space-y-3.5 min-w-0"
                >
                  <div className="text-xs min-w-0">
                    <div className="font-semibold text-[#2C2520] flex items-center gap-1.5">
                      <Database className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
                      <span>上下文压缩与安全上限</span>
                    </div>
                    <p className="text-[#6E6259] mt-0.5 leading-relaxed">
                      控制长对话滑窗交接摘要与单次输入 Token 硬上限，兼顾连贯记忆、KV-Cache 命中与上下文安全
                    </p>
                  </div>

                  {/* 1. Stepped Window Bridge Summary Toggle */}
                  <div className="p-3 rounded-xl bg-[#FCFBF8] border border-[#E8E0D5] flex flex-col sm:flex-row sm:items-center justify-between gap-3 min-w-0">
                    <div className="text-xs min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <label
                          htmlFor={contextBridgeSummaryToggleId}
                          className="font-semibold text-[#2C2520] cursor-pointer"
                        >
                          阶梯滑窗前情交接摘要（context_bridge_summary_enabled）
                        </label>
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                            contextBridgeSummaryEnabled
                              ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]'
                              : 'bg-white border-[#E4DACB] text-[#7C7066]'
                          }`}
                        >
                          {contextBridgeSummaryEnabled ? '已开启' : '已关闭'}
                        </span>
                      </div>
                      <p
                        id={contextBridgeSummaryDescId}
                        className="text-[11px] text-[#6E6259] mt-1 leading-relaxed break-words"
                      >
                        仅在历史满窗滑步时由辅助模型异步压出前情交接摘要，零破坏 KV-Cache；动图与大图已自动抽帧压缩入模。
                      </p>
                    </div>
                    <div className="flex items-center gap-2 shrink-0 self-end sm:self-center">
                      <input
                        id={contextBridgeSummaryToggleId}
                        type="checkbox"
                        role="switch"
                        aria-checked={contextBridgeSummaryEnabled}
                        aria-describedby={contextBridgeSummaryDescId}
                        data-testid="pref-context-bridge-summary"
                        checked={contextBridgeSummaryEnabled}
                        disabled={profileFormBusy}
                        onChange={(e) => handleContextBridgeSummaryChange(e.target.checked)}
                        className="w-4 h-4 accent-[#5E836D] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                      />
                      <span
                        aria-hidden="true"
                        onClick={() => {
                          if (!profileFormBusy) {
                            handleContextBridgeSummaryChange(!contextBridgeSummaryEnabled);
                          }
                        }}
                        className={`text-xs font-medium text-[#2C2520] select-none ${
                          profileFormBusy ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'
                        }`}
                      >
                        {contextBridgeSummaryEnabled ? '已启用' : '未启用'}
                      </span>
                    </div>
                  </div>

                  {/* 2. Context Max Input Tokens Hard Cap */}
                  <div className="p-3 rounded-xl bg-[#FCFBF8] border border-[#E8E0D5] space-y-2 min-w-0">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
                      <div className="flex flex-wrap items-center gap-2 text-xs min-w-0">
                        <label
                          htmlFor={contextMaxInputTokensId}
                          className="font-semibold text-[#2C2520]"
                        >
                          单次输入 Token 硬上限（context_max_input_tokens）
                        </label>
                        {contextMaxInputTokensValidation.ok ? (
                          <span
                            className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                              contextMaxInputTokensValidation.value === 0
                                ? 'bg-white border-[#E4DACB] text-[#7C7066]'
                                : 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]'
                            }`}
                          >
                            {contextMaxInputTokensValidation.value === 0
                              ? '已关闭硬裁剪'
                              : `${contextMaxInputTokensValidation.value.toLocaleString()} tokens`}
                          </span>
                        ) : (
                          <span className="px-2 py-0.5 rounded-full text-[10px] font-medium border bg-[#FDF0EF] border-[#F0C8C5] text-[#A63530]">
                            数值无效
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5 shrink-0">
                        <input
                          ref={contextMaxInputTokensInputRef}
                          id={contextMaxInputTokensId}
                          name="context_max_input_tokens"
                          type="number"
                          inputMode="numeric"
                          autoComplete="off"
                          step={1}
                          data-testid="pref-context-max-input-tokens"
                          value={contextMaxInputTokensInput}
                          disabled={profileFormBusy}
                          aria-invalid={showContextMaxInputTokensError ? 'true' : undefined}
                          aria-describedby={contextMaxInputTokensDescribedBy}
                          onChange={(e) => {
                            handleContextMaxInputTokensChange(
                              e.target.value,
                              e.target.validity.badInput,
                            );
                          }}
                          onBlur={() => setContextMaxInputTokensTouched(true)}
                          className={`w-32 min-h-[34px] pointer-coarse:min-h-11 px-2.5 py-1 rounded-lg bg-white border text-xs font-mono text-[#2C2520] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] ${
                            showContextMaxInputTokensError
                              ? 'border-[#A63530] bg-[#FEF5F4] focus:border-[#A63530]'
                              : 'border-[#E8E0D5] focus:border-[#C86D4E]'
                          }`}
                        />
                        <span className="text-xs text-[#6E6259]">tokens</span>
                        {showContextMaxInputTokensReset && (
                          <button
                            type="button"
                            data-testid="pref-context-max-input-tokens-reset"
                            disabled={profileFormBusy}
                            onClick={() => {
                              handleContextMaxInputTokensChange(
                                String(DEFAULT_CONTEXT_MAX_INPUT_TOKENS),
                                false,
                              );
                              setContextMaxInputTokensTouched(false);
                            }}
                            className="min-h-[30px] pointer-coarse:min-h-11 px-2 py-1 rounded-lg bg-white hover:bg-[#F5EFE6] border border-[#E4D8C8] text-[11px] font-medium text-[#6E6259] hover:text-[#2C2520] disabled:opacity-50 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D] cursor-pointer"
                          >
                            恢复默认
                          </button>
                        )}
                      </div>
                    </div>

                    <p
                      id={contextMaxInputTokensDescId}
                      className="text-[11px] text-[#6E6259] leading-relaxed"
                    >
                      默认 {DEFAULT_CONTEXT_MAX_INPUT_TOKENS}（填 0 关闭硬裁剪，正值范围 4000 ~ 1,000,000）。单次输入超过上限时先降级旧图片，再按轮次裁剪最旧历史，防止上下文爆满。
                    </p>

                    {showContextMaxInputTokensError && (
                      <p
                        id={contextMaxInputTokensErrorId}
                        role="alert"
                        data-testid="pref-context-max-input-tokens-error"
                        className="flex items-start gap-1.5 text-[11px] font-medium text-[#A63530] leading-relaxed"
                      >
                        <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                        <span>{contextMaxInputTokensValidation.error}</span>
                      </p>
                    )}
                  </div>
                </div>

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
                      <p className="text-[#6E6259] mt-0.5 leading-relaxed">
                        常规手机/QQ 连发短句在窗口内自动攒句合并思考，Web/APK/QQ 通用，「晚安/早安/拜拜」等结束语仍即时回复
                      </p>
                    </div>
                  </label>
                  {phoneDebounceEnabled && (
                    <div className="pl-7 flex flex-wrap items-center gap-2 text-xs text-[#6E6259]">
                      <span>防抖窗口：</span>
                      <input
                        type="number"
                        aria-label="手机连发防抖窗口（毫秒）"
                        data-testid="input-phone-debounce-ms"
                        min={200}
                        max={10000}
                        step={200}
                        value={phoneDebounceMs}
                        onChange={(e) => setPhoneDebounceMs(Number(e.target.value) || 0)}
                        className="w-24 px-2 py-1 rounded-lg bg-white border border-[#E8E0D5] font-mono text-xs text-[#2C2520] focus:border-[#5E836D] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#4D6E5A]"
                      />
                      <span>ms（默认 {DEFAULT_PHONE_DEBOUNCE_MS}ms）</span>
                    </div>
                  )}
                </div>

                {/* Phone Casual Real-Person Typing Mode Toggle */}
                <div className="sm:col-span-2 p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] flex flex-col sm:flex-row sm:items-center justify-between gap-3 min-w-0">
                  <div className="flex items-start gap-2.5 min-w-0">
                    <div className="w-8 h-8 rounded-xl bg-[#EEF5F0] border border-[#CFE3D6] text-[#355A44] flex items-center justify-center shrink-0 mt-0.5">
                      <Smartphone className="w-4 h-4" aria-hidden="true" />
                    </div>
                    <div className="text-xs min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <label
                          htmlFor={phoneCasualToggleId}
                          className="font-semibold text-[#2C2520] cursor-pointer"
                        >
                          手机真人打字模式（phone_casual_mode）
                        </label>
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                            phoneCasualMode
                              ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]'
                              : 'bg-white border-[#E4DACB] text-[#7C7066]'
                          }`}
                        >
                          {phoneCasualMode ? '已开启' : '已关闭'}
                        </span>
                      </div>
                      <div
                        id={phoneCasualDescId}
                        className="text-[#6E6259] mt-1 space-y-1 leading-relaxed break-words"
                      >
                        <p>
                          <span className="font-medium text-[#534A43]">开启后：</span>
                          手机与 QQ 聊天自动暂停角色卡里的括号动作/心理描写，按真人节奏拆成 1~3 条短气泡连发。
                        </p>
                        <p>
                          <span className="font-medium text-[#534A43]">关闭后：</span>
                          恢复传统手机 RP 风格（保留括号动作与环境描写）；当面聊始终不受影响。
                        </p>
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0 pl-10 sm:pl-0">
                    <input
                      id={phoneCasualToggleId}
                      type="checkbox"
                      role="switch"
                      aria-checked={phoneCasualMode}
                      aria-describedby={phoneCasualDescId}
                      data-testid="pref-phone-casual-mode"
                      checked={phoneCasualMode}
                      onChange={(e) => setPhoneCasualMode(e.target.checked)}
                      className="w-4 h-4 accent-[#5E836D] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                    />
                    <span
                      aria-hidden="true"
                      onClick={() => setPhoneCasualMode((prev) => !prev)}
                      className="text-xs font-medium text-[#2C2520] cursor-pointer select-none"
                    >
                      {phoneCasualMode ? '已启用' : '未启用'}
                    </span>
                  </div>
                </div>

                {/* Real-Schedule Sleep Gate Toggle */}
                <div className="sm:col-span-2 p-3.5 rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] flex flex-col sm:flex-row sm:items-center justify-between gap-3 min-w-0">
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
                      <div
                        id={sleepGateDescId}
                        className="text-[#6E6259] mt-1 space-y-1 leading-relaxed break-words"
                      >
                        <p>
                          <span className="font-medium text-[#534A43]">开启后：</span>
                          角色进入睡眠时段时，手机消息会延迟到醒来后自动汇总（发紧急词可立即叫醒）；当面进入房间也不会贸然打扰，直接点名呼唤或点「轻轻叫醒她」可温柔唤醒。
                        </p>
                        <p>
                          <span className="font-medium text-[#534A43]">关闭后：</span>
                          手机与当面房间均不受作息门禁拦截，随时可正常聊天互动（角色会自动转醒并响应）。
                        </p>
                      </div>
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
                        <div
                          className={`flex flex-col gap-2 p-3 rounded-xl border motion-safe:transition-colors ${
                            airFollowupMode === 'judge'
                              ? 'bg-white border-[#C86D4E] ring-1 ring-[#C86D4E]/15'
                              : profileFormBusy
                                ? 'bg-[#FCFBF8] border-[#E8E0D5]'
                                : 'bg-[#FCFBF8] border-[#E8E0D5] hover:bg-white'
                          }`}
                        >
                          <label
                            className={`flex items-start gap-2.5 ${
                              profileFormBusy ? 'cursor-not-allowed' : 'cursor-pointer'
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
                                  智能决策裁判（推荐）
                                </span>
                                <span className="px-1.5 py-0.5 rounded-md bg-[#E7F4F1] border border-[#C0E0D8] text-[#1E5A50] text-[10px] font-medium font-mono">
                                  decision_default
                                </span>
                              </div>
                              <p className="text-[11px] text-[#6E6259] mt-0.5 leading-relaxed">
                                专职决策模型（优先走默认决策模型，支持群聊双路覆盖；0 思考快速裁决，未配置时自动退回规则模式）
                              </p>
                            </div>
                          </label>

                          <div className="pl-6 flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-[#EFE8DC]">
                            {!providersLoadedRef.current && loadingProviders ? (
                              <span className="inline-flex items-center gap-1 text-[10px] text-[#6E6259]">
                                <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                                <span>检测决策路由状态…</span>
                              </span>
                            ) : savedDecisionReadiness.ready ? (
                              <span
                                data-testid="air-followup-decision-readiness-badge"
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#ECF4EE] border border-[#C9E0CF] text-[#2F543E] text-[10px] font-medium max-w-full"
                              >
                                <Check className="w-3 h-3 shrink-0" aria-hidden="true" />
                                <span className="truncate">
                                  已就绪 · {savedDecisionReadiness.modelId}
                                </span>
                              </span>
                            ) : (
                              <span
                                data-testid="air-followup-decision-readiness-badge"
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FEF6E7] border border-[#ECC88B] text-[#7C4612] text-[10px] font-medium"
                              >
                                <AlertCircle className="w-3 h-3 shrink-0" aria-hidden="true" />
                                <span>
                                  {savedDecisionReadiness.hasDisabledOrInvalidBinding
                                    ? '路由未生效 · 将退回规则'
                                    : '未配置 · 将退回规则'}
                                </span>
                              </span>
                            )}

                            <button
                              type="button"
                              data-testid="air-followup-goto-decision-config-btn"
                              onClick={handleJumpToDecisionRouteConfig}
                              className="inline-flex items-center gap-1 min-h-[28px] pointer-coarse:min-h-11 px-2.5 py-0.5 rounded-lg bg-[#F5F9F8] hover:bg-[#E7F4F1] border border-[#CBE5DE] text-[11px] font-medium text-[#1E5A50] shrink-0 motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2F6F62] cursor-pointer"
                            >
                              <span>{savedDecisionReadiness.ready ? '去调整' : '去配置'}</span>
                              <ArrowRight className="w-3 h-3" aria-hidden="true" />
                            </button>
                          </div>
                        </div>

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

              <div className="flex flex-wrap items-center justify-end gap-2 pt-2">
                {profilePrefsDirty && (
                  <button
                    type="button"
                    data-testid="reset-profile-prefs"
                    disabled={profileFormBusy}
                    onClick={handleResetProfilePrefs}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E4D8C8] disabled:opacity-50 text-[#534A43] text-xs font-medium cursor-pointer motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                  >
                    <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>还原偏好修改</span>
                  </button>
                )}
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
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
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
            {/* B3 Collapsible Statutory Holiday Overrides (holiday_overrides) */}
            <details
              data-testid="settings-holiday-overrides-section"
              className="group rounded-2xl border border-[#EAE2D7] bg-[#FAF7F2]/80"
            >
              <summary className="list-none flex flex-wrap items-center justify-between gap-2 px-4 py-3 cursor-pointer select-none rounded-2xl focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]">
                <span className="flex flex-wrap items-center gap-2 min-w-0">
                  <ChevronRight
                    className="w-4 h-4 text-[#8A7D72] motion-safe:transition-transform group-open:rotate-90 shrink-0"
                    aria-hidden="true"
                  />
                  <span className="text-xs sm:text-[13px] font-semibold text-[#2C2520]">
                    节假日调休覆盖（可选）
                  </span>
                  <span className="px-2 py-0.5 rounded-full bg-white border border-[#E6DACB] text-[10.5px] font-mono text-[#6E6259]">
                    {holidayRows.length} 条
                  </span>
                  {holidayDirty && (
                    <span className="px-2 py-0.5 rounded-full bg-[#FCEEE8] border border-[#E8BFA9] text-[10.5px] font-medium text-[#B35B3D]">
                      有未保存变更
                    </span>
                  )}
                </span>
                <span className="text-[11px] text-[#8A7D72]">
                  手动指定调休补班日或法定放假日
                </span>
              </summary>

              <div className="px-4 pb-4 pt-2.5 border-t border-[#EFE8DC] space-y-3">
                <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5 items-end">
                  <div className="sm:col-span-4 min-w-0">
                    <label
                      htmlFor={holidayDateInputId}
                      className="block text-[11px] font-medium text-[#6E6259] mb-1"
                    >
                      日期
                    </label>
                    <input
                      id={holidayDateInputId}
                      type="date"
                      data-testid="settings-holiday-date-input"
                      value={newHolidayDate}
                      onChange={(e) => {
                        setNewHolidayDate(e.target.value);
                        if (holidayError) setHolidayError(null);
                      }}
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <div className="sm:col-span-3 min-w-0">
                    <label
                      htmlFor={holidayTypeSelectId}
                      className="block text-[11px] font-medium text-[#6E6259] mb-1"
                    >
                      类型
                    </label>
                    <select
                      id={holidayTypeSelectId}
                      data-testid="settings-holiday-type-select"
                      value={newHolidayType}
                      onChange={(e) => setNewHolidayType(e.target.value as HolidayDayType)}
                      className="w-full px-2.5 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    >
                      <option value="holiday">法定节假日 (holiday)</option>
                      <option value="workday">调休工作日 (workday)</option>
                      <option value="weekend">周末休息日 (weekend)</option>
                    </select>
                  </div>

                  <div className="sm:col-span-3 min-w-0">
                    <label
                      htmlFor={holidayNameInputId}
                      className="block text-[11px] font-medium text-[#6E6259] mb-1"
                    >
                      名称（可选）
                    </label>
                    <input
                      id={holidayNameInputId}
                      type="text"
                      maxLength={40}
                      data-testid="settings-holiday-name-input"
                      value={newHolidayName}
                      onChange={(e) => setNewHolidayName(e.target.value)}
                      placeholder="例如：国庆调休"
                      className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                  </div>

                  <div className="sm:col-span-2">
                    <button
                      type="button"
                      data-testid="settings-holiday-add-btn"
                      onClick={handleAddHolidayOverride}
                      className="w-full inline-flex items-center justify-center gap-1 min-h-9 px-3 py-2 rounded-xl bg-[#5E836D] hover:bg-[#4D6E5A] text-white text-xs font-medium cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4D6E5A]"
                    >
                      <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>添加</span>
                    </button>
                  </div>
                </div>

                {holidayError && (
                  <p role="alert" className="text-xs text-[#A63530] flex items-center gap-1.5">
                    <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>{holidayError}</span>
                  </p>
                )}

                {holidayRows.length === 0 ? (
                  <p className="text-xs text-[#8A7D72] bg-white/80 rounded-xl border border-dashed border-[#DFD5C7] px-3.5 py-3 text-center">
                    暂未设置调休覆盖，将自动按常规工作日 / 周末与内置节日推断。
                  </p>
                ) : (
                  <ul className="space-y-1.5">
                    {holidayRows.map((row) => (
                      <li
                        key={row.date}
                        data-testid={`settings-holiday-item-${row.date}`}
                        className="rounded-xl bg-white border border-[#EAE2D7] px-3 py-2 flex flex-wrap items-center justify-between gap-2"
                      >
                        <div className="flex flex-wrap items-center gap-2 min-w-0">
                          <span className="text-xs font-mono font-semibold text-[#2C2520] tabular-nums">
                            {row.date}
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded-full border text-[10.5px] font-medium ${
                              row.dayType === 'holiday'
                                ? 'bg-[#FCEEE8] border-[#F0CEBE] text-[#B35B3D]'
                                : row.dayType === 'workday'
                                  ? 'bg-[#FEF4E2] border-[#ECD5A9] text-[#8E5B14]'
                                  : 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]'
                            }`}
                          >
                            {row.dayType === 'holiday'
                              ? '节假日'
                              : row.dayType === 'workday'
                                ? '调休上班'
                                : '周末休息'}
                          </span>
                          {row.name && (
                            <span className="text-xs text-[#6E6259] break-words">{row.name}</span>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => handleRemoveHolidayOverride(row.date)}
                          aria-label={`删除 ${row.date} 调休覆盖`}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-[#E8E0D5] bg-white hover:bg-[#FDF0EF] hover:border-[#F3C4C1] text-[11px] font-medium text-[#A63530] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                        >
                          <Trash2 className="w-3 h-3" aria-hidden="true" />
                          <span>删除</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}

                <div className="flex justify-end pt-1">
                  <button
                    type="button"
                    data-testid="settings-holiday-save-btn"
                    disabled={savingHolidays}
                    onClick={() => void handleSaveHolidayOverrides()}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-medium cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                  >
                    {savingHolidays ? (
                      <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                    ) : (
                      <Save className="w-3.5 h-3.5" aria-hidden="true" />
                    )}
                    <span>保存调休覆盖</span>
                  </button>
                </div>
              </div>
            </details>
          </section>

          {/* C2 Account Security & Active Sessions Management Card */}
          <section
            ref={securityCardRef}
            data-testid="settings-security-card"
            className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-5 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#F2ECE3]">
              <div className="min-w-0">
                <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4 text-[#5E836D] shrink-0" aria-hidden="true" />
                  <span>账号安全与登录设备</span>
                </h2>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  修改 Web / App 访问密码，并随时查看或下线其他已登录设备
                </p>
              </div>
              {isDefaultPassword && (
                <span className="px-2.5 py-1 rounded-full bg-[#FFF2E4] border border-[#EAB57F] text-[11px] font-semibold text-[#A14521]">
                  建议修改默认密码
                </span>
              )}
            </div>

            {/* Password Change Form */}
            <form
              onSubmit={(e) => void handleChangePasswordSubmit(e)}
              data-testid="settings-change-password-form"
              className="rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] p-4 space-y-3.5"
            >
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="min-w-0">
                  <label htmlFor={oldPwdId} className="block text-xs font-medium text-[#5A4F47] mb-1">
                    当前密码
                  </label>
                  <div className="relative">
                    <input
                      ref={oldPasswordInputRef}
                      id={oldPwdId}
                      name="current_password"
                      type={showOldPassword ? 'text' : 'password'}
                      autoComplete="current-password"
                      data-testid="settings-old-password-input"
                      value={oldPassword}
                      disabled={changingPassword}
                      onChange={(e) => {
                        setOldPassword(e.target.value);
                        if (passwordFormError) setPasswordFormError(null);
                      }}
                      placeholder="输入当前登录密码"
                      className="w-full pl-3 pr-9 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    <button
                      type="button"
                      aria-label={showOldPassword ? '隐藏当前密码' : '显示当前密码'}
                      aria-pressed={showOldPassword}
                      onClick={() => setShowOldPassword((v) => !v)}
                      className="absolute right-2 top-1/2 -translate-y-1/2 p-1 rounded-lg text-[#8C7F74] hover:text-[#2C2520] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    >
                      {showOldPassword ? (
                        <EyeOff className="w-3.5 h-3.5" aria-hidden="true" />
                      ) : (
                        <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>

                <div className="min-w-0">
                  <label htmlFor={newPwdId} className="block text-xs font-medium text-[#5A4F47] mb-1">
                    新密码
                  </label>
                  <div className="relative">
                    <input
                      id={newPwdId}
                      name="new_password"
                      type={showNewPassword ? 'text' : 'password'}
                      autoComplete="new-password"
                      minLength={8}
                      maxLength={256}
                      aria-describedby={newPwdHintId}
                      data-testid="settings-new-password-input"
                      value={newPassword}
                      disabled={changingPassword}
                      onChange={(e) => {
                        setNewPassword(e.target.value);
                        if (passwordFormError) setPasswordFormError(null);
                      }}
                      placeholder="至少 8 位新密码"
                      className="w-full pl-3 pr-9 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    />
                    <button
                      type="button"
                      aria-label={showNewPassword ? '隐藏新密码' : '显示新密码'}
                      aria-pressed={showNewPassword}
                      onClick={() => setShowNewPassword((v) => !v)}
                      className="absolute right-2 top-1/2 -translate-y-1/2 p-1 rounded-lg text-[#8C7F74] hover:text-[#2C2520] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                    >
                      {showNewPassword ? (
                        <EyeOff className="w-3.5 h-3.5" aria-hidden="true" />
                      ) : (
                        <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>

                <div className="min-w-0">
                  <label htmlFor={confirmPwdId} className="block text-xs font-medium text-[#5A4F47] mb-1">
                    确认新密码
                  </label>
                  <input
                    id={confirmPwdId}
                    name="confirm_password"
                    type={showNewPassword ? 'text' : 'password'}
                    autoComplete="new-password"
                    minLength={8}
                    maxLength={256}
                    data-testid="settings-confirm-password-input"
                    value={confirmPassword}
                    disabled={changingPassword}
                    onChange={(e) => {
                      setConfirmPassword(e.target.value);
                      if (passwordFormError) setPasswordFormError(null);
                    }}
                    placeholder="再次输入新密码"
                    className="w-full px-3 py-2 rounded-xl bg-white border border-[#E8E0D5] text-base sm:text-xs text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                </div>
              </div>

              <p id={newPwdHintId} className="text-[11px] text-[#7D7066]">
                新密码至少 8 位，不可使用默认密码 <code className="font-mono">rp-town-dev</code>；更新后将立即持久化生效。
              </p>

              <div className="flex flex-wrap items-center justify-between gap-3 pt-0.5">
                <label
                  htmlFor={revokeOthersId}
                  className="inline-flex items-center gap-2 text-xs text-[#4E443D] cursor-pointer select-none"
                >
                  <input
                    id={revokeOthersId}
                    type="checkbox"
                    data-testid="settings-revoke-others-checkbox"
                    checked={revokeOtherSessions}
                    disabled={changingPassword}
                    onChange={(e) => setRevokeOtherSessions(e.target.checked)}
                    className="w-4 h-4 accent-[#C86D4E] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                  />
                  <span>同时下线其他已登录设备</span>
                </label>

                <button
                  type="submit"
                  data-testid="settings-change-password-submit"
                  disabled={changingPassword}
                  className="inline-flex items-center justify-center gap-1.5 min-h-9 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-50 text-white text-xs font-semibold cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                >
                  {changingPassword ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <KeyRound className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>{changingPassword ? '正在更新…' : '更新密码'}</span>
                </button>
              </div>

              {passwordFormError && (
                <p role="alert" className="flex items-center gap-1.5 text-xs text-[#A63530]">
                  <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{passwordFormError}</span>
                </p>
              )}
            </form>

            {/* Active Sessions List */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-[#5A4F47]">
                  已登录设备（{authSessions.length}）
                </h3>
                <button
                  type="button"
                  disabled={loadingSessions}
                  onClick={() => void fetchAuthSessions()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-[#E8E0D5] bg-[#FAF7F2] hover:bg-[#F2ECE3] text-[11px] font-medium text-[#6E6259] disabled:opacity-50 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                >
                  <RefreshCw
                    className={`w-3 h-3 ${loadingSessions ? 'motion-safe:animate-spin' : ''}`}
                    aria-hidden="true"
                  />
                  <span>刷新设备</span>
                </button>
              </div>

              {loadingSessions && authSessions.length === 0 ? (
                <div className="rounded-2xl border border-[#EFE8DC] bg-[#FAF7F2] p-4 flex items-center justify-center gap-2 text-xs text-[#7D7066]">
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                  <span>正在读取已登录设备…</span>
                </div>
              ) : authSessions.length === 0 ? (
                <p className="rounded-2xl border border-dashed border-[#DFD5C7] bg-[#FAF7F2]/60 p-4 text-center text-xs text-[#7D7066]">
                  暂无活跃会话记录。
                </p>
              ) : (
                <ul data-testid="settings-sessions-list" className="space-y-2">
                  {authSessions.map((session) => {
                    const isMobileDev = /android|ios|mobile|app/i.test(session.device_type);
                    const isRevoking = revokingSessionId === session.id;
                    return (
                      <li
                        key={session.id}
                        data-testid={`settings-session-item-${session.id}`}
                        className="rounded-2xl border border-[#EAE2D7] bg-[#FCFBF8] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2.5 min-w-0"
                      >
                        <div className="flex items-start gap-2.5 min-w-0 flex-1">
                          <span className="w-8 h-8 rounded-xl bg-[#FAF3EB] border border-[#E8D5C4] text-[#B35B3D] inline-flex items-center justify-center shrink-0 mt-0.5">
                            {isMobileDev ? (
                              <Smartphone className="w-4 h-4" aria-hidden="true" />
                            ) : (
                              <Monitor className="w-4 h-4" aria-hidden="true" />
                            )}
                          </span>
                          <div className="min-w-0 space-y-0.5">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="text-xs font-semibold text-[#2C2520] break-all">
                                {session.device_name || '未命名设备'}
                              </span>
                              <span className="px-2 py-0.5 rounded-full bg-[#F4EFE6] border border-[#E4DACB] text-[10px] font-medium text-[#6E6259]">
                                {session.device_type || 'web'}
                              </span>
                              {session.is_current && (
                                <span className="px-2 py-0.5 rounded-full bg-[#EEF5F0] border border-[#CFE3D6] text-[10px] font-semibold text-[#355A44]">
                                  当前设备
                                </span>
                              )}
                            </div>
                            <p className="text-[11px] text-[#7D7066] tabular-nums">
                              最近活跃：{formatSessionTimestamp(session.last_seen_at || session.created_at)}
                              {session.expires_at ? ` · 有效期至 ${formatSessionTimestamp(session.expires_at)}` : ''}
                            </p>
                          </div>
                        </div>

                        {!session.is_current && (
                          <button
                            type="button"
                            data-testid={`settings-session-revoke-${session.id}`}
                            disabled={isRevoking}
                            onClick={() => setDeleteConfirm({ kind: 'auth_session', session })}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white hover:bg-[#FDF0EF] border border-[#E8E0D5] hover:border-[#F3C4C1] text-[11px] font-medium text-[#A63530] disabled:opacity-50 shrink-0 cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
                          >
                            {isRevoking ? (
                              <Loader2 className="w-3 h-3 motion-safe:animate-spin" aria-hidden="true" />
                            ) : (
                              <LogOut className="w-3 h-3" aria-hidden="true" />
                            )}
                            <span>踢下线</span>
                          </button>
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          </section>

          {/* C1 Instance Storage & Maintenance Status Read-Only Card */}
          <section
            data-testid="settings-storage-status-card"
            className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#F2ECE3]">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
                    <HardDrive className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
                    <span>实例存储与维护状态</span>
                  </h2>
                  {storageStatus && (
                    <>
                      <span className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E8E0D5] text-[11px] font-mono font-semibold text-[#5A4F47]">
                        {formatAppVersion(storageStatus.app_version, APP_WEB_VERSION)}
                      </span>
                      <span
                        className={`px-2 py-0.5 rounded-full border text-[11px] font-medium ${
                          storageStatus.scheduler_running
                            ? 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]'
                            : 'bg-[#FEF4E2] border-[#ECD5A9] text-[#8E5B14]'
                        }`}
                      >
                        {storageStatus.scheduler_running ? '后台调度器运行中' : '后台调度器未运行'}
                      </span>
                    </>
                  )}
                </div>
                <p className="text-xs text-[#6E6259] mt-0.5">
                  只读概览当前 SQLite 数据库、WAL 日志与各媒体资产目录（含主角参考图）磁盘占用
                </p>
              </div>
              <button
                type="button"
                disabled={loadingStorage}
                onClick={() => void fetchStorageStatus()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-[#E8E0D5] bg-[#FAF7F2] hover:bg-[#F2ECE3] text-xs font-medium text-[#5A4F47] disabled:opacity-50 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${loadingStorage ? 'motion-safe:animate-spin' : ''}`}
                  aria-hidden="true"
                />
                <span>刷新状态</span>
              </button>
            </div>

            {storageError ? (
              <div role="alert" className="rounded-xl bg-[#FDF0EF] border border-[#F0C8C5] px-3.5 py-2.5 text-xs text-[#9E342F]">
                读取存储状态失败：{storageError}
              </div>
            ) : !storageStatus ? (
              <div className="rounded-2xl bg-[#FAF7F2] border border-[#EFE8DC] p-5 flex items-center justify-center gap-2 text-xs text-[#7D7066]">
                <Loader2 className="w-4 h-4 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
                <span>正在统计数据库与媒体存储占用…</span>
              </div>
            ) : (
              <div className="space-y-3.5">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                  <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE2D7] px-3.5 py-3">
                    <div className="text-[11px] text-[#7D7066] flex items-center gap-1.5">
                      <HardDrive className="w-3.5 h-3.5 text-[#C86D4E]" aria-hidden="true" />
                      <span>数据总占用</span>
                    </div>
                    <div className="mt-1 text-base font-bold text-[#2C2520] tabular-nums">
                      {formatStorageBytes(storageStatus.total_bytes)}
                    </div>
                  </div>
                  <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE2D7] px-3.5 py-3">
                    <div className="text-[11px] text-[#7D7066] flex items-center gap-1.5">
                      <Database className="w-3.5 h-3.5 text-[#5E836D]" aria-hidden="true" />
                      <span>SQLite 主库 (DB)</span>
                    </div>
                    <div className="mt-1 text-base font-bold text-[#2C2520] tabular-nums">
                      {formatStorageBytes(storageStatus.db_size_bytes)}
                    </div>
                  </div>
                  <div className="rounded-2xl bg-[#FAF7F2] border border-[#EAE2D7] px-3.5 py-3">
                    <div className="text-[11px] text-[#7D7066] flex items-center gap-1.5">
                      <Database className="w-3.5 h-3.5 text-[#8A7D72]" aria-hidden="true" />
                      <span>SQLite WAL 日志</span>
                    </div>
                    <div className="mt-1 text-base font-bold text-[#2C2520] tabular-nums">
                      {formatStorageBytes(storageStatus.wal_size_bytes)}
                    </div>
                  </div>
                </div>

                {storageStatus.media_dirs.length > 0 && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                    {storageStatus.media_dirs.map((dir) => (
                      <div
                        key={dir.name}
                        data-testid={`settings-storage-dir-${dir.name}`}
                        className="rounded-xl border border-[#EFE8DC] bg-[#FCFBF8] px-3 py-2.5 flex items-center justify-between gap-2 min-w-0"
                      >
                        <div className="min-w-0">
                          <div className="text-xs font-semibold text-[#2C2520] truncate" title={dir.name}>
                            {STORAGE_DIR_LABELS[dir.name] ?? dir.name}
                          </div>
                          <div className="text-[11px] text-[#7D7066] tabular-nums">
                            {dir.exists ? `${dir.file_count} 个文件` : '目录未创建'}
                          </div>
                        </div>
                        <span className="text-xs font-mono font-semibold text-[#5A4F47] tabular-nums shrink-0">
                          {formatStorageBytes(dir.bytes)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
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

      {/* ===================================================================== */}
      {/* TAB 6: OPTIONAL TV EXTENSION                                          */}
      {/* ===================================================================== */}
      {activeTab === 'tv' && (
        <div role="tabpanel" aria-labelledby={`${settingsTabIdPrefix}-tv`}>
          <Suspense fallback={<SettingsPanelFallback label="正在加载电视扩展配置…" />}>
            <TvSettingsPanel onGoToProvidersTab={() => handleTabChange('providers')} />
          </Suspense>
        </div>
      )}

      {/* ===================================================================== */}
      {/* TAB 7: QQ MOBILE BRIDGE (ONEBOT V11)                                  */}
      {/* ===================================================================== */}
      {activeTab === 'qq-bridge' && (
        <div role="tabpanel" aria-labelledby={`${settingsTabIdPrefix}-qq-bridge`}>
          <Suspense fallback={<SettingsPanelFallback label="正在加载 QQ 手机桥接配置…" />}>
            <QqBridgeSettingsPanel />
          </Suspense>
        </div>
      )}

      {/* Lightweight Version & Update Jump Footer */}
      <footer
        data-testid="settings-version-footer"
        className="pt-3 mt-1 border-t border-[#EFE8DC] flex flex-wrap items-center justify-center gap-x-2 gap-y-1 text-xs text-[#8C7F74]"
      >
        <span className="font-mono tabular-nums">
          当前界面 {formatAppVersion(APP_WEB_VERSION)}
        </span>
        <span aria-hidden="true">·</span>
        <Link
          to="/keepalive#app-update"
          data-testid="settings-version-footer-link"
          className="inline-flex items-center py-1 px-1.5 rounded-lg text-[#B35B3D] hover:text-[#96452B] hover:bg-[#F5EFE6] font-medium motion-safe:transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
        >
          前往「保活与更新」检查更新 →
        </Link>
      </footer>

      <ConfirmDialog
        open={deleteConfirm !== null}
        title={
          deleteConfirm?.kind === 'provider'
            ? `删除供应商「${deleteConfirm.provider.name}」`
            : deleteConfirm?.kind === 'key_group'
              ? `删除 Key 分组「${deleteConfirm.group.name}」`
              : deleteConfirm?.kind === 'user_ref_image'
                ? '清除主角参考图'
                : deleteConfirm?.kind === 'auth_session'
                  ? `下线设备「${deleteConfirm.session.device_name || deleteConfirm.session.device_type}」`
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
                : deleteConfirm?.kind === 'auth_session'
                  ? '确定强制下线该设备吗？该设备上的登录凭证会立即失效，下次访问需重新输入密码登录。'
                  : ''
        }
        confirmLabel={
          deleteConfirm?.kind === 'user_ref_image'
            ? '确认清除'
            : deleteConfirm?.kind === 'auth_session'
              ? '确认踢下线'
              : '确认删除'
        }
        cancelLabel="取消"
        danger
        busy={
          deletingProviderId !== null ||
          deletingKeyGroupId !== null ||
          revokingSessionId !== null ||
          (deleteConfirm?.kind === 'user_ref_image' && profileFormBusy)
        }
        testId={
          deleteConfirm?.kind === 'user_ref_image'
            ? 'user-ref-confirm-dialog'
            : deleteConfirm?.kind === 'auth_session'
              ? 'session-revoke-confirm-dialog'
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
            : deleteConfirm?.kind === 'auth_session'
              ? 'session-revoke-confirm-ok-btn'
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
          } else if (pending.kind === 'auth_session') {
            void executeRevokeAuthSession(pending.session);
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
