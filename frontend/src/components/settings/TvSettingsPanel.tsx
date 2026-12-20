import { useCallback, useEffect, useId, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Eye,
  KeyRound,
  Loader2,
  MapPin,
  Mic,
  RefreshCw,
  RotateCcw,
  Save,
  Smartphone,
  Sparkles,
  Tv,
} from 'lucide-react';
import {
  DEFAULT_TV_CONFIG,
  DEFAULT_TV_MOBILE_PACKAGES,
  getTvConfig,
  updateTvConfig,
} from '../../api/tv';
import { api } from '../../lib/api';
import { formatProtocolBadge } from '../../lib/providerProtocolHelpers';
import type {
  TvConfig,
  TvConfigResponse,
  TvConfigUpdatePayload,
  TvMobileCompanionConfig,
} from '../../lib/tvTypes';
import type { Provider, ProviderKeyGroup, ProviderProtocol, TownPlace } from '../../lib/types';
import { useAppStore } from '../../stores/appStore';
import { ModelCombobox, type ModelComboboxGroup } from '../ModelCombobox';
import { DisclosureSection } from '../ui/DisclosureSection';

export interface TvSettingsPanelProps {
  onGoToProvidersTab?: () => void;
}

const CHAT_CAPABLE_PROTOCOLS = new Set<ProviderProtocol>([
  'openai_chat',
  'openai_responses',
  'gemini_native',
]);

const DEFAULT_PACKAGE_LABELS: Readonly<Record<string, string>> = {
  'com.ss.android.ugc.aweme': '抖音',
  'tv.danmaku.bili': '哔哩哔哩',
  'com.xingin.xhs': '小红书',
};

const CARD_CLS =
  'rounded-3xl border border-[#E8E0D5] bg-white p-4 sm:p-6 shadow-[0_2px_14px_rgba(44,37,32,0.04)] space-y-4 min-w-0';
const INSET_CLS =
  'rounded-2xl border border-[#EAE2D7] bg-[#FAF7F2]/80 p-3.5 sm:p-4 space-y-3 min-w-0';
const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_CLS =
  'w-full min-w-0 rounded-xl border border-[#DDD3C5] bg-white px-3 py-2 text-sm text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] disabled:bg-[#F3EFE9] disabled:text-[#9C8F84]';

type NumericFieldKey =
  | 'autoCooldown'
  | 'localInterval'
  | 'mobileInterval'
  | 'mobileDwell';

type NumericDrafts = Record<NumericFieldKey, string>;
type NumericErrors = Partial<Record<NumericFieldKey, string>>;

interface NumericFieldRule {
  label: string;
  min: number;
  max: number;
  unit: string;
  section: 'main' | 'mobile';
}

const NUMERIC_RULES: Record<NumericFieldKey, NumericFieldRule> = {
  autoCooldown: {
    label: '自动吐槽冷却间隔',
    min: 20,
    max: 300,
    unit: '秒',
    section: 'main',
  },
  localInterval: {
    label: '本地/同屏抽帧间隔',
    min: 3,
    max: 60,
    unit: '秒',
    section: 'main',
  },
  mobileInterval: {
    label: '手机端采样间隔',
    min: 2,
    max: 30,
    unit: '秒',
    section: 'mobile',
  },
  mobileDwell: {
    label: '划走防抖停留时长',
    min: 1,
    max: 15,
    unit: '秒',
    section: 'mobile',
  },
};

function validateIntDraft(raw: string, key: NumericFieldKey): string | null {
  const rule = NUMERIC_RULES[key];
  const trimmed = raw.trim();
  if (!trimmed) {
    return `请填写${rule.label}（${rule.min}–${rule.max} ${rule.unit}）`;
  }
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed) || !Number.isInteger(parsed)) {
    return `${rule.label}须为整数（${rule.min}–${rule.max} ${rule.unit}）`;
  }
  if (parsed < rule.min || parsed > rule.max) {
    return `${rule.label}需在 ${rule.min}–${rule.max} ${rule.unit}之间`;
  }
  return null;
}

function parsePackageLines(raw: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const part of raw.split(/[\r\n,，]+/)) {
    const pkg = part.trim();
    if (pkg && pkg.length <= 128 && !seen.has(pkg)) {
      seen.add(pkg);
      out.push(pkg);
    }
    if (out.length >= 30) break;
  }
  return out;
}

function getEnabledKeyGroups(provider?: Provider): ProviderKeyGroup[] {
  if (!provider?.key_groups || provider.key_groups.length === 0) return [];
  return provider.key_groups.filter((g) => g.enabled);
}

function isChatCapableEnabledProvider(provider: Provider): boolean {
  return provider.enabled && CHAT_CAPABLE_PROTOCOLS.has(provider.protocol);
}

function formatProviderSelectLabel(provider: Provider): string {
  const enabledGroups = getEnabledKeyGroups(provider).length;
  const parts = [provider.name, `· ${formatProtocolBadge(provider.protocol)}`];
  if (enabledGroups >= 2) parts.push(`(${enabledGroups}分组)`);
  if (!provider.enabled) parts.push('(已停用)');
  if (!CHAT_CAPABLE_PROTOCOLS.has(provider.protocol)) parts.push('(协议不适用)');
  return parts.join(' ');
}

function buildCanonicalSnapshot(
  config: TvConfig,
  activeWorldId: string,
  selectedRoomId: string,
  packagesText: string,
  numDrafts: NumericDrafts,
): string {
  const cleanRoom = selectedRoomId.trim();
  const nextRoomMap: Record<string, string> = { ...config.room_id_by_world };
  if (cleanRoom) {
    nextRoomMap[activeWorldId] = cleanRoom;
  } else {
    delete nextRoomMap[activeWorldId];
  }
  const sortedRoomEntries = Object.entries(nextRoomMap).sort(([a], [b]) => a.localeCompare(b));
  return JSON.stringify({
    enabled: config.enabled,
    rooms: sortedRoomEntries,
    vision_provider_id: config.vision_provider_id?.trim() || null,
    vision_provider_key_id: config.vision_provider_id?.trim()
      ? config.vision_provider_key_id?.trim() || null
      : null,
    vision_model_id: config.vision_provider_id?.trim()
      ? config.vision_model_id?.trim() || null
      : null,
    auto_comment_enabled: config.auto_comment_enabled,
    auto_comment_cooldown_sec: numDrafts.autoCooldown.trim(),
    auto_comment_max_speakers: config.auto_comment_max_speakers,
    attach_live_frame_to_chat: config.attach_live_frame_to_chat,
    local_capture_interval_sec: numDrafts.localInterval.trim(),
    stt_enabled: config.stt_enabled,
    stt_provider_id: config.stt_provider_id?.trim() || null,
    stt_provider_key_id: config.stt_provider_id?.trim()
      ? config.stt_provider_key_id?.trim() || null
      : null,
    stt_model_id: config.stt_provider_id?.trim()
      ? config.stt_model_id?.trim() || null
      : null,
    auto_browse_share_enabled: config.auto_browse_share_enabled,
    auto_browse_daily_limit_per_char: config.auto_browse_daily_limit_per_char,
    auto_browse_probability: config.auto_browse_probability,
    mobile_companion: {
      allowed_packages: parsePackageLines(packagesText),
      floating_bubble_enabled: config.mobile_companion.floating_bubble_enabled,
      capture_interval_sec: numDrafts.mobileInterval.trim(),
      dwell_debounce_sec: numDrafts.mobileDwell.trim(),
      internal_audio_enabled: config.mobile_companion.internal_audio_enabled,
    },
  });
}

function ToggleSwitch({
  id,
  checked,
  onChange,
  label,
  testId,
  disabled = false,
}: {
  id: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
  testId?: string;
  disabled?: boolean;
}) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      data-testid={testId}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-7 w-12 shrink-0 items-center rounded-full border p-0.5 motion-safe:transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${FOCUS_RING_CLS} ${
        checked
          ? 'border-[#B35B3D] bg-[#C86D4E]'
          : 'border-[#D5C9B9] bg-[#E8E0D5]'
      }`}
    >
      <span
        aria-hidden="true"
        className={`inline-block h-5 w-5 rounded-full bg-white shadow-xs motion-safe:transition-transform ${
          checked ? 'translate-x-5' : 'translate-x-0'
        }`}
      />
    </button>
  );
}

interface TvRouteSelectorProps {
  kind: 'vision' | 'stt';
  providers: Provider[];
  providerId: string | null;
  providerKeyId: string | null;
  modelId: string | null;
  emptyProviderLabel: string;
  modelPlaceholder: string;
  emptyModelPlaceholder: string;
  disabled?: boolean;
  onChange: (patch: {
    providerId: string | null;
    providerKeyId: string | null;
    modelId: string | null;
  }) => void;
}

function TvRouteSelector({
  kind,
  providers,
  providerId,
  providerKeyId,
  modelId,
  emptyProviderLabel,
  modelPlaceholder,
  emptyModelPlaceholder,
  disabled = false,
  onChange,
}: TvRouteSelectorProps) {
  const idPrefix = useId();
  const providerSelectId = `${idPrefix}-${kind}-provider`;
  const keyGroupSelectId = `${idPrefix}-${kind}-key-group`;

  const providerById = useMemo(() => new Map(providers.map((p) => [p.id, p])), [providers]);
  const eligibleProviders = useMemo(
    () => providers.filter(isChatCapableEnabledProvider),
    [providers],
  );
  const selectedProv = providerId ? providerById.get(providerId) : undefined;
  const isInvalidSelection = Boolean(selectedProv && !isChatCapableEnabledProvider(selectedProv));
  const isMissingSelection = Boolean(providerId && !selectedProv);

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

  const trimmedModel = (modelId ?? '').trim();
  const matchingEnabledGroups = trimmedModel
    ? enabledKeyGroups.filter((g) => g.models.includes(trimmedModel))
    : [];
  const selectedEnabledGroup = providerKeyId
    ? enabledKeyGroups.find((g) => g.id === providerKeyId)
    : undefined;
  const selectedAnyGroup = providerKeyId
    ? (selectedProv?.key_groups ?? []).find((g) => g.id === providerKeyId)
    : undefined;
  const isCustomUnsavedModel = trimmedModel.length > 0 && matchingEnabledGroups.length === 0;
  const isAmbiguousModel =
    trimmedModel.length > 0 && matchingEnabledGroups.length >= 2 && !selectedEnabledGroup;
  const isBoundToDisabledGroup = Boolean(providerKeyId && !selectedEnabledGroup);
  const showKeyGroupPicker =
    Boolean(selectedProv) &&
    isMultiKeyProvider &&
    (isCustomUnsavedModel || isAmbiguousModel || isBoundToDisabledGroup);

  const handleProviderChange = (nextPid: string) => {
    const cleaned = nextPid.trim();
    if (!cleaned) {
      onChange({ providerId: null, providerKeyId: null, modelId: null });
      return;
    }
    const nextProv = providerById.get(cleaned);
    const nextGroups = getEnabledKeyGroups(nextProv);
    const keepModel =
      trimmedModel && nextProv?.models?.includes(trimmedModel) ? trimmedModel : '';
    const matchedGroup = keepModel
      ? nextGroups.find((g) => g.models.includes(keepModel))
      : undefined;
    onChange({
      providerId: cleaned,
      providerKeyId: matchedGroup?.id ?? (nextGroups.length === 1 ? nextGroups[0].id : null),
      modelId: keepModel || null,
    });
  };

  const handleModelInputChange = (nextModel: string) => {
    const cleaned = nextModel.trim();
    let nextKeyId = providerKeyId;
    if (isMultiKeyProvider && cleaned) {
      const matches = enabledKeyGroups.filter((g) => g.models.includes(cleaned));
      if (matches.length === 1) {
        nextKeyId = matches[0].id;
      } else if (matches.length >= 2 && !matches.some((g) => g.id === providerKeyId)) {
        nextKeyId = null;
      }
    }
    onChange({
      providerId,
      providerKeyId: nextKeyId,
      modelId: nextModel || null,
    });
  };

  const handleSelectModelOption = (pickedModel: string, pickedGroupId: string | null) => {
    onChange({
      providerId,
      providerKeyId: pickedGroupId ?? providerKeyId,
      modelId: pickedModel,
    });
  };

  const groupBadge = !isMultiKeyProvider ? null : selectedEnabledGroup ? (
    <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#FCEEE8] border border-[#F2D9CC] text-[#B35B3D] text-[10px] font-medium max-w-[140px] shrink-0">
      <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
      <span className="truncate">{selectedEnabledGroup.name}</span>
    </span>
  ) : selectedAnyGroup ? (
    <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#FEF3E6] border border-[#F3D1A7] text-[#A85D16] text-[10px] font-medium max-w-[150px] shrink-0">
      <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
      <span className="truncate">{selectedAnyGroup.name} (已停用)</span>
    </span>
  ) : isAmbiguousModel ? (
    <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#FEF3E6] border border-[#F3D1A7] text-[#A85D16] text-[10px] font-medium shrink-0">
      <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
      <span>请选分组</span>
    </span>
  ) : trimmedModel && enabledKeyGroups[0] ? (
    <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#F2ECE3] border border-[#E5DBC9] text-[#6E6259] text-[10px] font-medium max-w-[150px] shrink-0">
      <KeyRound className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
      <span className="truncate">默认 · {enabledKeyGroups[0].name}</span>
    </span>
  ) : null;

  return (
    <div className="space-y-2.5 min-w-0">
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div className="min-w-0">
          <label htmlFor={providerSelectId} className="block text-xs font-medium text-[#5A4F47] mb-1">
            供应商
          </label>
          <select
            id={providerSelectId}
            data-testid={`tv-${kind}-provider`}
            value={providerId ?? ''}
            disabled={disabled}
            onChange={(e) => handleProviderChange(e.target.value)}
            className={`${INPUT_CLS} cursor-pointer`}
          >
            <option value="">{emptyProviderLabel}</option>
            {isInvalidSelection && selectedProv && (
              <option value={selectedProv.id}>{formatProviderSelectLabel(selectedProv)}</option>
            )}
            {isMissingSelection && providerId && (
              <option value={providerId}>{providerId}（已删除，请改选）</option>
            )}
            {eligibleProviders.map((prov) => (
              <option key={prov.id} value={prov.id}>
                {formatProviderSelectLabel(prov)}
              </option>
            ))}
          </select>
          {(isInvalidSelection || isMissingSelection) && (
            <p role="status" className="mt-1 text-[11px] leading-relaxed text-[#9C5214]">
              当前所选供应商已停用、协议不适用或已删除，请改选其他已启用对话协议供应商或切回默认。
            </p>
          )}
        </div>

        <div className="min-w-0">
          <div className="flex items-center justify-between gap-1.5 mb-1 min-w-0">
            <span className="text-xs font-medium text-[#5A4F47] truncate">
              模型 ID {savedModels.length > 0 ? `(已存 ${savedModels.length} 个)` : ''}
            </span>
            {groupBadge}
          </div>
          <ModelCombobox
            value={modelId ?? ''}
            onChange={handleModelInputChange}
            options={savedModels}
            groupedOptions={groupedOptions}
            selectedGroupId={isMultiKeyProvider ? (providerKeyId ?? null) : undefined}
            onSelectOption={isMultiKeyProvider ? handleSelectModelOption : undefined}
            disabled={disabled || !providerId}
            testId={`tv-${kind}-model`}
            placeholder={providerId ? modelPlaceholder : '请先选择供应商'}
            emptyPlaceholder={providerId ? emptyModelPlaceholder : '请先选择供应商'}
            ariaLabel={kind === 'vision' ? '视频视觉理解模型 ID' : '语音转文字模型 ID'}
          />
          {showKeyGroupPicker && (
            <div className="mt-1.5 flex items-center gap-1.5 min-w-0">
              <label
                htmlFor={keyGroupSelectId}
                className="inline-flex items-center gap-1 text-[11px] text-[#7D7066] shrink-0"
              >
                <KeyRound className="w-3 h-3 text-[#C86D4E]" aria-hidden="true" />
                <span>{isAmbiguousModel ? '指定分组' : 'Key 分组'}</span>
              </label>
              <select
                id={keyGroupSelectId}
                data-testid={`tv-${kind}-key-group`}
                value={providerKeyId ?? ''}
                disabled={disabled}
                onChange={(e) =>
                  onChange({
                    providerId,
                    providerKeyId: e.target.value.trim() || null,
                    modelId,
                  })
                }
                className="flex-1 min-w-0 px-2 py-1 rounded-lg bg-white border border-[#DDD3C5] text-[11px] text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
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
    </div>
  );
}

export function TvSettingsPanel({ onGoToProvidersTab }: TvSettingsPanelProps) {
  const activeWorld = useAppStore((s) => s.activeWorld);
  const storePlaces = useAppStore((s) => s.places);
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const idPrefix = useId();

  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const [serverMeta, setServerMeta] = useState<TvConfigResponse | null>(null);
  const [draft, setDraft] = useState<TvConfig>(DEFAULT_TV_CONFIG);
  const [selectedRoomId, setSelectedRoomId] = useState<string>('home_living');
  const [packagesText, setPackagesText] = useState<string>(DEFAULT_TV_MOBILE_PACKAGES.join('\n'));
  const [numDrafts, setNumDrafts] = useState<NumericDrafts>({
    autoCooldown: String(DEFAULT_TV_CONFIG.auto_comment_cooldown_sec),
    localInterval: String(DEFAULT_TV_CONFIG.local_capture_interval_sec),
    mobileInterval: String(DEFAULT_TV_CONFIG.mobile_companion.capture_interval_sec),
    mobileDwell: String(DEFAULT_TV_CONFIG.mobile_companion.dwell_debounce_sec),
  });
  const [numErrors, setNumErrors] = useState<NumericErrors>({});

  const [places, setPlaces] = useState<TownPlace[]>(storePlaces);
  const [providers, setProviders] = useState<Provider[]>([]);

  const [visionOpen, setVisionOpen] = useState(false);
  const [sttOpen, setSttOpen] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const activeWorldId = serverMeta?.active_world_id ?? activeWorld?.id ?? 'tide_town';
  const activeWorldName = activeWorld?.name ?? (activeWorldId === 'tide_town' ? '潮汐小镇' : activeWorldId);

  const hydrateFromResponse = useCallback((res: TvConfigResponse) => {
    const cfg = res.config;
    const roomId = res.active_room_id ?? cfg.room_id_by_world[res.active_world_id] ?? '';
    setServerMeta(res);
    setDraft(cfg);
    setSelectedRoomId(roomId);
    setPackagesText(cfg.mobile_companion.allowed_packages.join('\n'));
    setNumDrafts({
      autoCooldown: String(cfg.auto_comment_cooldown_sec),
      localInterval: String(cfg.local_capture_interval_sec),
      mobileInterval: String(cfg.mobile_companion.capture_interval_sec),
      mobileDwell: String(cfg.mobile_companion.dwell_debounce_sec),
    });
    setNumErrors({});
  }, []);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const [tvRes, placesRes, provList] = await Promise.all([
        getTvConfig(),
        api.getPlaces().catch(() => null),
        api.getProviders().catch(() => [] as Provider[]),
      ]);
      hydrateFromResponse(tvRes);
      if (placesRes?.places) {
        setPlaces(placesRes.places);
      }
      setProviders(provList);
    } catch (err) {
      const message = err instanceof Error ? err.message : '加载电视扩展配置失败';
      setLoadError(message);
      pushApiError(err, '加载电视扩展配置失败');
    } finally {
      setLoading(false);
    }
  }, [hydrateFromResponse, pushApiError]);

  useEffect(() => {
    void loadAll();
  }, [loadAll, activeWorld?.id]);

  const effectivePlaces = places.length > 0 ? places : storePlaces;

  const placeGroups = useMemo(() => {
    return [...effectivePlaces]
      .filter((p) => p.enabled !== false)
      .sort((a, b) => (a.sort_order ?? 0) - (b.sort_order ?? 0))
      .map((place) => {
        const floorMap = new Map((place.floors ?? []).map((f) => [f.id, f.name]));
        const hasMultiFloors = (place.floors?.length ?? 0) >= 2;
        const rooms = [...(place.rooms ?? [])]
          .filter((r) => r.enabled !== false)
          .sort((a, b) => (a.sort_order ?? 0) - (b.sort_order ?? 0))
          .map((room) => ({
            room,
            floorLabel: hasMultiFloors && room.floor_id ? floorMap.get(room.floor_id) ?? null : null,
          }));
        return { place, rooms };
      })
      .filter((g) => g.rooms.length > 0);
  }, [effectivePlaces]);

  const enabledRoomLookup = useMemo(() => {
    const map = new Map<string, { placeName: string; roomName: string }>();
    for (const group of placeGroups) {
      for (const { room } of group.rooms) {
        map.set(room.id, { placeName: group.place.name, roomName: room.name });
      }
    }
    return map;
  }, [placeGroups]);

  const selectedRoomInfo = selectedRoomId ? enabledRoomLookup.get(selectedRoomId) ?? null : null;
  const isDraftRoomValid = Boolean(selectedRoomInfo);

  const savedSnapshot = useMemo(() => {
    if (!serverMeta) return '';
    const savedCfg = serverMeta.config;
    const savedRoom =
      serverMeta.active_room_id ?? savedCfg.room_id_by_world[serverMeta.active_world_id] ?? '';
    return buildCanonicalSnapshot(
      savedCfg,
      serverMeta.active_world_id,
      savedRoom,
      savedCfg.mobile_companion.allowed_packages.join('\n'),
      {
        autoCooldown: String(savedCfg.auto_comment_cooldown_sec),
        localInterval: String(savedCfg.local_capture_interval_sec),
        mobileInterval: String(savedCfg.mobile_companion.capture_interval_sec),
        mobileDwell: String(savedCfg.mobile_companion.dwell_debounce_sec),
      },
    );
  }, [serverMeta]);

  const currentSnapshot = useMemo(() => {
    if (!serverMeta) return '';
    return buildCanonicalSnapshot(draft, activeWorldId, selectedRoomId, packagesText, numDrafts);
  }, [serverMeta, draft, activeWorldId, selectedRoomId, packagesText, numDrafts]);

  const isDirty = Boolean(serverMeta) && currentSnapshot !== savedSnapshot;

  useEffect(() => {
    if (isDirty) {
      setSavedNotice(null);
    }
  }, [isDirty]);

  const providerNameById = useMemo(
    () => new Map(providers.map((p) => [p.id, p.name])),
    [providers],
  );
  const providerById = useMemo(() => new Map(providers.map((p) => [p.id, p])), [providers]);

  const handleNumericChange = (key: NumericFieldKey, rawValue: string) => {
    setNumDrafts((prev) => ({ ...prev, [key]: rawValue }));
    setNumErrors((prev) => {
      if (!prev[key]) return prev;
      if (validateIntDraft(rawValue, key) !== null) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  };

  const handleNumericBlur = (key: NumericFieldKey, rawValue: string) => {
    const err = validateIntDraft(rawValue, key);
    setNumErrors((prev) => {
      if (!err) {
        if (!prev[key]) return prev;
        const next = { ...prev };
        delete next[key];
        return next;
      }
      return { ...prev, [key]: err };
    });
  };

  const handleResetDraft = () => {
    if (!serverMeta) return;
    hydrateFromResponse(serverMeta);
    setSavedNotice(null);
  };

  const handleSave = async () => {
    if (!serverMeta || !isDirty || saving) return;

    // 1. Validate numeric fields
    const nextErrors: NumericErrors = {};
    let firstInvalidKey: NumericFieldKey | null = null;
    for (const key of Object.keys(NUMERIC_RULES) as NumericFieldKey[]) {
      const err = validateIntDraft(numDrafts[key], key);
      if (err) {
        nextErrors[key] = err;
        if (!firstInvalidKey) firstInvalidKey = key;
      }
    }
    if (firstInvalidKey) {
      setNumErrors(nextErrors);
      if (NUMERIC_RULES[firstInvalidKey].section === 'mobile') {
        setMobileOpen(true);
      }
      pushToast({
        type: 'error',
        code: 'VALIDATION_ERROR',
        message: nextErrors[firstInvalidKey] || '请检查参数数值范围',
      });
      return;
    }

    // 2. Validate selected room when enabling TV
    const cleanRoomId = selectedRoomId.trim();
    if (draft.enabled && !enabledRoomLookup.has(cleanRoomId)) {
      pushToast({
        type: 'error',
        code: 'VALIDATION_ERROR',
        message:
          enabledRoomLookup.size === 0
            ? '当前世界暂无可用房间，请先在「世界与地图」启用至少 1 个房间'
            : '启用电视扩展前，请先为当前世界选择 1 个有效摆放房间',
      });
      return;
    }

    // 3. Validate Vision route selection (either completely empty or valid provider + model)
    const visionPid = draft.vision_provider_id?.trim() || null;
    const visionMid = draft.vision_model_id?.trim() || null;
    if (visionPid) {
      const prov = providerById.get(visionPid);
      if (!prov || !isChatCapableEnabledProvider(prov)) {
        setVisionOpen(true);
        pushToast({
          type: 'error',
          code: 'VALIDATION_ERROR',
          message: '所选视频视觉供应商已停用或协议不适用，请改选或切回默认自动回退',
        });
        return;
      }
      if (!visionMid) {
        setVisionOpen(true);
        pushToast({
          type: 'error',
          code: 'VALIDATION_ERROR',
          message: '已指定视频视觉供应商，请同时选择或填写模型 ID',
        });
        return;
      }
    }

    // 4. Validate STT route selection (if provider selected, require enabled chat protocol + model)
    const sttPid = draft.stt_provider_id?.trim() || null;
    const sttMid = draft.stt_model_id?.trim() || null;
    if (sttPid) {
      const prov = providerById.get(sttPid);
      if (!prov || !isChatCapableEnabledProvider(prov)) {
        setSttOpen(true);
        pushToast({
          type: 'error',
          code: 'VALIDATION_ERROR',
          message: '所选语音转文字供应商已停用或协议不适用，请改选或清空',
        });
        return;
      }
      if (!sttMid) {
        setSttOpen(true);
        pushToast({
          type: 'error',
          code: 'VALIDATION_ERROR',
          message: '已指定语音转文字供应商，请同时选择或填写模型 ID',
        });
        return;
      }
    }

    const nextRoomMap: Record<string, string> = { ...draft.room_id_by_world };
    if (cleanRoomId) {
      nextRoomMap[activeWorldId] = cleanRoomId;
    } else {
      delete nextRoomMap[activeWorldId];
    }

    const mobileCompanion: TvMobileCompanionConfig = {
      allowed_packages: parsePackageLines(packagesText),
      floating_bubble_enabled: draft.mobile_companion.floating_bubble_enabled,
      capture_interval_sec: Number(numDrafts.mobileInterval.trim()),
      dwell_debounce_sec: Number(numDrafts.mobileDwell.trim()),
      internal_audio_enabled: draft.mobile_companion.internal_audio_enabled,
    };

    const payload: TvConfigUpdatePayload = {
      enabled: draft.enabled,
      room_id_by_world: nextRoomMap,
      active_world_room_id: cleanRoomId || null,
      vision_provider_id: visionPid,
      vision_provider_key_id: visionPid ? draft.vision_provider_key_id?.trim() || null : null,
      vision_model_id: visionPid ? visionMid : null,
      auto_comment_enabled: draft.auto_comment_enabled,
      auto_comment_cooldown_sec: Number(numDrafts.autoCooldown.trim()),
      auto_comment_max_speakers: draft.auto_comment_max_speakers,
      attach_live_frame_to_chat: draft.attach_live_frame_to_chat,
      local_capture_interval_sec: Number(numDrafts.localInterval.trim()),
      stt_enabled: draft.stt_enabled,
      stt_provider_id: sttPid,
      stt_provider_key_id: sttPid ? draft.stt_provider_key_id?.trim() || null : null,
      stt_model_id: sttPid ? sttMid : null,
      auto_browse_share_enabled: draft.auto_browse_share_enabled,
      auto_browse_daily_limit_per_char: draft.auto_browse_daily_limit_per_char,
      auto_browse_probability: draft.auto_browse_probability,
      mobile_companion: mobileCompanion,
    };

    setSaving(true);
    try {
      const updated = await updateTvConfig(payload);
      hydrateFromResponse(updated);
      const timeLabel = new Date().toLocaleTimeString('zh-CN', {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      });
      setSavedNotice(`已保存（${timeLabel}）`);
      pushToast({ type: 'success', message: '电视扩展配置已保存生效' });
    } catch (err) {
      pushApiError(err, '保存电视扩展配置失败');
    } finally {
      setSaving(false);
    }
  };

  const visionSummary = useMemo(() => {
    if (draft.vision_provider_id && draft.vision_model_id) {
      const name = providerNameById.get(draft.vision_provider_id) ?? draft.vision_provider_id;
      return `${name} · ${draft.vision_model_id}`;
    }
    return '默认自动回退（复用现有视觉/主模型）';
  }, [draft.vision_provider_id, draft.vision_model_id, providerNameById]);

  const sttSummary = useMemo(() => {
    if (!draft.stt_enabled) return '未开启（纯画面模式）';
    if (draft.stt_provider_id && draft.stt_model_id) {
      const name = providerNameById.get(draft.stt_provider_id) ?? draft.stt_provider_id;
      return `已开启 · ${name} · ${draft.stt_model_id}`;
    }
    return '已开启 · 待选择模型（暂纯画面）';
  }, [draft.stt_enabled, draft.stt_provider_id, draft.stt_model_id, providerNameById]);

  const parsedPackages = useMemo(() => parsePackageLines(packagesText), [packagesText]);
  const mobileSummary = `${parsedPackages.length} 个白名单 App · ${
    draft.mobile_companion.floating_bubble_enabled ? '悬浮气泡开' : '仅通知横幅'
  }${draft.mobile_companion.internal_audio_enabled ? ' · 内录开' : ''}`;

  const showMissingRoomWarning = useMemo(() => {
    if (!serverMeta) return false;
    const savedRoom = serverMeta.active_room_id ?? '';
    if (serverMeta.missing_room_warning && selectedRoomId === savedRoom) return true;
    if (selectedRoomId.trim() !== '' && !isDraftRoomValid) return true;
    if (draft.enabled && !isDraftRoomValid) return true;
    return false;
  }, [serverMeta, isDraftRoomValid, selectedRoomId, draft.enabled]);

  const showUnselectedRoomHint = Boolean(
    serverMeta && !showMissingRoomWarning && !isDraftRoomValid && !draft.enabled,
  );

  if (loading) {
    return (
      <div
        data-testid="tv-settings-loading"
        className={`${CARD_CLS} flex items-center justify-center py-12 text-sm text-[#7D7066]`}
      >
        <Loader2 className="w-4 h-4 mr-2 motion-safe:animate-spin text-[#C86D4E]" aria-hidden="true" />
        <span>正在加载电视扩展配置…</span>
      </div>
    );
  }

  return (
    <div data-testid="tv-settings-panel" className="space-y-4 min-w-0">
      {loadError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#F3C4C1] bg-[#FDF0EF] px-4 py-3 text-xs text-[#9E2F2A]"
        >
          <span className="break-words">配置加载失败：{loadError}</span>
          <button
            type="button"
            onClick={() => void loadAll()}
            className={`inline-flex items-center gap-1.5 rounded-xl border border-[#EBC4B5] bg-white px-3 py-1.5 font-medium hover:bg-[#FDF5F4] cursor-pointer ${FOCUS_RING_CLS}`}
          >
            <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>重试</span>
          </button>
        </div>
      )}

      {/* ① 顶部总开关卡片 */}
      <section className={CARD_CLS}>
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3 min-w-0">
            <div
              className={`w-10 h-10 rounded-2xl border flex items-center justify-center shrink-0 ${
                draft.enabled
                  ? 'bg-[#FCEEE8] border-[#E8BFA9] text-[#B35B3D]'
                  : 'bg-[#FAF7F2] border-[#E8E0D5] text-[#8C7F74]'
              }`}
            >
              <Tv className="w-5 h-5" aria-hidden="true" />
            </div>
            <div className="min-w-0 space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <label
                  htmlFor={`${idPrefix}-tv-enabled`}
                  className="text-base font-semibold text-[#2C2520] cursor-pointer"
                >
                  启用「电视」扩展
                </label>
                <span
                  className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                    draft.enabled
                      ? 'border-[#C9E0CF] bg-[#ECF4EE] text-[#355A44]'
                      : 'border-[#E2D9CE] bg-[#F3EFE9] text-[#6E6259]'
                  }`}
                >
                  {draft.enabled ? '已开启' : '已关闭'}
                </span>
              </div>
              <p className="text-xs text-[#6E6259] leading-relaxed">
                关闭时零界面干扰与零上下文开销；开启后前往选定房间即可与同屋清醒居民一起看视频（支持 B 站链接、抖音链接、本地视频零上传与 PC 同屏共享）。
              </p>
            </div>
          </div>

          <ToggleSwitch
            id={`${idPrefix}-tv-enabled`}
            testId="tv-enabled-toggle"
            checked={draft.enabled}
            onChange={(next) => setDraft((prev) => ({ ...prev, enabled: next }))}
            label="启用电视扩展"
          />
        </div>

        {/* 快捷状态摘要横条 */}
        <div className="rounded-2xl border border-[#EAE2D7] bg-[#FAF7F2] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-[#5A4F47]">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 min-w-0">
            <span className="inline-flex items-center gap-1.5 min-w-0">
              <MapPin className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span className="truncate">
                当前世界：
                <strong className="font-semibold text-[#2C2520]">{activeWorldName}</strong>
              </span>
            </span>
            <span className="text-[#CFC5B8]" aria-hidden="true">
              |
            </span>
            <span className="truncate">
              摆放房间：
              {selectedRoomInfo ? (
                <strong className="font-semibold text-[#B35B3D]">
                  {selectedRoomInfo.placeName} · {selectedRoomInfo.roomName}
                </strong>
              ) : (
                <strong className="font-semibold text-[#A85D16]">未选择有效房间</strong>
              )}
            </span>
          </div>
          <span className="text-[11px] text-[#8C7F74]">
            想邀角色一起看，直接用现有「约她一起」即可
          </span>
        </div>
      </section>

      {/* ② 当前世界摆放房间选择卡片 */}
      <section className={CARD_CLS}>
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0">
            <h2 className="flex items-center gap-2 text-sm sm:text-base font-semibold text-[#2C2520]">
              <MapPin className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
              <span>摆放房间（每世界 1 间）</span>
            </h2>
            <p className="mt-0.5 text-xs text-[#6E6259]">
              为当前世界「{activeWorldName}」挑选 1 个放置电视的房间，切换世界后各世界独立记忆。
            </p>
          </div>
          {selectedRoomInfo && (
            <span className="inline-flex items-center gap-1 rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2.5 py-1 text-[11px] font-medium text-[#B35B3D] shrink-0">
              <Tv className="w-3 h-3 shrink-0" aria-hidden="true" />
              <span>{selectedRoomInfo.roomName}</span>
            </span>
          )}
        </div>

        {showMissingRoomWarning && (
          <div
            role="alert"
            data-testid="tv-missing-room-warning"
            className="rounded-2xl border border-[#F0CFA3] bg-[#FEF6EB] px-3.5 py-3 flex items-start gap-2.5 text-xs text-[#8F4F14]"
          >
            <AlertTriangle className="w-4 h-4 text-[#C97A2B] shrink-0 mt-0.5" aria-hidden="true" />
            <div className="min-w-0 space-y-0.5 leading-relaxed">
              <p className="font-semibold">
                {serverMeta?.missing_room_warning ||
                  (selectedRoomId.trim()
                    ? '当前世界原电视摆放房间已不可用，请从下方重新选择 1 个房间。'
                    : '启用电视扩展前，请先从下方为当前世界选择 1 个摆放房间。')}
              </p>
              <p className="text-[11px] text-[#9C6226]">
                选定新房间并点击底部「保存电视配置」后即可生效。
              </p>
            </div>
          </div>
        )}

        {showUnselectedRoomHint && (
          <div className="rounded-2xl border border-[#E5DBC9] bg-[#FAF7F2] px-3.5 py-2.5 text-xs text-[#6E6259]">
            当前世界尚未指定电视房间，开启上方总开关前请从下方任选 1 间放置电视。
          </div>
        )}

        {!showMissingRoomWarning &&
          serverMeta?.missing_room_warning &&
          isDraftRoomValid &&
          isDirty && (
            <div
              role="status"
              className="rounded-2xl border border-[#CFE3D6] bg-[#EEF5F0] px-3.5 py-2.5 flex items-center gap-2 text-xs text-[#355A44]"
            >
              <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>已重新选定「{selectedRoomInfo?.roomName}」，点击底部保存后生效。</span>
            </div>
          )}

        {placeGroups.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-[#DFD5C7] bg-[#FAF7F2] px-4 py-6 text-center text-xs text-[#7D7066]">
            当前世界暂无可用房间，请先在「世界与地图」标签页启用或新建房间。
          </div>
        ) : (
          <fieldset className="space-y-3.5 min-w-0">
            <legend className="sr-only">选择当前世界放置电视的房间</legend>
            {placeGroups.map(({ place, rooms }) => (
              <div key={place.id} className={INSET_CLS}>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#2C2520] truncate">
                    {place.name}
                  </span>
                  <span className="text-[11px] text-[#8C7F74] shrink-0">{rooms.length} 间</span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                  {rooms.map(({ room, floorLabel }) => {
                    const checked = selectedRoomId === room.id;
                    return (
                      <label
                        key={room.id}
                        data-testid={`tv-room-option-${room.id}`}
                        className={`relative flex items-start gap-2.5 rounded-xl border p-3 cursor-pointer motion-safe:transition-colors min-w-0 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[#B35B3D] ${
                          checked
                            ? 'border-[#C86D4E] bg-[#FFF8F4] shadow-xs'
                            : 'border-[#E5DBC9] bg-white hover:border-[#D9A791] hover:bg-[#FCF9F5]'
                        }`}
                      >
                        <input
                          type="radio"
                          name={`${idPrefix}-tv-room`}
                          value={room.id}
                          checked={checked}
                          onChange={() => setSelectedRoomId(room.id)}
                          className="sr-only"
                        />
                        <span
                          aria-hidden="true"
                          className={`mt-0.5 w-4 h-4 rounded-full border flex items-center justify-center shrink-0 ${
                            checked
                              ? 'border-[#C86D4E] bg-[#C86D4E] text-white'
                              : 'border-[#CFC5B8] bg-[#FAF7F2]'
                          }`}
                        >
                          {checked && <Check className="w-2.5 h-2.5" />}
                        </span>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <span className="text-xs font-semibold text-[#2C2520] truncate">
                              {room.name}
                            </span>
                            {floorLabel && (
                              <span className="px-1.5 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E8E0D5] text-[10px] text-[#7D7066] shrink-0">
                                {floorLabel}
                              </span>
                            )}
                          </div>
                          {room.description && (
                            <p className="mt-0.5 text-[11px] text-[#8C7F74] truncate">
                              {room.description}
                            </p>
                          )}
                        </div>
                        {checked && (
                          <Tv
                            className="w-3.5 h-3.5 text-[#C86D4E] shrink-0 mt-0.5"
                            aria-hidden="true"
                          />
                        )}
                      </label>
                    );
                  })}
                </div>
              </div>
            ))}
          </fieldset>
        )}
      </section>

      {/* ③ 伴看互动卡片 */}
      <section className={CARD_CLS}>
        <div>
          <h2 className="flex items-center gap-2 text-sm sm:text-base font-semibold text-[#2C2520]">
            <Sparkles className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <span>伴看互动与采样节奏</span>
          </h2>
          <p className="mt-0.5 text-xs text-[#6E6259]">
            控制同屋居民看视频时的主动搭话频率、抽帧间隔与视觉 token 成本
          </p>
        </div>

        {/* 自动伴看吐槽 */}
        <div className={INSET_CLS}>
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0 space-y-0.5">
              <label
                htmlFor={`${idPrefix}-auto-comment`}
                className="text-xs sm:text-sm font-semibold text-[#2C2520] cursor-pointer"
              >
                自动伴看吐槽
              </label>
              <p className="text-[11px] text-[#7D7066] leading-relaxed">
                默认关闭（推荐手动点「看这幕」或直接聊天）；开启后视频播放期间会按冷却间隔偶发吐槽，你发消息或打字时立即退让。
              </p>
            </div>
            <ToggleSwitch
              id={`${idPrefix}-auto-comment`}
              testId="tv-auto-comment-toggle"
              checked={draft.auto_comment_enabled}
              onChange={(next) =>
                setDraft((prev) => ({ ...prev, auto_comment_enabled: next }))
              }
              label="自动伴看吐槽"
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
            <div className="min-w-0">
              <label
                htmlFor={`${idPrefix}-auto-cooldown`}
                className="block text-xs font-medium text-[#5A4F47] mb-1"
              >
                冷却间隔（20–300 秒）
              </label>
              <div className="flex items-center gap-2">
                <input
                  id={`${idPrefix}-auto-cooldown`}
                  data-testid="tv-auto-comment-cooldown"
                  type="number"
                  inputMode="numeric"
                  min={20}
                  max={300}
                  step={5}
                  value={numDrafts.autoCooldown}
                  onChange={(e) => handleNumericChange('autoCooldown', e.target.value)}
                  onBlur={(e) => handleNumericBlur('autoCooldown', e.target.value)}
                  aria-invalid={Boolean(numErrors.autoCooldown)}
                  className={INPUT_CLS}
                />
                <span className="text-xs text-[#7D7066] shrink-0">秒</span>
              </div>
              {numErrors.autoCooldown ? (
                <p role="alert" className="mt-1 text-[11px] text-[#A63530]">
                  {numErrors.autoCooldown}
                </p>
              ) : (
                <p className="mt-1 text-[11px] text-[#8C7F74]">
                  两次自动伴看发言之间的最短冷却时间
                </p>
              )}
            </div>

            <div className="min-w-0">
              <span className="block text-xs font-medium text-[#5A4F47] mb-1">
                单次最多发言人数（1–3 人）
              </span>
              <div className="grid grid-cols-3 gap-1.5" role="group" aria-label="单次最多发言人数">
                {([1, 2, 3] as const).map((count) => {
                  const active = draft.auto_comment_max_speakers === count;
                  return (
                    <button
                      key={count}
                      type="button"
                      data-testid={`tv-auto-comment-max-speakers-${count}`}
                      aria-pressed={active}
                      onClick={() =>
                        setDraft((prev) => ({ ...prev, auto_comment_max_speakers: count }))
                      }
                      className={`min-h-[38px] rounded-xl border px-2.5 py-1.5 text-xs font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                        active
                          ? 'border-[#C86D4E] bg-[#C86D4E] text-white shadow-xs'
                          : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'
                      }`}
                    >
                      {count} 人{count === 1 ? ' · 推荐' : ''}
                    </button>
                  );
                })}
              </div>
              <p className="mt-1 text-[11px] text-[#8C7F74]">
                同屋多位清醒居民在场时，单轮自动伴看最多接话人数
              </p>
            </div>
          </div>
        </div>

        {/* 无聊时自主刷片分享 */}
        <div className={INSET_CLS} data-testid="tv-auto-browse-share-section">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0 space-y-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <label
                  htmlFor={`${idPrefix}-auto-browse-share`}
                  className="text-xs sm:text-sm font-semibold text-[#2C2520] cursor-pointer"
                >
                  无聊时自主刷片分享
                </label>
                <span
                  className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                    draft.auto_browse_share_enabled
                      ? 'border-[#C9E0CF] bg-[#ECF4EE] text-[#355A44]'
                      : 'border-[#E2D9CE] bg-[#F3EFE9] text-[#6E6259]'
                  }`}
                >
                  {draft.auto_browse_share_enabled ? '已开启' : '已关闭'}
                </span>
              </div>
              <p className="text-[11px] text-[#6E6259] leading-relaxed">
                在电视房间空闲无聊时，居民有几率自己刷 B 站热门视频并把感兴趣的分享给你；不会擅自打开或切换电视。
              </p>
            </div>
            <ToggleSwitch
              id={`${idPrefix}-auto-browse-share`}
              testId="tv-auto-browse-share-toggle"
              checked={draft.auto_browse_share_enabled}
              onChange={(next) =>
                setDraft((prev) => ({ ...prev, auto_browse_share_enabled: next }))
              }
              label="无聊时自主刷片分享"
            />
          </div>

          <div
            className={`pt-1 space-y-1.5 min-w-0 ${
              draft.auto_browse_share_enabled ? '' : 'opacity-65'
            }`}
          >
            <span className="block text-xs font-medium text-[#5A4F47]">
              每位角色每日分享上限（1–5 次）
            </span>
            <div
              className="grid grid-cols-3 sm:grid-cols-5 gap-1.5"
              role="group"
              aria-label="每位角色每日分享上限"
            >
              {([1, 2, 3, 4, 5] as const).map((limit) => {
                const active = draft.auto_browse_daily_limit_per_char === limit;
                return (
                  <button
                    key={limit}
                    type="button"
                    data-testid={`tv-auto-browse-daily-limit-${limit}`}
                    aria-pressed={active}
                    onClick={() =>
                      setDraft((prev) => ({
                        ...prev,
                        auto_browse_daily_limit_per_char: limit,
                      }))
                    }
                    className={`min-h-[38px] rounded-xl border px-2 py-1.5 text-xs font-medium whitespace-nowrap motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
                      active
                        ? 'border-[#B35B3D] bg-[#B35B3D] text-white shadow-xs'
                        : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'
                    }`}
                  >
                    {limit} 次{limit === 2 ? ' · 默认' : ''}
                  </button>
                );
              })}
            </div>
            <p className="text-[11px] text-[#7D7066]">
              每位居民每天最多主动分享的视频条数（默认 2 次）；关闭电视总开关时零后台请求。
            </p>
          </div>
        </div>

        {/* 本地/同屏抽帧间隔 */}
        <div className={INSET_CLS}>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-start">
            <div className="min-w-0">
              <label
                htmlFor={`${idPrefix}-local-interval`}
                className="block text-xs sm:text-sm font-semibold text-[#2C2520] mb-0.5"
              >
                本地 / 同屏抽帧间隔（3–60 秒）
              </label>
              <p className="text-[11px] text-[#7D7066] leading-relaxed">
                播放本地视频或 PC 共享标签页时的抽帧采样间隔；静止画面与快速划走会自动跳过，不浪费视觉额度。
              </p>
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <input
                  id={`${idPrefix}-local-interval`}
                  data-testid="tv-local-capture-interval"
                  type="number"
                  inputMode="numeric"
                  min={3}
                  max={60}
                  step={1}
                  value={numDrafts.localInterval}
                  onChange={(e) => handleNumericChange('localInterval', e.target.value)}
                  onBlur={(e) => handleNumericBlur('localInterval', e.target.value)}
                  aria-invalid={Boolean(numErrors.localInterval)}
                  className={INPUT_CLS}
                />
                <span className="text-xs text-[#7D7066] shrink-0">秒</span>
              </div>
              {numErrors.localInterval && (
                <p role="alert" className="mt-1 text-[11px] text-[#A63530]">
                  {numErrors.localInterval}
                </p>
              )}
            </div>
          </div>
        </div>

        {/* 向主对话附带当前画面帧 */}
        <div className={INSET_CLS}>
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0 space-y-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <label
                  htmlFor={`${idPrefix}-attach-frame`}
                  className="text-xs sm:text-sm font-semibold text-[#2C2520] cursor-pointer"
                >
                  向主对话附带当前画面帧
                </label>
                <span className="inline-flex items-center rounded-full border border-[#D4E2D8] bg-[#EEF5F0] px-2 py-0.5 text-[10px] font-medium text-[#355A44]">
                  默认关 · 更省钱
                </span>
              </div>
              <p className="text-[11px] text-[#7D7066] leading-relaxed">
                默认同屋角色共享 1 次视觉文字摘要（不重复送图）；开启后每轮仅给首位发言角色附带 1 张实时画面帧（瞬时透传、绝不写入历史附件）。
              </p>
            </div>
            <ToggleSwitch
              id={`${idPrefix}-attach-frame`}
              testId="tv-attach-frame-toggle"
              checked={draft.attach_live_frame_to_chat}
              onChange={(next) =>
                setDraft((prev) => ({ ...prev, attach_live_frame_to_chat: next }))
              }
              label="向主对话附带当前画面帧"
            />
          </div>
        </div>
      </section>

      {/* ④ 高级配置（渐进披露） */}
      <section className={CARD_CLS}>
        <div>
          <h2 className="text-sm sm:text-base font-semibold text-[#2C2520]">高级模型与伴刷预设</h2>
          <p className="mt-0.5 text-xs text-[#6E6259]">
            开箱即用无需配置；按需展开指定专用视觉模型、语音转文字（STT）或二期手机伴刷偏好
          </p>
        </div>

        <div className="space-y-3">
          {/* 4-1 视频视觉理解模型 */}
          <DisclosureSection
            testId="tv-disclosure-vision"
            icon={<Eye className="w-4 h-4" />}
            title="视频视觉理解模型"
            description="用于概括视频封面、本地关键帧与同屏画面；未指定时自动回退现有视觉 / 主模型"
            summary={visionSummary}
            open={visionOpen}
            onOpenChange={setVisionOpen}
          >
            <p className="text-xs text-[#6E6259] leading-relaxed">
              默认自动按「日程动态改写视觉模型 → 通用工具模型 → 主力对话模型」顺序回退。你也可以单独指定一个便宜且带视觉能力的对话协议供应商（OpenAI Chat / Responses / Gemini Native）。
            </p>

            <TvRouteSelector
              kind="vision"
              providers={providers}
              providerId={draft.vision_provider_id}
              providerKeyId={draft.vision_provider_key_id}
              modelId={draft.vision_model_id}
              emptyProviderLabel="默认自动回退（复用现有视觉/主模型）"
              modelPlaceholder="下拉选择或手输视觉模型 ID"
              emptyModelPlaceholder="输入支持视觉的模型 ID（如 gemini-2.5-flash、gpt-4o-mini）"
              onChange={({ providerId, providerKeyId, modelId }) =>
                setDraft((prev) => ({
                  ...prev,
                  vision_provider_id: providerId,
                  vision_provider_key_id: providerKeyId,
                  vision_model_id: modelId,
                }))
              }
            />

            {providers.filter(isChatCapableEnabledProvider).length === 0 && onGoToProvidersTab && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#EAE2D7] bg-white px-3 py-2 text-xs text-[#6E6259]">
                <span>尚未配置已启用的对话协议供应商</span>
                <button
                  type="button"
                  onClick={onGoToProvidersTab}
                  className={`text-[#B35B3D] font-medium hover:underline cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  前往「模型供应商与分配」添加
                </button>
              </div>
            )}
          </DisclosureSection>

          {/* 4-2 语音转文字（STT，可选） */}
          <DisclosureSection
            testId="tv-disclosure-stt"
            icon={<Mic className="w-4 h-4" />}
            title="语音转文字（STT，可选）"
            description="用于 PC 共享标签页音频与二期手机内录音频；未配置时自动纯画面模式"
            summary={sttSummary}
            open={sttOpen}
            onOpenChange={setSttOpen}
          >
            <div className="flex items-start justify-between gap-3 rounded-xl border border-[#EAE2D7] bg-white px-3.5 py-3">
              <div className="min-w-0 space-y-0.5">
                <label
                  htmlFor={`${idPrefix}-stt-enabled`}
                  className="text-xs font-semibold text-[#2C2520] cursor-pointer"
                >
                  启用语音转文字（STT）
                </label>
                <p className="text-[11px] text-[#7D7066] leading-relaxed">
                  支持 OpenAI 兼容 <code className="font-mono">/audio/transcriptions</code>（如{' '}
                  <code className="font-mono">whisper-1</code> /{' '}
                  <code className="font-mono">gpt-4o-mini-transcribe</code>）或 Gemini Native 音频理解模型。
                </p>
              </div>
              <ToggleSwitch
                id={`${idPrefix}-stt-enabled`}
                testId="tv-stt-enabled-toggle"
                checked={draft.stt_enabled}
                onChange={(next) => setDraft((prev) => ({ ...prev, stt_enabled: next }))}
                label="启用语音转文字"
              />
            </div>

            <TvRouteSelector
              kind="stt"
              providers={providers}
              providerId={draft.stt_provider_id}
              providerKeyId={draft.stt_provider_key_id}
              modelId={draft.stt_model_id}
              emptyProviderLabel="（未指定 STT 供应商 · 仅走纯画面模式）"
              modelPlaceholder="下拉选择或手输转写模型 ID"
              emptyModelPlaceholder="输入音频转写模型 ID（如 whisper-1、gemini-2.5-flash）"
              onChange={({ providerId, providerKeyId, modelId }) =>
                setDraft((prev) => ({
                  ...prev,
                  stt_provider_id: providerId,
                  stt_provider_key_id: providerKeyId,
                  stt_model_id: modelId,
                }))
              }
            />

            {draft.stt_enabled && (!draft.stt_provider_id || !draft.stt_model_id?.trim()) && (
              <p
                role="status"
                className="rounded-xl border border-[#F0CFA3] bg-[#FEF6EB] px-3 py-2 text-[11px] text-[#8F4F14] leading-relaxed"
              >
                已开启 STT 开关，但尚未完整指定供应商与模型；运行时会自动降级为纯画面伴看，不中断播放。
              </p>
            )}
          </DisclosureSection>

          {/* 4-3 移动端伴刷预设（二期 APK 预留） */}
          <DisclosureSection
            testId="tv-disclosure-mobile"
            icon={<Smartphone className="w-4 h-4" />}
            title="移动端伴刷预设"
            badge={
              <span className="inline-flex items-center rounded-full border border-[#E5DBC9] bg-[#F4EDE3] px-2 py-0.5 text-[10px] font-medium text-[#7A6B5D]">
                二期 APK 原生伴刷生效
              </span>
            }
            description="预配置手机端白名单 App、悬浮吐槽气泡与内录音频偏好"
            summary={mobileSummary}
            open={mobileOpen}
            onOpenChange={setMobileOpen}
          >
            <div className="rounded-xl border border-[#E5DBC9] bg-white px-3.5 py-2.5 text-[11px] text-[#6E6259] leading-relaxed">
              以下偏好已支持提前编辑并云端持久化，将在<strong>二期 Android APK 原生伴刷</strong>发布后自动生效；第一期 Web / 现有 WebView 不会开启屏幕采集权限。
            </div>

            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label
                  htmlFor={`${idPrefix}-mobile-packages`}
                  className="text-xs font-medium text-[#5A4F47]"
                >
                  前台白名单 App 包名（每行一个，仅在这些应用前台时采样，切微信/支付宝自动暂停）
                </label>
                <button
                  type="button"
                  onClick={() => setPackagesText(DEFAULT_TV_MOBILE_PACKAGES.join('\n'))}
                  className={`inline-flex items-center gap-1 rounded-lg border border-[#E5DBC9] bg-white px-2.5 py-1 text-[11px] font-medium text-[#6E6259] hover:bg-[#FAF7F2] cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  <RotateCcw className="w-3 h-3" aria-hidden="true" />
                  <span>恢复默认白名单</span>
                </button>
              </div>
              <textarea
                id={`${idPrefix}-mobile-packages`}
                data-testid="tv-mobile-packages"
                rows={3}
                value={packagesText}
                onChange={(e) => setPackagesText(e.target.value)}
                placeholder={DEFAULT_TV_MOBILE_PACKAGES.join('\n')}
                className={`${INPUT_CLS} font-mono text-xs leading-relaxed resize-y`}
              />
              <div className="flex flex-wrap gap-1.5">
                {DEFAULT_TV_MOBILE_PACKAGES.map((pkg) => (
                  <span
                    key={pkg}
                    className="inline-flex items-center gap-1 rounded-full bg-white border border-[#E8E0D5] px-2 py-0.5 text-[10px] text-[#7D7066]"
                  >
                    <span className="font-medium text-[#5A4F47]">
                      {DEFAULT_PACKAGE_LABELS[pkg] ?? pkg}
                    </span>
                    <code className="font-mono text-[10px] text-[#9C8F84]">{pkg}</code>
                  </span>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="flex items-start justify-between gap-3 rounded-xl border border-[#EAE2D7] bg-white px-3.5 py-3">
                <div className="min-w-0 space-y-0.5">
                  <label
                    htmlFor={`${idPrefix}-mobile-bubble`}
                    className="text-xs font-semibold text-[#2C2520] cursor-pointer"
                  >
                    悬浮吐槽气泡
                  </label>
                  <p className="text-[11px] text-[#7D7066] leading-relaxed">
                    在视频角落弹出角色头像与简短吐槽气泡；未授悬浮窗权限时退化系统横幅通知
                  </p>
                </div>
                <ToggleSwitch
                  id={`${idPrefix}-mobile-bubble`}
                  testId="tv-mobile-bubble-toggle"
                  checked={draft.mobile_companion.floating_bubble_enabled}
                  onChange={(next) =>
                    setDraft((prev) => ({
                      ...prev,
                      mobile_companion: {
                        ...prev.mobile_companion,
                        floating_bubble_enabled: next,
                      },
                    }))
                  }
                  label="悬浮吐槽气泡"
                />
              </div>

              <div className="flex items-start justify-between gap-3 rounded-xl border border-[#EAE2D7] bg-white px-3.5 py-3">
                <div className="min-w-0 space-y-0.5">
                  <label
                    htmlFor={`${idPrefix}-mobile-audio`}
                    className="text-xs font-semibold text-[#2C2520] cursor-pointer"
                  >
                    系统内录音频
                  </label>
                  <p className="text-[11px] text-[#7D7066] leading-relaxed">
                    默认关闭；需配合上方 STT 模型与二期 APK 录音权限（来源 App 禁止内录时自动退回纯画面）
                  </p>
                </div>
                <ToggleSwitch
                  id={`${idPrefix}-mobile-audio`}
                  testId="tv-mobile-audio-toggle"
                  checked={draft.mobile_companion.internal_audio_enabled}
                  onChange={(next) =>
                    setDraft((prev) => ({
                      ...prev,
                      mobile_companion: {
                        ...prev.mobile_companion,
                        internal_audio_enabled: next,
                      },
                    }))
                  }
                  label="系统内录音频"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="min-w-0">
                <label
                  htmlFor={`${idPrefix}-mobile-interval`}
                  className="block text-xs font-medium text-[#5A4F47] mb-1"
                >
                  手机端采样间隔（2–30 秒）
                </label>
                <div className="flex items-center gap-2">
                  <input
                    id={`${idPrefix}-mobile-interval`}
                    data-testid="tv-mobile-capture-interval"
                    type="number"
                    inputMode="numeric"
                    min={2}
                    max={30}
                    step={1}
                    value={numDrafts.mobileInterval}
                    onChange={(e) => handleNumericChange('mobileInterval', e.target.value)}
                    onBlur={(e) => handleNumericBlur('mobileInterval', e.target.value)}
                    aria-invalid={Boolean(numErrors.mobileInterval)}
                    className={INPUT_CLS}
                  />
                  <span className="text-xs text-[#7D7066] shrink-0">秒</span>
                </div>
                {numErrors.mobileInterval && (
                  <p role="alert" className="mt-1 text-[11px] text-[#A63530]">
                    {numErrors.mobileInterval}
                  </p>
                )}
              </div>

              <div className="min-w-0">
                <label
                  htmlFor={`${idPrefix}-mobile-dwell`}
                  className="block text-xs font-medium text-[#5A4F47] mb-1"
                >
                  划走防抖停留时长（1–15 秒）
                </label>
                <div className="flex items-center gap-2">
                  <input
                    id={`${idPrefix}-mobile-dwell`}
                    data-testid="tv-mobile-dwell-debounce"
                    type="number"
                    inputMode="numeric"
                    min={1}
                    max={15}
                    step={1}
                    value={numDrafts.mobileDwell}
                    onChange={(e) => handleNumericChange('mobileDwell', e.target.value)}
                    onBlur={(e) => handleNumericBlur('mobileDwell', e.target.value)}
                    aria-invalid={Boolean(numErrors.mobileDwell)}
                    className={INPUT_CLS}
                  />
                  <span className="text-xs text-[#7D7066] shrink-0">秒</span>
                </div>
                {numErrors.mobileDwell && (
                  <p role="alert" className="mt-1 text-[11px] text-[#A63530]">
                    {numErrors.mobileDwell}
                  </p>
                )}
              </div>
            </div>
          </DisclosureSection>
        </div>
      </section>

      {/* ⑤ 统一保存栏与脏状态提示 */}
      <div className="sticky bottom-3 z-20 rounded-2xl border border-[#E5DBC9] bg-white/95 backdrop-blur-xs px-4 py-3 shadow-[0_6px_22px_rgba(44,37,32,0.08)] flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          {isDirty ? (
            <span
              data-testid="tv-dirty-badge"
              className="inline-flex items-center gap-1.5 rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2.5 py-1 text-xs font-medium text-[#B35B3D]"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#C86D4E]" aria-hidden="true" />
              <span>有未保存的更改</span>
            </span>
          ) : savedNotice ? (
            <span
              role="status"
              data-testid="tv-saved-notice"
              className="inline-flex items-center gap-1.5 rounded-full border border-[#CFE3D6] bg-[#EEF5F0] px-2.5 py-1 text-xs font-medium text-[#355A44]"
            >
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>{savedNotice}</span>
            </span>
          ) : (
            <span className="text-xs text-[#7D7066]">当前配置已同步，无未保存修改</span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {isDirty && (
            <button
              type="button"
              data-testid="tv-reset-btn"
              disabled={saving}
              onClick={handleResetDraft}
              className={`min-h-[40px] inline-flex items-center gap-1.5 rounded-xl border border-[#E5DBC9] bg-[#FAF7F2] hover:bg-[#F2ECE3] px-3.5 py-2 text-xs font-medium text-[#5A4F47] motion-safe:transition-colors cursor-pointer disabled:opacity-50 ${FOCUS_RING_CLS}`}
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>撤销</span>
            </button>
          )}
          <button
            type="button"
            data-testid="tv-save-btn"
            disabled={!isDirty || saving}
            onClick={() => void handleSave()}
            className={`min-h-[40px] inline-flex items-center gap-1.5 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:bg-[#DFD5C7] disabled:text-[#8C7F74] text-white px-4 py-2 text-xs font-semibold shadow-xs motion-safe:transition-colors cursor-pointer disabled:cursor-not-allowed ${FOCUS_RING_CLS}`}
          >
            {saving ? (
              <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
            ) : (
              <Save className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{saving ? '保存中…' : '保存电视配置'}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
