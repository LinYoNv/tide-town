import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Dices,
  Eye,
  EyeOff,
  Layers,
  RotateCcw,
  Sliders,
  Sparkles,
  Wand2,
  X,
} from 'lucide-react';
import { DisclosureSection } from './ui/DisclosureSection';
import { MossLoraPicker } from './MossLoraPicker';
import {
  DEFAULT_MOSS_PROXY_URL,
  MOSS_DEFAULT_MODELS,
  MOSS_DETAIL_PRESET_VALUES,
  MOSS_GROUP_PRESETS,
  MOSS_MAX_NEGATIVE_PROMPT_LENGTH,
  MOSS_NEGATIVE_PRESET_TEXTS,
  MOSS_POST_FIELDS,
  MOSS_QUALITY_PRESET_TEXTS,
  MOSS_QUICK_BASE_URLS,
  MOSS_SAMPLERS,
  MOSS_SCHEDULERS,
  MOSS_SIZE_PRESETS,
  MOSS_TIER_DEFAULTS,
  applyMossQualityChange,
  evaluateMossSamplingState,
  generateMossRandomSeed,
  getMossSizeTier,
  parseMossSize,
  validateMossCustomSize,
  type MossImageBackendConfig,
  type MossLoraCatalogItem,
  type MossLoraCatalogResponse,
  type MossNegativePreset,
  type MossPostConfig,
  type MossQuality,
  type MossQualityPreset,
} from '../lib/mossImageHelpers';

export interface MossImageSettingsSectionProps {
  config: MossImageBackendConfig;
  onChange: (patch: Partial<MossImageBackendConfig>) => void;
  apiKeyDraft: string;
  onApiKeyDraftChange: (v: string) => void;
  clearApiKey: boolean;
  onClearApiKeyChange: (v: boolean) => void;
  onFetchLoras: () => Promise<MossLoraCatalogResponse>;
  catalog: MossLoraCatalogResponse | null;
  fetchingLoras: boolean;
  loraError: string | null;
  onCustomSizeErrorChange?: (error: string | null) => void;
  onAcceptDriftedLora?: (slot: number, item: MossLoraCatalogItem) => void;
  crossOriginNeedsKey?: boolean;
  quickBaseUrls?: Array<{ id: string; label: string; url: string }>;
  models?: string[];
  sizes?: string[];
}

const LABEL_CLS = 'block text-xs font-medium text-[#5A4F47] mb-1';
const SECTION_LEGEND_CLS = 'text-xs font-semibold text-[#2C2520]';
const FOCUS_RING_CLS =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_CLS =
  'w-full min-w-0 rounded-xl border border-[#DDD3C5] bg-white px-3 py-2 text-sm text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] disabled:bg-[#F3EFE9] disabled:text-[#9C8F84]';

const pillCls = (active: boolean, compact = false) =>
  `inline-flex items-center gap-1 rounded-full border font-medium motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS} ${
    compact ? 'px-2.5 py-0.5 text-[11px]' : 'px-3 py-1 text-xs'
  } ${
    active
      ? 'border-[#C86D4E] bg-[#C86D4E] text-white shadow-xs'
      : 'border-[#DDD3C5] bg-white text-[#5A4F47] hover:border-[#D9A791] hover:bg-[#FDF5F0]'
  }`;

const QUALITY_ORDER: readonly MossQuality[] = ['medium', 'high', 'max'];

function SliderNumRow({
  id,
  label,
  value,
  sliderValue,
  placeholder,
  min,
  max,
  step,
  round = false,
  disabled = false,
  ariaDescribedBy,
  testId,
  onChange,
}: {
  id: string;
  label: string;
  value: number | null;
  sliderValue: number;
  placeholder: string;
  min: number;
  max: number;
  step: number;
  round?: boolean;
  disabled?: boolean;
  ariaDescribedBy?: string;
  testId?: string;
  onChange: (next: number | null) => void;
}) {
  const clampedSlider = Math.min(max, Math.max(min, Number.isFinite(sliderValue) ? sliderValue : min));
  return (
    <div className="flex flex-wrap sm:flex-nowrap items-center gap-2 min-w-0">
      <label
        htmlFor={id}
        className="w-24 shrink-0 text-xs font-medium text-[#5A4F47]"
      >
        {label}
      </label>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        aria-label={label}
        value={clampedSlider}
        onChange={(e) => {
          const n = Number(e.target.value);
          if (Number.isFinite(n)) onChange(round ? Math.trunc(n) : n);
        }}
        className="min-w-[100px] flex-1 accent-[#C86D4E] cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
      />
      <input
        id={id}
        type="number"
        data-testid={testId}
        aria-describedby={ariaDescribedBy}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        placeholder={placeholder}
        value={value === null ? '' : value}
        onChange={(e) => {
          const raw = e.target.value.trim();
          if (raw === '') {
            onChange(null);
            return;
          }
          const n = Number(raw);
          if (Number.isFinite(n)) {
            onChange(round ? Math.trunc(n) : n);
          }
        }}
        className="w-24 shrink-0 rounded-xl border border-[#DDD3C5] bg-white px-2.5 py-1.5 text-xs tabular-nums text-[#2C2520] placeholder:text-[#A3968A] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D] disabled:bg-[#F3EFE9] disabled:text-[#9C8F84]"
      />
    </div>
  );
}

export function MossImageSettingsSection({
  config,
  onChange,
  apiKeyDraft,
  onApiKeyDraftChange,
  clearApiKey,
  onClearApiKeyChange,
  onFetchLoras,
  catalog,
  fetchingLoras,
  loraError,
  onCustomSizeErrorChange,
  onAcceptDriftedLora,
  crossOriginNeedsKey = false,
  quickBaseUrls,
  models,
  sizes,
}: MossImageSettingsSectionProps) {
  const baseUrlId = useId();
  const apiKeyId = useId();
  const crossOriginKeyAlertId = useId();
  const clearApiKeyId = useId();
  const modelId = useId();
  const groupId = useId();
  const groupDescId = useId();
  const customWidthId = useId();
  const customHeightId = useId();
  const customSizeErrorId = useId();
  const charRefToggleId = useId();
  const charRefDescId = useId();
  const userCharRefToggleId = useId();
  const userCharRefDescId = useId();
  const autoHighToggleId = useId();
  const autoHighDescId = useId();
  const editStrengthId = useId();
  const editStrengthDescId = useId();
  const negPromptId = useId();
  const negPromptDescId = useId();
  const samplerId = useId();
  const schedulerId = useId();
  const stepsId = useId();
  const cfgId = useId();
  const shiftId = useId();
  const seedId = useId();
  const detailCustomId = useId();
  const proxyId = useId();
  const postBaseId = useId();

  const resolvedQuickUrls = quickBaseUrls?.length ? quickBaseUrls : MOSS_QUICK_BASE_URLS;
  const resolvedModels = models?.length ? models : MOSS_DEFAULT_MODELS;
  const resolvedSizes = sizes?.length ? sizes : MOSS_SIZE_PRESETS;

  const [showApiKey, setShowApiKey] = useState(false);
  const [loraSectionOpen, setLoraSectionOpen] = useState(
    () => config.loras.length > 0 || Boolean(catalog?.ok),
  );
  const [customSizeMode, setCustomSizeMode] = useState(
    () => !resolvedSizes.includes(config.size),
  );
  const parsedCurrentSize = parseMossSize(config.size) ?? { width: 768, height: 1024 };
  const [customWidthDraft, setCustomWidthDraft] = useState(String(parsedCurrentSize.width));
  const [customHeightDraft, setCustomHeightDraft] = useState(String(parsedCurrentSize.height));

  const isPresetSize = resolvedSizes.includes(config.size);

  useEffect(() => {
    const parsed = parseMossSize(config.size);
    if (parsed) {
      setCustomWidthDraft(String(parsed.width));
      setCustomHeightDraft(String(parsed.height));
    }
    if (!isPresetSize) {
      setCustomSizeMode(true);
    }
  }, [config.size, isPresetSize]);

  useEffect(() => {
    if (catalog?.ok || loraError) {
      setLoraSectionOpen(true);
    }
  }, [catalog, loraError]);

  const samplingState = useMemo(
    () => evaluateMossSamplingState(config, { isEdit: false }),
    [config],
  );

  const customSizeValidation = useMemo(() => {
    const w = Number(customWidthDraft.trim());
    const h = Number(customHeightDraft.trim());
    return validateMossCustomSize(w, h);
  }, [customWidthDraft, customHeightDraft]);

  const onCustomSizeErrorChangeRef = useRef(onCustomSizeErrorChange);
  onCustomSizeErrorChangeRef.current = onCustomSizeErrorChange;
  const reportedCustomSizeError = customSizeMode ? customSizeValidation.error : null;

  useEffect(() => {
    onCustomSizeErrorChange?.(reportedCustomSizeError);
  }, [onCustomSizeErrorChange, reportedCustomSizeError]);

  useEffect(() => {
    return () => {
      onCustomSizeErrorChangeRef.current?.(null);
    };
  }, []);

  const handleFetchLorasWrapped = async () => {
    try {
      const result = await onFetchLoras();
      setLoraSectionOpen(true);
      return result;
    } catch {
      setLoraSectionOpen(true);
      return undefined;
    }
  };

  const handleSelectQuality = (nextQuality: MossQuality) => {
    const updated = applyMossQualityChange(config, nextQuality);
    onChange({
      quality: updated.quality,
      steps: updated.steps,
      cfg: updated.cfg,
      sampler: updated.sampler,
    });
  };

  const handleCustomDimensionChange = (nextWStr: string, nextHStr: string) => {
    setCustomWidthDraft(nextWStr);
    setCustomHeightDraft(nextHStr);
    const w = Number(nextWStr.trim());
    const h = Number(nextHStr.trim());
    const check = validateMossCustomSize(w, h);
    if (check.valid) {
      onChange({ size: `${check.width}x${check.height}` });
    }
  };

  const handleAlignCustomDimensions = () => {
    const rawW = Number(customWidthDraft.trim());
    const rawH = Number(customHeightDraft.trim());
    const alignedW = Math.min(4096, Math.max(256, Math.round((Number.isFinite(rawW) ? rawW : 768) / 16) * 16));
    const alignedH = Math.min(4096, Math.max(256, Math.round((Number.isFinite(rawH) ? rawH : 1024) / 16) * 16));
    handleCustomDimensionChange(String(alignedW), String(alignedH));
  };

  const handlePostFieldChange = (key: keyof MossPostConfig, nextValue: number | null) => {
    const nextPost: MossPostConfig = { ...config.post };
    if (nextValue === null || nextValue <= 0) {
      delete nextPost[key];
    } else {
      nextPost[key] = Math.min(1, Math.max(0, Number(nextValue.toFixed(2))));
    }
    onChange({ post: nextPost });
  };

  const handleResetSampling = () => {
    onChange({
      steps: null,
      cfg: null,
      shift: null,
      sampler: '',
      scheduler: '',
      detail_amount: null,
      post: {},
      seed: -1,
    });
  };

  const qualityPreset: MossQualityPreset =
    config.quality_preset === 'default' ? 'default' : 'none';
  const negativePreset: MossNegativePreset =
    config.negative_preset === 'default' || config.negative_preset === 'clean'
      ? config.negative_preset
      : 'none';
  const isRecommendedPromptPair =
    qualityPreset === 'default' &&
    (!samplingState.negativePromptEffective || negativePreset === 'default');

  const handleToggleRecommendedPrompts = () => {
    if (isRecommendedPromptPair) {
      onChange({ quality_preset: 'none', negative_preset: 'none' });
      return;
    }
    onChange({
      quality_preset: 'default',
      ...(samplingState.negativePromptEffective ? { negative_preset: 'default' } : {}),
    });
  };

  const budgetPercent = Math.min(
    100,
    samplingState.budget > 0 ? Math.round((samplingState.work / samplingState.budget) * 100) : 0,
  );
  const negPromptLength = config.negative_prompt.length;
  const negPromptTooLong = negPromptLength > MOSS_MAX_NEGATIVE_PROMPT_LENGTH;

  const activePostCount = MOSS_POST_FIELDS.filter((f) => samplingState.post[f.key] > 0).length;
  const hasSamplingCustomizations = samplingState.customCount > 0 || config.seed >= 0;

  const loraSummary =
    config.loras.length > 0
      ? `已选 ${config.loras.length} 项${catalog?.ok ? ` · 目录 ${catalog.total} 项` : ''}`
      : catalog?.ok
        ? `未选 · 目录 ${catalog.total} 项`
        : '未选 · 免费拉取目录';

  const promptsSummary = [
    qualityPreset === 'default' ? '通用高质量' : null,
    negativePreset === 'default'
      ? '通用防崩'
      : negativePreset === 'clean'
        ? '去水印'
        : null,
    negPromptLength > 0 ? `自定义负面 ${negPromptLength} 字` : null,
  ]
    .filter(Boolean)
    .join(' · ') || '默认关闭';

  const samplingSummary = `${samplingState.steps} 步 · CFG ${samplingState.cfg} · ${samplingState.sampler} · W ${samplingState.work}/${samplingState.budget}`;

  const defaultSamplerMeta = MOSS_SAMPLERS.find(
    (s) => s.value === samplingState.defaultSampler,
  );
  const samplerOptions = useMemo(() => {
    const hasCurrent =
      !config.sampler || MOSS_SAMPLERS.some((opt) => opt.value === config.sampler);
    return hasCurrent
      ? MOSS_SAMPLERS
      : [
          {
            value: config.sampler,
            label: config.sampler,
            recommended: false,
            secondOrder: false,
            sdeOrAncestral: false,
          },
          ...MOSS_SAMPLERS,
        ];
  }, [config.sampler]);

  const schedulerOptions = useMemo(() => {
    const hasCurrent =
      !config.scheduler || MOSS_SCHEDULERS.some((opt) => opt.value === config.scheduler);
    return hasCurrent
      ? MOSS_SCHEDULERS
      : [
          { value: config.scheduler, label: config.scheduler, recommended: false },
          ...MOSS_SCHEDULERS,
        ];
  }, [config.scheduler]);

  const trimmedBaseUrl = config.base_url.trim().replace(/\/+$/, '');
  const trimmedProxy = config.proxy_url.trim();

  return (
    <div className="space-y-4 min-w-0" data-testid="imggen-moss-settings-section">
      {/* ① 连接与分组 */}
      <fieldset className="space-y-3 min-w-0 border-0 p-0 m-0">
        <legend className={`${SECTION_LEGEND_CLS} mb-2`}>连接与分组</legend>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {/* Base URL */}
          <div className="min-w-0 sm:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
              <label htmlFor={baseUrlId} className="text-xs font-medium text-[#5A4F47]">
                Base URL
              </label>
              <div className="flex flex-wrap gap-1" role="group" aria-label="星桥官方线路快捷切换">
                {resolvedQuickUrls.map((route) => {
                  const active = trimmedBaseUrl === route.url.replace(/\/+$/, '');
                  return (
                    <button
                      key={route.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => onChange({ base_url: route.url })}
                      className={pillCls(active, true)}
                    >
                      {route.label}
                    </button>
                  );
                })}
              </div>
            </div>
            <input
              id={baseUrlId}
              type="url"
              data-testid="imggen-moss-base-url"
              value={config.base_url}
              onChange={(e) => onChange({ base_url: e.target.value })}
              placeholder="https://api.starbridge.zone"
              className={INPUT_CLS}
            />
          </div>

          {/* API Key */}
          <div className="min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
              <label htmlFor={apiKeyId} className="text-xs font-medium text-[#5A4F47]">
                星桥 API Key
              </label>
              <span
                className={`text-[11px] px-2 py-0.5 rounded-full ${
                  clearApiKey
                    ? 'bg-[#FDF0EF] text-[#A63530]'
                    : crossOriginNeedsKey
                      ? 'bg-[#FEF3E6] text-[#8F4F14]'
                      : config.has_api_key
                        ? 'bg-[#ECF4EE] text-[#355A44]'
                        : 'bg-[#F3EFE9] text-[#7D7066]'
                }`}
              >
                {clearApiKey
                  ? '保存后清除'
                  : crossOriginNeedsKey
                    ? '需输入新站点密钥'
                    : config.has_api_key
                      ? `已保存 ${config.api_key_hint ?? '密文'}`
                      : '未配置'}
              </span>
            </div>
            <div className="relative">
              <input
                id={apiKeyId}
                type={showApiKey ? 'text' : 'password'}
                data-testid="imggen-moss-api-key"
                aria-invalid={crossOriginNeedsKey || undefined}
                aria-describedby={crossOriginNeedsKey ? crossOriginKeyAlertId : undefined}
                value={apiKeyDraft}
                disabled={clearApiKey}
                autoComplete="new-password"
                onChange={(e) => onApiKeyDraftChange(e.target.value)}
                placeholder={
                  crossOriginNeedsKey
                    ? '请输入新站点的 API Key'
                    : config.has_api_key
                      ? '留空保留已存密钥，输入新值覆盖'
                      : 'sk-...'
                }
                className={`${INPUT_CLS} pr-9 ${crossOriginNeedsKey ? 'border-[#D96B64]' : ''}`}
              />
              <button
                type="button"
                onClick={() => setShowApiKey((v) => !v)}
                aria-pressed={showApiKey}
                aria-label={showApiKey ? '隐藏密钥' : '显示密钥'}
                className={`absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md p-0.5 text-[#9C8F84] hover:text-[#2C2520] cursor-pointer ${FOCUS_RING_CLS}`}
              >
                {showApiKey ? (
                  <EyeOff className="w-4 h-4" aria-hidden="true" />
                ) : (
                  <Eye className="w-4 h-4" aria-hidden="true" />
                )}
              </button>
            </div>
            {crossOriginNeedsKey && (
              <p
                id={crossOriginKeyAlertId}
                role="alert"
                data-testid="imggen-moss-cross-origin-key-alert"
                className="mt-1.5 rounded-lg border border-[#F3D1A7] bg-[#FEF3E6] px-2.5 py-1.5 text-[11px] text-[#8F4F14] leading-relaxed"
              >
                接口已切换到新站点，需重新输入该站点 API Key 才能拉取目录或保存。
              </p>
            )}
            {config.has_api_key && (
              <label
                htmlFor={clearApiKeyId}
                className="mt-1 inline-flex items-center gap-1.5 text-[11px] text-[#7D7066] cursor-pointer select-none"
              >
                <input
                  id={clearApiKeyId}
                  type="checkbox"
                  checked={clearApiKey}
                  onChange={(e) => {
                    onClearApiKeyChange(e.target.checked);
                    if (e.target.checked) onApiKeyDraftChange('');
                  }}
                  className="rounded border-[#D4C8B8] text-[#C86D4E] accent-[#C86D4E] focus:ring-[#C86D4E]"
                />
                清除已保存密钥
              </label>
            )}
          </div>

          {/* 模型 ID */}
          <div className="min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-1 mb-1">
              <label htmlFor={modelId} className="text-xs font-medium text-[#5A4F47]">
                模型 ID
              </label>
              <div className="flex flex-wrap gap-1">
                {resolvedModels.map((m) => (
                  <button
                    key={m}
                    type="button"
                    aria-pressed={config.model === m}
                    onClick={() => onChange({ model: m })}
                    className={pillCls(config.model === m, true)}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>
            <input
              id={modelId}
              type="text"
              data-testid="imggen-moss-model"
              value={config.model}
              onChange={(e) => onChange({ model: e.target.value })}
              placeholder="moss-image"
              className={INPUT_CLS}
            />
          </div>

          {/* 计费 / LoRA 分组 */}
          <div className="min-w-0 sm:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
              <label htmlFor={groupId} className="text-xs font-medium text-[#5A4F47]">
                计费 / LoRA 分组（X-New-API-Group）
              </label>
              <div className="flex flex-wrap gap-1" role="group" aria-label="快捷选择 MOSS 分组">
                {MOSS_GROUP_PRESETS.map((preset) => {
                  const active = config.group.trim() === preset.value;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      data-testid={`imggen-moss-group-preset-${preset.id}`}
                      aria-pressed={active}
                      title={preset.description}
                      onClick={() => onChange({ group: preset.value })}
                      className={pillCls(active, true)}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>
            <input
              id={groupId}
              type="text"
              data-testid="imggen-moss-group"
              aria-describedby={groupDescId}
              value={config.group}
              onChange={(e) => onChange({ group: e.target.value })}
              placeholder="留空按密钥默认分组；融合密钥填 MOSS 以拉取隐藏 LoRA"
              className={INPUT_CLS}
            />
            <p id={groupDescId} className="mt-1 text-[11px] text-[#7D7066] leading-relaxed">
              固定 MOSS 密钥留空即可；公共组填 <code className="font-mono text-[#5A4F47]">自部署</code>；融合密钥填{' '}
              <code className="font-mono text-[#5A4F47]">MOSS</code> 拉取并调用隐藏扩展 LoRA。
            </p>
          </div>
        </div>
      </fieldset>

      {/* ② 画幅与质量档位 */}
      <fieldset className="space-y-3 min-w-0 border-0 border-t border-[#E8E0D5]/80 pt-3 p-0 m-0">
        <legend className={`${SECTION_LEGEND_CLS} mb-2`}>画幅与质量档位</legend>

        {/* 11 档预设尺寸 + 自定义 */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#5A4F47]">输出画幅（16 像素对齐）</span>
            <span className="text-[11px] text-[#7D7066] tabular-nums">
              当前：{config.size.replace('x', ' × ')}
              {(() => {
                const parsed = parseMossSize(config.size);
                const tier = parsed ? getMossSizeTier(parsed.width, parsed.height) : null;
                return tier ? ` · ${tier} 档` : '';
              })()}
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5" role="group" aria-label="预设输出画幅">
            {resolvedSizes.map((sizeOpt) => {
              const active = !customSizeMode && config.size === sizeOpt;
              const parsed = parseMossSize(sizeOpt);
              const tier = parsed ? getMossSizeTier(parsed.width, parsed.height) : null;
              return (
                <button
                  key={sizeOpt}
                  type="button"
                  data-testid={`imggen-moss-size-${sizeOpt}`}
                  aria-pressed={active}
                  onClick={() => {
                    setCustomSizeMode(false);
                    onChange({ size: sizeOpt });
                  }}
                  className={pillCls(active, true)}
                >
                  <span className="tabular-nums">{sizeOpt.replace('x', '×')}</span>
                  {tier === '4K' && (
                    <span
                      className={`rounded-full px-1 text-[9px] font-semibold leading-tight ${
                        active ? 'bg-white/20 text-white' : 'bg-[#FEF3E6] text-[#8F4F14]'
                      }`}
                    >
                      4K
                    </span>
                  )}
                </button>
              );
            })}
            <button
              type="button"
              data-testid="imggen-moss-size-custom-toggle"
              aria-pressed={customSizeMode}
              onClick={() => {
                setCustomSizeMode((prev) => {
                  const next = !prev;
                  if (!next && isPresetSize) {
                    const parsed = parseMossSize(config.size);
                    if (parsed) {
                      setCustomWidthDraft(String(parsed.width));
                      setCustomHeightDraft(String(parsed.height));
                    }
                  }
                  return next;
                });
              }}
              className={pillCls(customSizeMode, true)}
            >
              自定义尺寸
            </button>
          </div>

          {customSizeMode && (
            <div className="rounded-xl border border-[#EAE2D7] bg-[#FFFDFA] p-3 space-y-2">
              <div className="grid grid-cols-2 gap-3">
                <div className="min-w-0">
                  <label htmlFor={customWidthId} className={LABEL_CLS}>
                    宽度（256–4096，16 的倍数）
                  </label>
                  <input
                    id={customWidthId}
                    type="number"
                    data-testid="imggen-moss-custom-width"
                    min={256}
                    max={4096}
                    step={16}
                    aria-invalid={!customSizeValidation.valid}
                    aria-describedby={!customSizeValidation.valid ? customSizeErrorId : undefined}
                    value={customWidthDraft}
                    onChange={(e) => handleCustomDimensionChange(e.target.value, customHeightDraft)}
                    className={`${INPUT_CLS} ${
                      !customSizeValidation.valid ? 'border-[#D96B64]' : ''
                    }`}
                  />
                </div>
                <div className="min-w-0">
                  <label htmlFor={customHeightId} className={LABEL_CLS}>
                    高度（256–4096，16 的倍数）
                  </label>
                  <input
                    id={customHeightId}
                    type="number"
                    data-testid="imggen-moss-custom-height"
                    min={256}
                    max={4096}
                    step={16}
                    aria-invalid={!customSizeValidation.valid}
                    aria-describedby={!customSizeValidation.valid ? customSizeErrorId : undefined}
                    value={customHeightDraft}
                    onChange={(e) => handleCustomDimensionChange(customWidthDraft, e.target.value)}
                    className={`${INPUT_CLS} ${
                      !customSizeValidation.valid ? 'border-[#D96B64]' : ''
                    }`}
                  />
                </div>
              </div>

              {!customSizeValidation.valid ? (
                <div
                  id={customSizeErrorId}
                  role="alert"
                  className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#9E2F2A]"
                >
                  <span>{customSizeValidation.error}</span>
                  <button
                    type="button"
                    onClick={handleAlignCustomDimensions}
                    className={`rounded-lg border border-[#F3C4C1] bg-white hover:bg-[#FDF5F4] px-2 py-0.5 text-[11px] font-medium text-[#A63530] cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    自动对齐到 16 倍数
                  </button>
                </div>
              ) : (
                <p role="status" className="text-[11px] text-[#355A44] tabular-nums">
                  有效自定义尺寸：{customSizeValidation.width} × {customSizeValidation.height}（
                  {(customSizeValidation.pixels / 1_000_000).toFixed(2)} MP ·{' '}
                  {customSizeValidation.tier} 档）
                </p>
              )}
            </div>
          )}

          {samplingState.is4k && (
            <div
              role="status"
              data-testid="imggen-moss-4k-notice"
              className="rounded-xl border border-[#F3D1A7] bg-[#FEF3E6] px-3 py-2 text-xs text-[#8F4F14] flex items-start gap-2"
            >
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
              <span className="leading-relaxed">
                当前为 4K 画幅（&gt; 2048×2048）：支持 medium / high / max、自定义采样、细节增强、光学后期与常规 LoRA；
                <strong>不支持人物一致性编辑 LoRA</strong>（提交时将自动过滤编辑类 LoRA）。
              </span>
            </div>
          )}
        </div>

        {/* 三档质量卡片按钮 */}
        <div className="space-y-1.5">
          <span className="block text-xs font-medium text-[#5A4F47]">质量档位（决定默认步数、CFG 与算力预算）</span>
          <div
            role="group"
            aria-label="MOSS 质量档位"
            className="grid grid-cols-1 sm:grid-cols-3 gap-2.5"
          >
            {QUALITY_ORDER.map((tierKey) => {
              const meta = MOSS_TIER_DEFAULTS[tierKey];
              const active = samplingState.tier === tierKey;
              return (
                <button
                  key={tierKey}
                  type="button"
                  data-testid={`imggen-moss-quality-${tierKey}`}
                  aria-pressed={active}
                  onClick={() => handleSelectQuality(tierKey)}
                  className={`rounded-xl border p-3 text-left motion-safe:transition-colors cursor-pointer space-y-1 ${FOCUS_RING_CLS} ${
                    active
                      ? 'border-[#C86D4E] bg-[#FFF8F4] ring-1 ring-[#C86D4E]/15'
                      : 'border-[#E8E0D5] bg-[#FFFDFA] hover:border-[#D9A791] hover:bg-[#FDF5F0]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="text-xs font-semibold text-[#2C2520]">
                      {tierKey} ({meta.label})
                    </span>
                    {active && (
                      <span className="rounded-full bg-[#C86D4E] px-1.5 py-0.5 text-[10px] font-semibold text-white">
                        当前
                      </span>
                    )}
                  </div>
                  <p className="text-[11px] text-[#7D7066] leading-snug">{meta.description}</p>
                </button>
              );
            })}
          </div>
          <p className="text-[11px] text-[#7D7066]">
            切换质量档位会自动清除手动步数 / CFG / 采样器覆写，以套用对应档位的推荐默认参数。
          </p>
        </div>
      </fieldset>

      {/* ③ 角色参考图与人物一致性 */}
      <fieldset className="space-y-2.5 min-w-0 border-0 border-t border-[#E8E0D5]/80 pt-3 p-0 m-0">
        <legend className="sr-only">角色参考图与人物一致性</legend>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-[#2C2520]">
            <Sparkles className="w-3.5 h-3.5 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <span>角色参考图与人物一致性（/v1/images/edits）</span>
          </div>
          <div className="inline-flex items-center gap-2">
            <input
              id={charRefToggleId}
              type="checkbox"
              data-testid="imggen-moss-char-ref-toggle"
              aria-describedby={charRefDescId}
              checked={config.enable_char_reference}
              onChange={(e) => onChange({ enable_char_reference: e.target.checked })}
              className="rounded border-[#D4C8B8] text-[#C86D4E] accent-[#C86D4E] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
            />
            <label
              htmlFor={charRefToggleId}
              className="text-xs font-medium text-[#5A4F47] cursor-pointer select-none"
            >
              {config.enable_char_reference ? '已启用' : '已关闭'}
            </label>
          </div>
        </div>
        <p id={charRefDescId} className="text-[11px] text-[#7D7066] leading-relaxed">
          启用后在聊天与衣橱生图时自动附带角色参考图（multipart 文件上传），保持同脸同发型与服装一致。
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          {/* 双人主角参考图 */}
          <div
            className={`rounded-xl border px-3 py-2.5 space-y-1.5 ${
              config.enable_char_reference
                ? 'border-[#E5DACB] bg-[#FFFDFA]'
                : 'border-[#EAE2D7] bg-[#F5F1EB]/70 opacity-75'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={userCharRefToggleId}
                className={`text-xs font-semibold text-[#2C2520] ${
                  config.enable_char_reference ? 'cursor-pointer' : 'cursor-not-allowed'
                }`}
              >
                双人场景同时传主角参考图
              </label>
              <input
                id={userCharRefToggleId}
                type="checkbox"
                role="switch"
                aria-checked={config.enable_user_char_reference}
                aria-describedby={userCharRefDescId}
                data-testid="imggen-moss-user-char-ref-toggle"
                disabled={!config.enable_char_reference}
                checked={config.enable_user_char_reference}
                onChange={(e) => onChange({ enable_user_char_reference: e.target.checked })}
                className="min-w-4 h-4 rounded border-[#D4C8B8] text-[#C86D4E] accent-[#C86D4E] cursor-pointer disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
              />
            </div>
            <p id={userCharRefDescId} className="text-[11px] text-[#7D7066] leading-relaxed">
              双人同框且主角入画时一并发送主角参考图；若选用单参考图二次元编辑 LoRA（#85）将自动保留主角色参考图。
            </p>
          </div>

          {/* 编辑自动升 high 档 */}
          <div
            className={`rounded-xl border px-3 py-2.5 space-y-1.5 ${
              config.enable_char_reference
                ? 'border-[#E5DACB] bg-[#FFFDFA]'
                : 'border-[#EAE2D7] bg-[#F5F1EB]/70 opacity-75'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={autoHighToggleId}
                className={`text-xs font-semibold text-[#2C2520] ${
                  config.enable_char_reference ? 'cursor-pointer' : 'cursor-not-allowed'
                }`}
              >
                带参考图编辑自动使用 high 档
              </label>
              <input
                id={autoHighToggleId}
                type="checkbox"
                role="switch"
                aria-checked={config.auto_high_on_edit}
                aria-describedby={autoHighDescId}
                data-testid="imggen-moss-auto-high-toggle"
                disabled={!config.enable_char_reference}
                checked={config.auto_high_on_edit}
                onChange={(e) => onChange({ auto_high_on_edit: e.target.checked })}
                className="min-w-4 h-4 rounded border-[#D4C8B8] text-[#C86D4E] accent-[#C86D4E] cursor-pointer disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]"
              />
            </div>
            <p id={autoHighDescId} className="text-[11px] text-[#7D7066] leading-relaxed">
              medium（8 步）编辑容易贴近原图构图，开启后携带参考图且当前为 medium 时自动升至 high（25 步）。
            </p>
          </div>
        </div>

        {/* 编辑强度 */}
        <div
          className={`rounded-xl border px-3 py-2.5 space-y-1.5 ${
            config.enable_char_reference
              ? 'border-[#EAE2D7] bg-[#FFFDFA]'
              : 'border-[#EAE2D7] bg-[#F5F1EB]/70 opacity-75'
          }`}
        >
          <SliderNumRow
            id={editStrengthId}
            label="编辑强度"
            testId="imggen-moss-edit-strength"
            ariaDescribedBy={editStrengthDescId}
            value={config.edit_strength}
            sliderValue={config.edit_strength ?? 1}
            placeholder="1.0（默认）"
            min={0.1}
            max={2}
            step={0.1}
            disabled={!config.enable_char_reference}
            onChange={(edit_strength) => onChange({ edit_strength })}
          />
          <p id={editStrengthDescId} className="text-[11px] text-[#7D7066]">
            范围 0.1–2.0，留空默认 1.0；显式设置时会覆盖人物一致性编辑 LoRA 的槽位权重。
          </p>
        </div>
      </fieldset>

      {/* ④ LoRA 混用与特殊目录 */}
      <DisclosureSection
        variant="subtle"
        testId="imggen-moss-lora-disclosure"
        open={loraSectionOpen}
        onOpenChange={setLoraSectionOpen}
        icon={<Layers className="w-4 h-4" />}
        title="LoRA 混用与特殊目录"
        description="免费拉取当前密钥与分组的公共 / 隐藏扩展 / 人物一致性 LoRA，支持收藏与权重调节"
        summary={loraSummary}
        badge={
          config.loras.length > 0 ? (
            <span className="rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2 py-0.5 text-[10px] font-medium text-[#B35B3D] tabular-nums">
              {config.loras.length} 已选
            </span>
          ) : undefined
        }
      >
        <MossLoraPicker
          selectedLoras={config.loras}
          onChange={(loras) => onChange({ loras })}
          catalog={catalog}
          fetching={fetchingLoras}
          error={loraError}
          onFetchCatalog={handleFetchLorasWrapped}
          onAcceptSlotReplacement={onAcceptDriftedLora}
          currentGroup={config.group}
          is4k={samplingState.is4k}
          enableCharReference={config.enable_char_reference}
        />
      </DisclosureSection>

      {/* ⑤ 提示词预设与负面词 */}
      <DisclosureSection
        variant="subtle"
        testId="imggen-moss-prompts-disclosure"
        icon={<Wand2 className="w-4 h-4" />}
        title="提示词预设与负面词"
        description="内置星桥通用高质量与防崩/去水印预设，并支持自定义负面提示词"
        summary={promptsSummary}
      >
        {/* 通用高质量预设 */}
        <div className="rounded-xl border border-[#EAE2D7] bg-[#FFFDFA] p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#5A4F47]">通用高质量预设</span>
            <button
              type="button"
              data-testid="imggen-moss-preset-recommended-btn"
              onClick={handleToggleRecommendedPrompts}
              className={`inline-flex items-center gap-1 rounded-lg px-2 py-0.5 text-[11px] font-medium text-[#B35B3D] hover:bg-[#FCEEE8] cursor-pointer ${FOCUS_RING_CLS}`}
            >
              <Sparkles className="w-3 h-3" aria-hidden="true" />
              {isRecommendedPromptPair ? '关闭推荐组合' : '一键推荐'}
            </button>
          </div>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="通用质量词预设">
            {(
              [
                { value: 'none', label: '关闭' },
                { value: 'default', label: '通用高质量' },
              ] as Array<{ value: MossQualityPreset; label: string }>
            ).map((opt) => (
              <button
                key={opt.value}
                type="button"
                data-testid={`imggen-moss-quality-preset-${opt.value}`}
                aria-pressed={qualityPreset === opt.value}
                onClick={() => onChange({ quality_preset: opt.value })}
                className={pillCls(qualityPreset === opt.value, true)}
              >
                {opt.label}
              </button>
            ))}
          </div>
          {MOSS_QUALITY_PRESET_TEXTS[qualityPreset] && (
            <p className="rounded-lg bg-[#FAF7F2] border border-[#EAE2D7] px-2.5 py-2 text-[11px] text-[#6E6259] leading-relaxed">
              追加内容：{MOSS_QUALITY_PRESET_TEXTS[qualityPreset]}
            </p>
          )}
        </div>

        {/* 负面词预设 */}
        <div className="rounded-xl border border-[#EAE2D7] bg-[#FFFDFA] p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#5A4F47]">负面词预设</span>
            {!samplingState.negativePromptEffective && (
              <span className="text-[11px] text-[#8F4F14]">需 CFG &gt; 1 生效</span>
            )}
          </div>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="负面词预设">
            {(
              [
                { value: 'none', label: '关闭' },
                { value: 'default', label: '通用防崩' },
                { value: 'clean', label: '去水印' },
              ] as Array<{ value: MossNegativePreset; label: string }>
            ).map((opt) => (
              <button
                key={opt.value}
                type="button"
                data-testid={`imggen-moss-negative-preset-${opt.value}`}
                aria-pressed={negativePreset === opt.value}
                onClick={() => onChange({ negative_preset: opt.value })}
                className={pillCls(negativePreset === opt.value, true)}
              >
                {opt.label}
              </button>
            ))}
          </div>
          {MOSS_NEGATIVE_PRESET_TEXTS[negativePreset] && (
            <p className="rounded-lg bg-[#FAF7F2] border border-[#EAE2D7] px-2.5 py-2 text-[11px] text-[#6E6259] leading-relaxed break-words">
              合并内容：{MOSS_NEGATIVE_PRESET_TEXTS[negativePreset]}
            </p>
          )}
        </div>

        {/* 自定义负面词 */}
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor={negPromptId} className="text-xs font-medium text-[#5A4F47]">
              自定义负面提示词（negative_prompt）
            </label>
            <span
              className={`text-[11px] tabular-nums ${
                negPromptTooLong ? 'font-semibold text-[#9E2F2A]' : 'text-[#7D7066]'
              }`}
            >
              {negPromptLength} / {MOSS_MAX_NEGATIVE_PROMPT_LENGTH}
            </span>
          </div>
          <textarea
            id={negPromptId}
            rows={3}
            maxLength={MOSS_MAX_NEGATIVE_PROMPT_LENGTH}
            data-testid="imggen-moss-negative-prompt"
            aria-invalid={negPromptTooLong}
            aria-describedby={negPromptDescId}
            value={config.negative_prompt}
            onChange={(e) => onChange({ negative_prompt: e.target.value })}
            placeholder="可选，如 blurry, low quality, watermark（最多 800 字符）"
            className={`${INPUT_CLS} ${negPromptTooLong ? 'border-[#D96B64]' : ''}`}
          />
          {!samplingState.negativePromptEffective ? (
            <p
              id={negPromptDescId}
              role="status"
              data-testid="imggen-moss-cfg-neg-hint"
              className="rounded-xl border border-[#F3D1A7] bg-[#FEF3E6] px-3 py-2 text-[11px] text-[#8F4F14]"
            >
              当前 CFG = 1，负面词需 CFG &gt; 1 才生效（可切至 high / max 档，或在下方高级采样中将 CFG 调大）。
            </p>
          ) : (
            <p id={negPromptDescId} className="text-[11px] text-[#7D7066]">
              当前有效 CFG = {samplingState.cfg}，负面提示词与负面词预设将在生图时自动生效。
            </p>
          )}
        </div>
      </DisclosureSection>

      {/* ⑥ 高级采样、细节增强与光学后期 */}
      <DisclosureSection
        variant="subtle"
        testId="imggen-moss-sampling-disclosure"
        icon={<Sliders className="w-4 h-4" />}
        title="高级采样、细节增强与光学后期"
        description="29 种采样器、11 种调度器、实时算力预算 W 护栏、细节增强与 5 项光学后期"
        summary={samplingSummary}
        badge={
          samplingState.overBudget ? (
            <span className="rounded-full border border-[#F3C4C1] bg-[#FDF0EF] px-2 py-0.5 text-[10px] font-semibold text-[#9E2F2A]">
              算力超限
            </span>
          ) : undefined
        }
      >
        {/* 实时算力预算进度条 + 超限告警 */}
        <div className="rounded-xl border border-[#EAE2D7] bg-[#FFFDFA] p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-[#5A4F47]">
              算力预算（{samplingState.tier} 档）
            </span>
            <span
              data-testid="imggen-moss-budget-value"
              className={`font-semibold tabular-nums ${
                samplingState.overBudget ? 'text-[#9E2F2A]' : 'text-[#2C2520]'
              }`}
            >
              W = {samplingState.work} / {samplingState.budget}
            </span>
          </div>
          <div
            role="progressbar"
            aria-label="MOSS 采样算力预算"
            aria-valuemin={0}
            aria-valuemax={samplingState.budget}
            aria-valuenow={samplingState.work}
            className="h-2 w-full overflow-hidden rounded-full bg-[#E8E0D5]"
          >
            <div
              className={`h-full rounded-full motion-safe:transition-all ${
                samplingState.overBudget ? 'bg-[#A63530]' : 'bg-[#C86D4E]'
              }`}
              style={{ width: `${budgetPercent}%` }}
            />
          </div>

          {samplingState.overBudget && (
            <div
              role="alert"
              data-testid="imggen-moss-budget-alert"
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#F3C4C1] bg-[#FDF0EF] px-3 py-2 text-xs text-[#9E2F2A]"
            >
              <span className="flex items-center gap-1.5 min-w-0">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>
                  算力超限：当前 W = {samplingState.work} 超出 {samplingState.tier} 档上限{' '}
                  {samplingState.budget}
                  {!samplingState.suggestedTier && '（请降低步数/CFG 或改用一阶采样器）'}
                </span>
              </span>
              {samplingState.suggestedTier &&
                samplingState.suggestedTier !== samplingState.tier && (
                  <button
                    type="button"
                    data-testid="imggen-moss-switch-suggested-tier"
                    onClick={() => onChange({ quality: samplingState.suggestedTier! })}
                    className={`rounded-lg border border-[#E8BFA9] bg-[#FCEEE8] hover:bg-[#F7DFD3] px-2.5 py-1 text-xs font-medium text-[#B35B3D] cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
                  >
                    一键切到 {samplingState.suggestedTier} 档
                  </button>
                )}
            </div>
          )}
        </div>

        {/* 采样器与调度器 */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div className="min-w-0">
            <label htmlFor={samplerId} className={LABEL_CLS}>
              采样器（Sampler · 29 种）
            </label>
            <select
              id={samplerId}
              data-testid="imggen-moss-sampler"
              value={config.sampler}
              onChange={(e) => onChange({ sampler: e.target.value })}
              className={INPUT_CLS}
            >
              <option value="">
                沿用档位默认（{defaultSamplerMeta?.label ?? samplingState.defaultSampler}）
              </option>
              {samplerOptions.map((opt) => {
                const suffix = opt.secondOrder
                  ? ' [2× 二阶]'
                  : opt.recommended
                    ? ' [推荐]'
                    : '';
                return (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                    {suffix}
                  </option>
                );
              })}
            </select>
          </div>

          <div className="min-w-0">
            <label htmlFor={schedulerId} className={LABEL_CLS}>
              调度器（Scheduler · 11 种）
            </label>
            <select
              id={schedulerId}
              data-testid="imggen-moss-scheduler"
              value={config.scheduler}
              onChange={(e) => onChange({ scheduler: e.target.value })}
              className={INPUT_CLS}
            >
              <option value="">默认（Simple）</option>
              {schedulerOptions.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                  {opt.recommended ? ' [推荐]' : ''}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Steps / CFG / Shift */}
        <div className="rounded-xl border border-[#EAE2D7] bg-[#FFFDFA] p-3 space-y-3">
          <SliderNumRow
            id={stepsId}
            label="采样步数"
            testId="imggen-moss-steps"
            value={config.steps}
            sliderValue={samplingState.steps}
            placeholder={`${samplingState.tierDefaults.steps}（默认）`}
            min={1}
            max={80}
            step={1}
            round
            onChange={(steps) => onChange({ steps })}
          />
          <SliderNumRow
            id={cfgId}
            label="引导 CFG"
            testId="imggen-moss-cfg"
            value={config.cfg}
            sliderValue={samplingState.cfg}
            placeholder={`${samplingState.tierDefaults.cfg}（默认）`}
            min={1}
            max={8}
            step={0.5}
            onChange={(cfg) => onChange({ cfg })}
          />
          <SliderNumRow
            id={shiftId}
            label="Shift 偏移"
            testId="imggen-moss-shift"
            value={config.shift}
            sliderValue={samplingState.shift}
            placeholder="5（默认）"
            min={0.1}
            max={20}
            step={0.5}
            onChange={(shift) => onChange({ shift })}
          />
        </div>

        {/* Seed + 细节增强 */}
        <div className="rounded-xl border border-[#EAE2D7] bg-[#FFFDFA] p-3 space-y-3">
          {/* 随机种子 */}
          <div className="flex flex-wrap sm:flex-nowrap items-center gap-2 min-w-0">
            <label htmlFor={seedId} className="w-24 shrink-0 text-xs font-medium text-[#5A4F47]">
              随机种子
            </label>
            <div className="flex items-center gap-1.5 min-w-0 flex-1">
              <input
                id={seedId}
                type="number"
                data-testid="imggen-moss-seed"
                min={0}
                max={9007199254740991}
                step={1}
                placeholder="随机（-1）"
                value={config.seed >= 0 ? config.seed : ''}
                onChange={(e) => {
                  const raw = e.target.value.trim();
                  if (raw === '') {
                    onChange({ seed: -1 });
                    return;
                  }
                  const n = Number(raw);
                  if (Number.isSafeInteger(n) && n >= 0) {
                    onChange({ seed: n });
                  }
                }}
                className={`${INPUT_CLS} py-1.5 text-xs tabular-nums`}
              />
              {config.seed >= 0 && (
                <button
                  type="button"
                  aria-label="清空种子恢复随机"
                  title="清空种子（恢复随机）"
                  onClick={() => onChange({ seed: -1 })}
                  className={`rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#F5EFE6] p-2 text-[#7D7066] hover:text-[#2C2520] cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              )}
              <button
                type="button"
                data-testid="imggen-moss-roll-seed"
                aria-label="生成随机种子"
                title="随机生成固定种子"
                onClick={() => onChange({ seed: generateMossRandomSeed() })}
                className={`rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#F5EFE6] p-2 text-[#5A4F47] hover:text-[#B35B3D] cursor-pointer shrink-0 ${FOCUS_RING_CLS}`}
              >
                <Dices className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>

          {/* 细节增强三档 + 自定义精调 */}
          <div className="space-y-2 border-t border-[#EAE2D7]/80 pt-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-[#5A4F47]">细节增强（detail_amount）</span>
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="细节增强档位">
                {(
                  [
                    { id: 'off', label: '关闭' },
                    { id: 'light', label: '轻度 0.12' },
                    { id: 'strong', label: '增强 0.25' },
                  ] as Array<{ id: 'off' | 'light' | 'strong'; label: string }>
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    data-testid={`imggen-moss-detail-${opt.id}`}
                    aria-pressed={samplingState.detailLevel === opt.id}
                    onClick={() =>
                      onChange({ detail_amount: MOSS_DETAIL_PRESET_VALUES[opt.id] })
                    }
                    className={pillCls(samplingState.detailLevel === opt.id, true)}
                  >
                    {opt.label}
                  </button>
                ))}
                {samplingState.detailLevel === 'custom' && (
                  <span className="inline-flex items-center rounded-full border border-[#E8BFA9] bg-[#FCEEE8] px-2 py-0.5 text-[10px] font-medium text-[#B35B3D] tabular-nums">
                    自定义 {config.detail_amount}
                  </span>
                )}
              </div>
            </div>

            <SliderNumRow
              id={detailCustomId}
              label="细节精调"
              testId="imggen-moss-detail-custom"
              value={config.detail_amount}
              sliderValue={config.detail_amount ?? 0}
              placeholder="0（关闭）"
              min={-2}
              max={2}
              step={0.05}
              onChange={(detail_amount) =>
                onChange({
                  detail_amount:
                    detail_amount === null || Math.abs(detail_amount) < 1e-6
                      ? null
                      : detail_amount,
                })
              }
            />

            {samplingState.sdeDetailWarning && (
              <p
                role="status"
                data-testid="imggen-moss-sde-hint"
                className="rounded-xl border border-[#F3D1A7] bg-[#FEF3E6] px-3 py-2 text-[11px] text-[#8F4F14] leading-relaxed"
              >
                提示：SDE / 祖先采样器配合细节增强如出现颗粒感，可将细节增强切回「关闭」或换用 RES Multistep / Euler。
              </p>
            )}
          </div>
        </div>

        {/* 光学后期微调（折叠子区） */}
        <DisclosureSection
          variant="subtle"
          testId="imggen-moss-post-disclosure"
          defaultOpen={samplingState.hasActivePost}
          title="光学后期微调（post）"
          summary={activePostCount > 0 ? `已启用 ${activePostCount} 项` : '默认关闭'}
        >
          <div className="space-y-2.5">
            {MOSS_POST_FIELDS.map((field) => {
              const rawVal = config.post?.[field.key];
              const value = typeof rawVal === 'number' && rawVal > 0 ? rawVal : null;
              return (
                <SliderNumRow
                  key={field.key}
                  id={`${postBaseId}-${field.key}`}
                  label={field.label}
                  testId={`imggen-moss-post-${field.key}`}
                  value={value}
                  sliderValue={samplingState.post[field.key]}
                  placeholder="0"
                  min={0}
                  max={1}
                  step={0.05}
                  onChange={(next) => handlePostFieldChange(field.key, next)}
                />
              );
            })}
            {samplingState.hasActivePost && (
              <div className="flex justify-end pt-1">
                <button
                  type="button"
                  data-testid="imggen-moss-post-reset"
                  onClick={() => onChange({ post: {} })}
                  className={`inline-flex items-center gap-1 rounded-lg border border-[#DDD3C5] bg-white hover:bg-[#F5EFE6] px-2.5 py-1 text-[11px] font-medium text-[#5A4F47] cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  <RotateCcw className="w-3 h-3" aria-hidden="true" />
                  全部归零
                </button>
              </div>
            )}
          </div>
        </DisclosureSection>

        {/* 代理地址 */}
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <label htmlFor={proxyId} className="text-xs font-medium text-[#5A4F47]">
              代理地址 (proxy_url)
            </label>
            <div className="flex flex-wrap gap-1">
              <button
                type="button"
                aria-pressed={trimmedProxy === DEFAULT_MOSS_PROXY_URL}
                onClick={() => onChange({ proxy_url: DEFAULT_MOSS_PROXY_URL })}
                className={pillCls(trimmedProxy === DEFAULT_MOSS_PROXY_URL, true)}
              >
                本地 SOCKS5 代理 (127.0.0.1:1080)
              </button>
              <button
                type="button"
                aria-pressed={!trimmedProxy}
                onClick={() => onChange({ proxy_url: '' })}
                className={pillCls(!trimmedProxy, true)}
              >
                直连
              </button>
            </div>
          </div>
          <input
            id={proxyId}
            type="text"
            data-testid="imggen-moss-proxy-url"
            value={config.proxy_url}
            onChange={(e) => onChange({ proxy_url: e.target.value })}
            placeholder="留空直连，如 socks5h://127.0.0.1:1080"
            className={INPUT_CLS}
          />
          <p className="text-[11px] text-[#8C7F74]">
            默认留空直连；仅当服务器无法直连星桥接口时按需填写本地代理。
          </p>
        </div>

        {/* 重置高级采样按钮 */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#EAE2D7]/80">
          <span className="text-[11px] text-[#7D7066]">
            {hasSamplingCustomizations
              ? `已自定义 ${samplingState.customCount + (config.seed >= 0 ? 1 : 0)} 项高级参数`
              : '当前全部沿用质量档位默认参数'}
          </span>
          <button
            type="button"
            data-testid="imggen-moss-reset-sampling"
            disabled={!hasSamplingCustomizations}
            onClick={handleResetSampling}
            className={`inline-flex items-center gap-1.5 rounded-xl border border-[#DDD3C5] bg-white hover:bg-[#F5EFE6] disabled:opacity-45 disabled:cursor-not-allowed px-3 py-1.5 text-xs font-medium text-[#5A4F47] motion-safe:transition-colors cursor-pointer ${FOCUS_RING_CLS}`}
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            重置高级采样为档位默认
          </button>
        </div>
      </DisclosureSection>
    </div>
  );
}

export default MossImageSettingsSection;
