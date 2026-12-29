/**
 * Starbridge MOSS Image (`moss-image`) domain types, constants, pure sampling/budget logic,
 * LoRA categorization & name-based favorites persistence.
 *
 * Strictly aligned with Starbridge MOSS Image official docs & ImagePlayground workbench
 * (MODULE 28561 / 46378 / 52360).
 */

export type MossQuality = 'medium' | 'high' | 'max';
export type MossQualityPreset = 'none' | 'default';
export type MossNegativePreset = 'none' | 'default' | 'clean';
export type MossDetailLevel = 'off' | 'light' | 'strong' | 'custom';

export interface MossPostConfig {
  bloom?: number;
  lut?: number;
  natural_look?: number;
  grain?: number;
  lens?: number;
}

export type MossPostFieldKey = keyof MossPostConfig;

export interface MossLoraSelection {
  slot: number;
  strength: number;
  name?: string;
  kind?: 'standard' | 'edit' | string;
  scope?: 'public' | 'hidden' | string;
  edit_format?: string | null;
  max_references?: number | null;
}

export interface MossLoraCatalogItem {
  slot: number;
  name: string;
  available: boolean;
  default_strength: number;
  scope: 'public' | 'hidden' | string;
  kind: 'standard' | 'edit' | string;
  edit_format?: string | null;
  min_references?: number | null;
  max_references?: number | null;
  incompatible?: string[];
}

export interface MossLoraCatalogResponse {
  ok: boolean;
  model: string;
  group: string;
  catalog_version: string;
  max_mix: number;
  total: number;
  public_count: number;
  hidden_count: number;
  edit_count: number;
  items: MossLoraCatalogItem[];
  message: string;
}

export interface MossImageBackendConfig {
  base_url: string;
  has_api_key: boolean;
  api_key_hint: string | null;
  model: string;
  group: string;
  size: string;
  quality: MossQuality | string;
  quality_preset: MossQualityPreset | string;
  negative_preset: MossNegativePreset | string;
  negative_prompt: string;
  seed: number;
  steps: number | null;
  cfg: number | null;
  shift: number | null;
  sampler: string;
  scheduler: string;
  detail_amount: number | null;
  post: MossPostConfig;
  edit_strength: number | null;
  auto_high_on_edit: boolean;
  enable_char_reference: boolean;
  enable_user_char_reference: boolean;
  loras: MossLoraSelection[];
  lora_catalog_version: string;
  proxy_url: string;
}

export interface MossQuickBaseUrl {
  id: string;
  label: string;
  url: string;
}

export interface MossGroupPreset {
  id: string;
  value: string;
  label: string;
  description: string;
}

export interface MossTierDefault {
  quality: MossQuality;
  label: string;
  shortLabel: string;
  description: string;
  steps: number;
  cfg: number;
  editCfg: number;
  sampler: string;
  budget: number;
}

export interface MossSamplerOption {
  value: string;
  label: string;
  recommended: boolean;
  secondOrder: boolean;
  sdeOrAncestral: boolean;
}

export interface MossSchedulerOption {
  value: string;
  label: string;
  recommended: boolean;
}

export interface MossPostFieldMeta {
  key: MossPostFieldKey;
  label: string;
  shortLabel: string;
  description: string;
}

export type MossLoraCategory =
  | '风格渲染'
  | '光影与氛围'
  | '画师'
  | '细节修正与构图'
  | '人物一致性编辑'
  | '其他';

export type MossSizeTier = '1K' | '2K' | '4K';

export interface MossParsedSize {
  width: number;
  height: number;
}

export interface MossSizeValidationResult {
  valid: boolean;
  width: number;
  height: number;
  pixels: number;
  tier: MossSizeTier | null;
  error: string | null;
}

export interface MossSamplingState {
  tier: MossQuality;
  is4k: boolean;
  defaultSampler: string;
  tierDefaults: {
    steps: number;
    cfg: number;
    sampler: string;
    budget: number;
  };
  steps: number;
  cfg: number;
  shift: number;
  sampler: string;
  scheduler: string;
  detailAmount: number | null;
  detailLevel: MossDetailLevel;
  post: Required<MossPostConfig>;
  hasActivePost: boolean;
  work: number;
  budget: number;
  overBudget: boolean;
  suggestedTier: MossQuality | null;
  sdeDetailWarning: boolean;
  negativePromptEffective: boolean;
  customCount: number;
}

// --- Constants ---

export const DEFAULT_MOSS_BASE_URL = 'https://api.starbridge.zone';
export const DEFAULT_MOSS_MODEL = 'moss-image';
export const DEFAULT_MOSS_SIZE = '768x1024';
export const MOSS_CUSTOM_SIZE_OPTION_VALUE = '__custom__';
export const DEFAULT_MOSS_PROXY_URL = 'socks5h://127.0.0.1:1080';

export const MOSS_DEFAULT_MODELS: readonly string[] = [DEFAULT_MOSS_MODEL];

export const MOSS_MAX_NEGATIVE_PROMPT_LENGTH = 800;
export const MOSS_MAX_LORA_MIX = 32;
export const MOSS_MIN_SIDE = 256;
export const MOSS_MAX_SIDE = 4096;
export const MOSS_SIDE_STEP = 16;
export const MOSS_MIN_PIXELS = 512 * 512; // 262,144
export const MOSS_1K_MAX_PIXELS = 1024 * 1024; // 1,048,576
export const MOSS_2K_MAX_PIXELS = 2048 * 2048; // 4,194,304
export const MOSS_MAX_PIXELS = 3840 * 2160; // 8,294,400

export const MOSS_QUICK_BASE_URLS: readonly MossQuickBaseUrl[] = [
  { id: 'main', label: '星桥主线路', url: 'https://aiapi.starbridge.zone' },
  { id: 'cdn', label: '星桥国际 CDN', url: 'https://ai-api.starbridge.zone' },
  { id: 'backup', label: '星桥备用', url: 'https://api.starbridge.zone' },
];

export const MOSS_GROUP_PRESETS: readonly MossGroupPreset[] = [
  {
    id: 'default',
    value: '',
    label: '密钥默认（留空）',
    description: '固定分组密钥按绑定分组自动路由，不附加分组头',
  },
  {
    id: 'self_hosted',
    value: '自部署',
    label: '自部署',
    description: '公共分组，可拉取与调用公共 LoRA',
  },
  {
    id: 'moss',
    value: 'MOSS',
    label: 'MOSS（隐藏 LoRA）',
    description: '融合密钥指定 MOSS 子组，可拉取并调用隐藏扩展 LoRA',
  },
];

export const MOSS_SIZE_PRESETS: readonly string[] = [
  '512x512',
  '768x1024',
  '1024x768',
  '1024x1024',
  '1024x1536',
  '1536x1024',
  '1920x1088',
  '1088x1920',
  '2048x2048',
  '3840x2160',
  '2160x3840',
];

export const MOSS_TIER_DEFAULTS: Record<MossQuality, MossTierDefault> = {
  medium: {
    quality: 'medium',
    label: '标准 · 8 步',
    shortLabel: 'medium',
    description: '8 步 · CFG 1 · Euler · W ≤ 12',
    steps: 8,
    cfg: 1,
    editCfg: 1,
    sampler: 'euler',
    budget: 12,
  },
  high: {
    quality: 'high',
    label: '精细 · 25 步',
    shortLabel: 'high',
    description: '25 步 · CFG 2.5（编辑 3.5）· RES Multistep · W ≤ 50',
    steps: 25,
    cfg: 2.5,
    editCfg: 3.5,
    sampler: 'res_multistep',
    budget: 50,
  },
  max: {
    quality: 'max',
    label: '极致 · 50 步',
    shortLabel: 'max',
    description: '50 步 · CFG 3（编辑 4）· Euler · W ≤ 477',
    steps: 50,
    cfg: 3,
    editCfg: 4,
    sampler: 'euler',
    budget: 477,
  },
};

const SECOND_ORDER_SAMPLER_SET = new Set<string>([
  'heun',
  'dpm_2',
  'dpm_2_ancestral',
  'dpmpp_2s_ancestral',
  'dpmpp_sde',
  'dpmpp_sde_gpu',
  'seeds_2',
  'sa_solver',
]);

const SDE_ANCESTRAL_SAMPLER_SET = new Set<string>([
  'euler_ancestral',
  'euler_ancestral_cfg_pp',
  'res_multistep_ancestral',
  'dpmpp_2m_sde',
  'dpmpp_2m_sde_gpu',
  'dpmpp_3m_sde',
  'dpmpp_3m_sde_gpu',
  'er_sde',
  'dpm_2_ancestral',
  'dpmpp_2s_ancestral',
  'dpmpp_sde',
  'dpmpp_sde_gpu',
  'seeds_2',
  'lcm',
]);

const RECOMMENDED_SAMPLER_SET = new Set<string>([
  'res_multistep',
  'euler',
  'dpmpp_2m',
  'uni_pc',
]);

const SAMPLER_ENTRIES: ReadonlyArray<readonly [string, string]> = [
  ['res_multistep', 'RES Multistep'],
  ['euler', 'Euler'],
  ['dpmpp_2m', 'DPM++ 2M'],
  ['uni_pc', 'UniPC'],
  ['euler_ancestral', 'Euler a'],
  ['dpmpp_2m_sde', 'DPM++ 2M SDE'],
  ['dpmpp_2m_sde_gpu', 'DPM++ 2M SDE GPU'],
  ['dpmpp_3m_sde', 'DPM++ 3M SDE'],
  ['dpmpp_3m_sde_gpu', 'DPM++ 3M SDE GPU'],
  ['er_sde', 'ER-SDE'],
  ['res_multistep_ancestral', 'RES Multistep a'],
  ['uni_pc_bh2', 'UniPC BH2'],
  ['deis', 'DEIS'],
  ['euler_cfg_pp', 'Euler CFG++'],
  ['euler_ancestral_cfg_pp', 'Euler a CFG++'],
  ['ipndm', 'IPNDM'],
  ['ipndm_v', 'IPNDM V'],
  ['gradient_estimation', 'Gradient Estimation'],
  ['ddim', 'DDIM'],
  ['lcm', 'LCM'],
  ['lms', 'LMS'],
  ['heun', 'Heun'],
  ['dpmpp_2s_ancestral', 'DPM++ 2S a'],
  ['dpmpp_sde', 'DPM++ SDE'],
  ['dpmpp_sde_gpu', 'DPM++ SDE GPU'],
  ['seeds_2', 'SEEDS 2'],
  ['sa_solver', 'SA-Solver'],
  ['dpm_2', 'DPM2'],
  ['dpm_2_ancestral', 'DPM2 a'],
];

export const MOSS_SAMPLERS: readonly MossSamplerOption[] = SAMPLER_ENTRIES.map(
  ([value, label]) => ({
    value,
    label,
    recommended: RECOMMENDED_SAMPLER_SET.has(value),
    secondOrder: SECOND_ORDER_SAMPLER_SET.has(value),
    sdeOrAncestral: SDE_ANCESTRAL_SAMPLER_SET.has(value),
  }),
);

const VALID_SAMPLER_SET = new Set<string>(MOSS_SAMPLERS.map((s) => s.value));

const RECOMMENDED_SCHEDULER_SET = new Set<string>(['simple', 'beta57', 'karras']);

const SCHEDULER_ENTRIES: ReadonlyArray<readonly [string, string]> = [
  ['simple', 'Simple'],
  ['beta57', 'Beta57'],
  ['karras', 'Karras'],
  ['beta', 'Beta'],
  ['sgm_uniform', 'SGM Uniform'],
  ['bong_tangent', 'Bong Tangent'],
  ['normal', 'Normal'],
  ['exponential', 'Exponential'],
  ['linear_quadratic', 'Linear Quadratic'],
  ['ddim_uniform', 'DDIM Uniform'],
  ['kl_optimal', 'KL Optimal'],
];

export const MOSS_SCHEDULERS: readonly MossSchedulerOption[] = SCHEDULER_ENTRIES.map(
  ([value, label]) => ({
    value,
    label,
    recommended: RECOMMENDED_SCHEDULER_SET.has(value),
  }),
);

const VALID_SCHEDULER_SET = new Set<string>(MOSS_SCHEDULERS.map((s) => s.value));

export const MOSS_QUALITY_PRESET_TEXTS: Record<MossQualityPreset, string> = {
  none: '',
  default:
    '大师级杰作，极致画质与精细细节，构图考究平衡，光影自然通透且层次分明，丰富的表面材质与微纹理刻画，主体清晰锐利，色彩高级和谐，高完成度',
};

export const MOSS_NEGATIVE_PRESET_TEXTS: Record<MossNegativePreset, string> = {
  none: '',
  default:
    'worst quality, low quality, lowres, blurry, out of focus, jpeg artifacts, bad anatomy, deformed hands, extra fingers, fused fingers, distorted face, asymmetric eyes, bad proportions, plastic skin, waxy texture, oversaturated, watermark, text, signature, logo, cropped, censored',
  clean:
    'watermark, signature, logo, brand mark, text, subtitle, caption, UI overlay, border, white frame, letterbox, timestamp, jpeg artifacts, compression noise, blurry, cropped edge',
};

export const MOSS_POST_FIELDS: readonly MossPostFieldMeta[] = [
  {
    key: 'bloom',
    label: '柔光 Bloom',
    shortLabel: '柔光',
    description: '高光柔化与朦胧光晕',
  },
  {
    key: 'lut',
    label: '色调 LUT',
    shortLabel: '色调',
    description: '电影感色调映射增强',
  },
  {
    key: 'natural_look',
    label: '自然质感',
    shortLabel: '自然',
    description: '弱化数码锐化，观感更柔和自然',
  },
  {
    key: 'grain',
    label: '胶片颗粒',
    shortLabel: '颗粒',
    description: '模拟胶片微颗粒纹理',
  },
  {
    key: 'lens',
    label: '镜头色散',
    shortLabel: '镜头',
    description: '轻微光学镜头边缘色散与氛围感',
  },
];

export const MOSS_DETAIL_PRESET_VALUES: Record<'off' | 'light' | 'strong', number | null> = {
  off: null,
  light: 0.12,
  strong: 0.25,
};

export const MOSS_LORA_CATEGORIES: readonly MossLoraCategory[] = [
  '风格渲染',
  '光影与氛围',
  '画师',
  '细节修正与构图',
  '人物一致性编辑',
  '其他',
];

export const DEFAULT_MOSS_IMAGE_CONFIG: MossImageBackendConfig = {
  base_url: DEFAULT_MOSS_BASE_URL,
  has_api_key: false,
  api_key_hint: null,
  model: DEFAULT_MOSS_MODEL,
  group: '',
  size: DEFAULT_MOSS_SIZE,
  quality: 'medium',
  quality_preset: 'none',
  negative_preset: 'none',
  negative_prompt: '',
  seed: -1,
  steps: null,
  cfg: null,
  shift: null,
  sampler: '',
  scheduler: '',
  detail_amount: null,
  post: {},
  edit_strength: null,
  auto_high_on_edit: true,
  enable_char_reference: true,
  enable_user_char_reference: false,
  loras: [],
  lora_catalog_version: '',
  proxy_url: '',
};

export const MOSS_FAVORITE_LORAS_STORAGE_KEY = 'tide_town.moss.favorite_loras.v1';
export const MOSS_FAVORITE_LORAS_EVENT = 'tide-town-moss-lora-favorites';
const MAX_FAVORITE_LORAS = 200;
const MAX_FAVORITE_LORA_NAME_LENGTH = 120;

// --- Pure Helpers ---

function asFiniteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function normalizeMossQuality(quality: string | null | undefined): MossQuality {
  const cleaned = typeof quality === 'string' ? quality.trim().toLowerCase() : '';
  if (cleaned === 'high' || cleaned === 'max') return cleaned;
  return 'medium';
}

export function parseMossSize(size: string): MossParsedSize | null {
  if (typeof size !== 'string') return null;
  const match = /^\s*(\d{1,5})\s*[x×X]\s*(\d{1,5})\s*$/.exec(size);
  if (!match) return null;
  const width = Number(match[1]);
  const height = Number(match[2]);
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width <= 0 || height <= 0) {
    return null;
  }
  return { width, height };
}

export function getMossSizeTier(width: number, height: number): MossSizeTier | null {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return null;
  }
  const pixels = width * height;
  if (pixels <= MOSS_1K_MAX_PIXELS) return '1K';
  if (pixels <= MOSS_2K_MAX_PIXELS) return '2K';
  return '4K';
}

export function formatMossSizeOptionLabel(size: string): string {
  const parsed = parseMossSize(size);
  if (!parsed) return typeof size === 'string' ? size : '';
  const { width, height } = parsed;
  const tier = getMossSizeTier(width, height);
  if (!tier) return size;

  let orientation: string;
  if (width === height) {
    orientation = '方图';
  } else if (width > height) {
    orientation = width / height >= 1.7 ? '宽屏' : '横图';
  } else {
    orientation = height / width >= 1.7 ? '竖屏' : '竖图';
  }

  const metaParts: string[] = tier === '4K' ? ['4K', '不支持编辑 LoRA'] : [`${tier} 档`];
  if (`${width}x${height}` === DEFAULT_MOSS_SIZE) {
    metaParts.push('默认');
  }

  return `${width}×${height} · ${orientation}（${metaParts.join(' · ')}）`;
}

export function validateMossCustomSize(w: number, h: number): MossSizeValidationResult {
  const validInts = Number.isSafeInteger(w) && Number.isSafeInteger(h);
  const pixels = validInts && w > 0 && h > 0 ? w * h : 0;
  const tier = validInts && w > 0 && h > 0 ? getMossSizeTier(w, h) : null;

  if (!validInts) {
    return {
      valid: false,
      width: w,
      height: h,
      pixels: 0,
      tier: null,
      error: '宽度和高度必须为正整数',
    };
  }
  if (w < MOSS_MIN_SIDE || h < MOSS_MIN_SIDE || w > MOSS_MAX_SIDE || h > MOSS_MAX_SIDE) {
    return {
      valid: false,
      width: w,
      height: h,
      pixels,
      tier,
      error: `单边尺寸须在 ${MOSS_MIN_SIDE}–${MOSS_MAX_SIDE} 像素之间`,
    };
  }
  if (w % MOSS_SIDE_STEP !== 0 || h % MOSS_SIDE_STEP !== 0) {
    return {
      valid: false,
      width: w,
      height: h,
      pixels,
      tier,
      error: '宽度和高度均须为 16 的倍数',
    };
  }
  if (pixels < MOSS_MIN_PIXELS) {
    return {
      valid: false,
      width: w,
      height: h,
      pixels,
      tier,
      error: '总像素不能低于 512×512（262,144 像素）',
    };
  }
  if (pixels > MOSS_MAX_PIXELS) {
    return {
      valid: false,
      width: w,
      height: h,
      pixels,
      tier,
      error: '总像素不能超过 3840×2160（8,294,400 像素）',
    };
  }
  return {
    valid: true,
    width: w,
    height: h,
    pixels,
    tier,
    error: null,
  };
}

export function isMoss4kSize(size: string): boolean {
  const parsed = parseMossSize(size);
  if (!parsed) return false;
  return parsed.width * parsed.height > MOSS_2K_MAX_PIXELS;
}

export function isSecondOrderMossSampler(sampler: string): boolean {
  if (typeof sampler !== 'string') return false;
  return SECOND_ORDER_SAMPLER_SET.has(sampler.trim().toLowerCase());
}

export function isSdeAncestralMossSampler(sampler: string): boolean {
  if (typeof sampler !== 'string') return false;
  return SDE_ANCESTRAL_SAMPLER_SET.has(sampler.trim().toLowerCase());
}

export function computeMossWork(steps: number, cfg: number, sampler: string): number {
  const safeSteps = Number.isFinite(steps) && steps > 0 ? Math.trunc(steps) : 0;
  if (safeSteps <= 0) return 0;
  const stepCost = isSecondOrderMossSampler(sampler) ? 2 * safeSteps - 1 : safeSteps;
  const cfgMultiplier = Number.isFinite(cfg) && cfg > 1 ? 2 : 1;
  return stepCost * cfgMultiplier;
}

export function getMossDetailLevel(detailAmount: number | null | undefined): MossDetailLevel {
  const num = asFiniteNumber(detailAmount);
  if (num === null || Math.abs(num) < 1e-6) return 'off';
  if (Math.abs(num - 0.12) < 1e-6) return 'light';
  if (Math.abs(num - 0.25) < 1e-6) return 'strong';
  return 'custom';
}

export function evaluateMossSamplingState(
  cfg: MossImageBackendConfig,
  opts?: { isEdit?: boolean },
): MossSamplingState {
  const isEdit = Boolean(opts?.isEdit);
  const tier = normalizeMossQuality(cfg.quality);
  const baseTier = MOSS_TIER_DEFAULTS[tier];
  const tierDefaults = {
    steps: baseTier.steps,
    cfg: isEdit ? baseTier.editCfg : baseTier.cfg,
    sampler: baseTier.sampler,
    budget: baseTier.budget,
  };

  const customSteps = asFiniteNumber(cfg.steps);
  const customCfg = asFiniteNumber(cfg.cfg);
  const customShift = asFiniteNumber(cfg.shift);
  const customSamplerRaw = typeof cfg.sampler === 'string' ? cfg.sampler.trim() : '';
  const customSampler = VALID_SAMPLER_SET.has(customSamplerRaw) ? customSamplerRaw : '';
  const customSchedulerRaw = typeof cfg.scheduler === 'string' ? cfg.scheduler.trim() : '';
  const customScheduler = VALID_SCHEDULER_SET.has(customSchedulerRaw) ? customSchedulerRaw : '';

  const steps = customSteps !== null ? Math.trunc(customSteps) : tierDefaults.steps;
  const effectiveCfg = customCfg !== null ? customCfg : tierDefaults.cfg;
  const shift = customShift !== null ? customShift : 5;
  const sampler = customSampler || tierDefaults.sampler;
  const scheduler = customScheduler || 'simple';

  const rawPost = cfg.post && typeof cfg.post === 'object' ? cfg.post : {};
  const post: Required<MossPostConfig> = {
    bloom: Math.max(0, asFiniteNumber(rawPost.bloom) ?? 0),
    lut: Math.max(0, asFiniteNumber(rawPost.lut) ?? 0),
    natural_look: Math.max(0, asFiniteNumber(rawPost.natural_look) ?? 0),
    grain: Math.max(0, asFiniteNumber(rawPost.grain) ?? 0),
    lens: Math.max(0, asFiniteNumber(rawPost.lens) ?? 0),
  };
  const hasActivePost = MOSS_POST_FIELDS.some((field) => post[field.key] > 0);

  const detailAmount = asFiniteNumber(cfg.detail_amount);
  const detailLevel = getMossDetailLevel(detailAmount);
  const editStrength = asFiniteNumber(cfg.edit_strength);

  const work = computeMossWork(steps, effectiveCfg, sampler);
  const budget = tierDefaults.budget;
  const overBudget = work > budget;

  let suggestedTier: MossQuality | null = null;
  for (const candidate of ['medium', 'high', 'max'] as const) {
    const candidateDefaults = MOSS_TIER_DEFAULTS[candidate];
    const candidateSteps = customSteps !== null ? Math.trunc(customSteps) : candidateDefaults.steps;
    const candidateCfg =
      customCfg !== null ? customCfg : isEdit ? candidateDefaults.editCfg : candidateDefaults.cfg;
    const candidateSampler = customSampler || candidateDefaults.sampler;
    if (computeMossWork(candidateSteps, candidateCfg, candidateSampler) <= candidateDefaults.budget) {
      suggestedTier = candidate;
      break;
    }
  }

  let customCount = 0;
  if (customSteps !== null) customCount += 1;
  if (customCfg !== null) customCount += 1;
  if (customShift !== null) customCount += 1;
  if (customSampler) customCount += 1;
  if (customScheduler && customScheduler !== 'simple') customCount += 1;
  if (detailAmount !== null && Math.abs(detailAmount) >= 1e-6) customCount += 1;
  if (hasActivePost) customCount += 1;
  if (editStrength !== null) customCount += 1;

  return {
    tier,
    is4k: isMoss4kSize(cfg.size),
    defaultSampler: tierDefaults.sampler,
    tierDefaults,
    steps,
    cfg: effectiveCfg,
    shift,
    sampler,
    scheduler,
    detailAmount,
    detailLevel,
    post,
    hasActivePost,
    work,
    budget,
    overBudget,
    suggestedTier,
    sdeDetailWarning: isSdeAncestralMossSampler(sampler) && (detailAmount ?? 0) > 0,
    negativePromptEffective: effectiveCfg > 1,
    customCount,
  };
}

/**
 * Switch MOSS quality tier and clear manual `steps`/`cfg`/`sampler` overrides,
 * matching Starbridge ImagePlayground `MODULE 28561` function `j`.
 */
export function applyMossQualityChange(
  cfg: MossImageBackendConfig,
  nextQuality: MossQuality,
): MossImageBackendConfig {
  return {
    ...cfg,
    quality: normalizeMossQuality(nextQuality),
    steps: null,
    cfg: null,
    sampler: '',
  };
}

export function classifyMossLoraCategory(name: string, kind?: string): MossLoraCategory {
  const normalizedKind = typeof kind === 'string' ? kind.trim().toLowerCase() : '';
  const trimmed = typeof name === 'string' ? name.trim() : '';

  if (
    normalizedKind === 'edit' ||
    /^moss-image-edit\b/i.test(trimmed) ||
    trimmed.startsWith('人物一致性')
  ) {
    return '人物一致性编辑';
  }

  const prefix = trimmed.split(/[·/｜|]/)[0]?.trim() ?? '';
  if (prefix === '风格渲染' || trimmed.startsWith('风格渲染')) return '风格渲染';
  if (prefix === '光影与氛围' || trimmed.startsWith('光影与氛围')) return '光影与氛围';
  if (prefix === '画师' || trimmed.startsWith('画师')) return '画师';
  if (prefix === '细节修正与构图' || trimmed.startsWith('细节修正与构图')) {
    return '细节修正与构图';
  }
  return '其他';
}

export function getMossLoraDefaultStrength(
  item?: Pick<MossLoraCatalogItem, 'default_strength' | 'kind'> | null,
): number {
  const isEdit = item?.kind === 'edit';
  const raw = item?.default_strength;
  if (
    typeof raw === 'number' &&
    Number.isFinite(raw) &&
    raw !== 0 &&
    Math.abs(raw) <= 2 &&
    (!isEdit || raw > 0)
  ) {
    return raw;
  }
  return isEdit ? 1 : 0.6;
}

export function isValidMossLoraStrength(strength: number, kind?: string): boolean {
  if (typeof strength !== 'number' || !Number.isFinite(strength)) return false;
  if (kind === 'edit') {
    return strength > 0 && strength <= 2;
  }
  return strength !== 0 && Math.abs(strength) <= 2;
}

export function isAnimeEditLora(
  item?: {
    slot?: number;
    kind?: string;
    edit_format?: string | null;
    max_references?: number | null;
  } | null,
): boolean {
  if (!item || item.kind !== 'edit') return false;
  return item.edit_format === 'ai-toolkit' || item.max_references === 1 || item.slot === 85;
}

export function formatMossCatalogVersionShort(version: string): string {
  const trimmed = typeof version === 'string' ? version.trim() : '';
  if (!trimmed) return '';
  if (trimmed.length <= 12) return trimmed;
  return `${trimmed.slice(0, 11)}…`;
}

export function generateMossRandomSeed(): number {
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    return buf[0];
  }
  return Math.floor(Math.random() * 0xffffffff);
}

// --- Name-based Favorite LoRA Persistence (immune to catalog slot reordering) ---

function sanitizeFavoriteLoraNames(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const trimmed = item.trim();
    if (!trimmed || trimmed.length > MAX_FAVORITE_LORA_NAME_LENGTH || seen.has(trimmed)) {
      continue;
    }
    seen.add(trimmed);
    out.push(trimmed);
    if (out.length >= MAX_FAVORITE_LORAS) break;
  }
  return out;
}

function getSafeLocalStorage(): Storage | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      return window.localStorage;
    }
    const desc = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    if (desc && 'value' in desc && desc.value) {
      return desc.value as Storage;
    }
  } catch {
    return null;
  }
  return null;
}

export function loadMossFavoriteLoraNames(): string[] {
  const storage = getSafeLocalStorage();
  if (!storage) return [];
  try {
    const raw = storage.getItem(MOSS_FAVORITE_LORAS_STORAGE_KEY);
    if (!raw) return [];
    return sanitizeFavoriteLoraNames(JSON.parse(raw));
  } catch {
    return [];
  }
}

export function toggleMossFavoriteLoraName(name: string): string[] {
  const trimmed = typeof name === 'string' ? name.trim() : '';
  const current = loadMossFavoriteLoraNames();
  if (!trimmed || trimmed.length > MAX_FAVORITE_LORA_NAME_LENGTH) {
    return current;
  }

  const next = sanitizeFavoriteLoraNames(
    current.includes(trimmed)
      ? current.filter((item) => item !== trimmed)
      : [trimmed, ...current],
  );

  const storage = getSafeLocalStorage();
  if (storage) {
    try {
      if (next.length > 0) {
        storage.setItem(MOSS_FAVORITE_LORAS_STORAGE_KEY, JSON.stringify(next));
      } else {
        storage.removeItem(MOSS_FAVORITE_LORAS_STORAGE_KEY);
      }
    } catch {
      // Ignore quota / privacy mode storage errors cleanly.
    }
  }

  if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
    try {
      window.dispatchEvent(
        new CustomEvent(MOSS_FAVORITE_LORAS_EVENT, { detail: { names: next } }),
      );
    } catch {
      // Ignore event dispatch failures in restricted environments.
    }
  }

  return next;
}
