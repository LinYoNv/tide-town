import { apiRequest, buildApiUrl, extractCharReferenceFields } from './api';
import type { CharReferenceStatusFields } from './types';

export type ImageGenBackend = 'sta1n' | 'nai_native' | 'gpt_image';
export type ImageGenKind =
  | 'chat_selfie'
  | 'chat_scene'
  | 'wardrobe_ref'
  | 'character_ref'
  | 'daily_outfit'
  | 'test'
  | 'unknown';
export type NaiProtocolMode = 'native_ai' | 'legacy_openai';
export type GptImageApiMode = 'images_api' | 'chat_completions';

export interface ArtistPreset {
  id: string;
  label: string;
  tags: string;
}

export interface ArtistSlot {
  id: string;
  name: string;
  model: string;
  artists: string;
}

export interface NaiRelayPreset {
  id: string;
  label: string;
  base_url: string;
  note?: string;
}

export interface ImageGenPresets {
  artists: ArtistPreset[];
  default_artist_slots: ArtistSlot[];
  default_negative_prompt: string;
  nai_models: string[];
  sta1n_models: string[];
  sta1n_size_tiers: string[];
  resolutions: string[];
  samplers: string[];
  noise_schedules: string[];
  gpt_image_models: string[];
  gpt_image_sizes: string[];
  gpt_image_qualities: string[];
  gpt_image_formats: string[];
  gpt_image_backgrounds: string[];
  nai_relay_urls: NaiRelayPreset[];
}

export interface Sta1nBackendConfig {
  base_url: string;
  has_token: boolean;
  token_hint: string | null;
  model: string;
  size_tier: string;
  bypass_system_proxy: boolean;
}

export interface NaiNativeBackendConfig {
  base_url: string;
  has_api_key: boolean;
  api_key_hint: string | null;
  model: string;
  protocol_mode: NaiProtocolMode | string;
  proxy_url: string;
  enable_fallback: boolean;
  backup_base_url: string;
  has_backup_api_key: boolean;
  backup_api_key_hint: string | null;
  enable_char_reference: boolean;
  enable_user_char_reference: boolean;
  char_reference_strength: number;
  char_reference_fidelity: number;
}

export type NaiNativeConfig = NaiNativeBackendConfig;

export interface ConfiguredImageGenBackends {
  nai_native: boolean;
  sta1n: boolean;
  gpt_image: boolean;
}

export interface GptImageBackendConfig {
  base_url: string;
  has_api_key: boolean;
  api_key_hint: string | null;
  model: string;
  api_mode: GptImageApiMode | string;
  size: string;
  quality: string;
  output_format: string;
  background: string;
  proxy_url: string;
}

export interface ImageGenConfig {
  enabled: boolean;
  active_backend: ImageGenBackend;
  cache_max_mb: number;
  request_timeout: number;
  sta1n: Sta1nBackendConfig;
  nai_native: NaiNativeBackendConfig;
  gpt_image: GptImageBackendConfig;
  configured_backends?: ConfiguredImageGenBackends;
  artist_preset: string;
  custom_artist: string;
  enable_artist_slots: boolean;
  artist_slots: ArtistSlot[];
  active_artist_slot: string;
  negative_prompt: string;
  resolution: string;
  steps: number;
  scale: number;
  cfg_rescale: number;
  sampler: string;
  noise_schedule: string;
  seed: number;
  cache_files: number;
  cache_bytes: number;
  presets: ImageGenPresets;
}

export interface Sta1nConfigPatch {
  base_url?: string;
  token?: string;
  clear_token?: boolean;
  model?: string;
  size_tier?: string;
  bypass_system_proxy?: boolean;
}

export interface NaiNativeConfigPatch {
  base_url?: string;
  api_key?: string;
  clear_api_key?: boolean;
  model?: string;
  protocol_mode?: NaiProtocolMode | string;
  proxy_url?: string;
  enable_fallback?: boolean;
  backup_base_url?: string;
  backup_api_key?: string;
  clear_backup_api_key?: boolean;
  enable_char_reference?: boolean;
  enable_user_char_reference?: boolean;
  char_reference_strength?: number;
  char_reference_fidelity?: number;
}

export interface GptImageConfigPatch {
  base_url?: string;
  api_key?: string;
  clear_api_key?: boolean;
  model?: string;
  api_mode?: GptImageApiMode | string;
  size?: string;
  quality?: string;
  output_format?: string;
  background?: string;
  proxy_url?: string;
}

export interface ImageGenConfigUpdatePayload {
  enabled?: boolean;
  active_backend?: ImageGenBackend;
  cache_max_mb?: number;
  request_timeout?: number;
  sta1n?: Sta1nConfigPatch;
  nai_native?: NaiNativeConfigPatch;
  gpt_image?: GptImageConfigPatch;
  artist_preset?: string;
  custom_artist?: string;
  enable_artist_slots?: boolean;
  artist_slots?: ArtistSlot[];
  active_artist_slot?: string;
  negative_prompt?: string;
  resolution?: string;
  steps?: number;
  scale?: number;
  cfg_rescale?: number;
  sampler?: string;
  noise_schedule?: string;
  seed?: number;
}

export interface GeneratedImageAsset {
  asset_id: string;
  url: string;
  etag: string | null;
  width: number | null;
  height: number | null;
  mime_type: string;
  bytes: number;
}

export interface ImageGenTestRequest {
  prompt: string;
  backend?: ImageGenBackend;
  negative_prompt?: string;
  overrides?: Record<string, unknown>;
  character_id?: string | null;
}

export interface ImageGenTestResponse extends CharReferenceStatusFields {
  ok: boolean;
  backend: ImageGenBackend | string;
  model: string;
  final_prompt: string;
  negative_prompt: string;
  seed: number | null;
  elapsed_ms: number;
  images: GeneratedImageAsset[];
  error?: string | null;
}

export interface ImageGenQuotaRequest {
  base_url?: string;
  token?: string;
  bypass_system_proxy?: boolean;
}

export interface ImageGenQuotaResponse {
  ok: boolean;
  value: number | null;
  balance: number | null;
  enabled: boolean | null;
  message: string;
}

export interface ImageGenHistoryItem extends CharReferenceStatusFields {
  id: string;
  asset_id: string;
  url: string;
  asset_url: string;
  etag: string | null;
  backend_type: ImageGenBackend | string;
  model_id: string;
  prompt: string;
  negative_prompt?: string;
  width: number | null;
  height: number | null;
  seed: number | null;
  mime_type: string;
  bytes: number;
  kind: ImageGenKind | string;
  pinned: boolean;
  character_id: string | null;
  character_name?: string | null;
  message_id: number | null;
  room_key?: string | null;
  message_recalled?: boolean;
  created_at: string;
}

export interface ImageGenHistoryQuery {
  limit?: number;
  offset?: number;
  character_id?: string;
  kind?: string;
  backend_type?: string;
  pinned?: boolean;
  q?: string;
}

export interface ImageGenHistoryPage {
  items: ImageGenHistoryItem[];
  total: number;
  has_more: boolean;
  total_bytes: number;
  count: number;
}

export interface ImageGenDeleteAssetResponse {
  ok: boolean;
  deleted: boolean;
  asset_id: string;
  freed_bytes: number;
}

export interface ImageGenClearAssetsResponse {
  ok: boolean;
  deleted_count: number;
  freed_bytes: number;
}

// --- Built-in Defaults & Fallback Presets ---

export const DEFAULT_IMAGE_GEN_PROXY_URL = 'socks5h://127.0.0.1:1080';

export const DEFAULT_NEGATIVE_PROMPT =
  'lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, artist name, bad feet, poorly drawn hands, poorly drawn face, mutation, deformed, extra limbs, extra fingers, fewer fingers, long neck, cross-eyed, polar lowres, bad body, bad proportions, gross proportions, missing arms, missing legs, extra arms, extra legs';

export const FALLBACK_ARTIST_PRESETS: ArtistPreset[] = [
  {
    id: 'kr_fresh',
    label: '韩漫小清新',
    tags: 'best quality, amazing quality, very aesthetic, absurdres, year 2024, clean lineart, soft cel shading, fresh pastel colors, luminous eyes, airy soft lighting, korean manhwa style',
  },
  {
    id: 'comic_doujin',
    label: '漫画同人',
    tags: 'best quality, amazing quality, very aesthetic, absurdres, year 2024, crisp ink lineart, expressive anime illustration, vibrant cel shading, doujinshi cover aesthetic, dynamic highlights',
  },
  {
    id: 'aesthetic_25d',
    label: '2.5D唯美',
    tags: 'best quality, amazing quality, very aesthetic, absurdres, year 2024, semi-realistic anime, painterly rendering, volumetric lighting, delicate hair strands, glossy highlights, cinematic depth of field',
  },
  {
    id: 'aesthetic_25d_loli',
    label: '2.5D 唯美厚涂',
    tags: 'best quality, amazing quality, very aesthetic, absurdres, year 2024, soft painterly 2.5d, porcelain lighting, pastel watercolor glow, delicate fairy-tale aesthetic, fine lace details, gentle bokeh',
  },
  {
    id: 'anime_doujin',
    label: '日系厚涂精绘',
    tags: 'best quality, amazing quality, very aesthetic, absurdres, year 2024, modern anime key visual, sharp lineart, rich gradient shading, luminous rim light, high contrast anime coloring',
  },
  {
    id: 'galgame',
    label: 'GalGame',
    tags: 'best quality, amazing quality, very aesthetic, absurdres, year 2024, visual novel cg, galgame illustration, bishoujo game art, soft bloom lighting, clean anime lineart, romantic atmosphere',
  },
];

export function buildDefaultArtistSlots(
  presets: ArtistPreset[] = FALLBACK_ARTIST_PRESETS,
): ArtistSlot[] {
  return presets.map((preset, idx) => ({
    id: String(idx + 1),
    name: preset.label,
    model: '',
    artists: preset.tags,
  }));
}

export const FALLBACK_DEFAULT_ARTIST_SLOTS: ArtistSlot[] = buildDefaultArtistSlots(
  FALLBACK_ARTIST_PRESETS,
);

export const FALLBACK_NAI_RELAY_PRESETS: NaiRelayPreset[] = [
  { id: 'official', label: '官方 NAI', base_url: 'https://image.novelai.net' },
];

export const FALLBACK_IMAGE_GEN_PRESETS: ImageGenPresets = {
  artists: FALLBACK_ARTIST_PRESETS,
  default_artist_slots: FALLBACK_DEFAULT_ARTIST_SLOTS,
  default_negative_prompt: DEFAULT_NEGATIVE_PROMPT,
  nai_models: [
    'nai-diffusion-4-5-full',
    'nai-diffusion-4-5-curated',
    'nai-diffusion-5-full',
    'nai-diffusion-5-curated',
    'nai-diffusion-4-full',
    'nai-diffusion-3',
  ],
  sta1n_models: ['nai-diffusion-4-5-full', 'nai-diffusion-5-full'],
  sta1n_size_tiers: [
    '竖图',
    '横图',
    '方图',
    '2K竖图',
    '2K横图',
    '2K方图',
    '4K竖图',
    '4K横图',
    '4K方图',
  ],
  resolutions: [
    '832x1216',
    '1216x832',
    '1024x1024',
    '1024x1536',
    '1536x1024',
    '1472x1472',
    '1088x1920',
    '1920x1088',
  ],
  samplers: [
    'k_dpmpp_2m_sde',
    'k_dpmpp_2m',
    'k_dpmpp_sde',
    'k_dpmpp_2s_ancestral',
    'k_euler_ancestral',
    'k_euler',
    'k_dpm_2',
    'k_dpm_2_ancestral',
    'k_lms',
  ],
  noise_schedules: ['karras', 'native', 'exponential', 'polyexponential'],
  gpt_image_models: ['gpt-image-1', 'gpt-image-1-mini', 'gpt-image-1.5'],
  gpt_image_sizes: ['auto', '1024x1024', '1024x1536', '1536x1024'],
  gpt_image_qualities: ['auto', 'low', 'medium', 'high'],
  gpt_image_formats: ['png', 'webp', 'jpeg'],
  gpt_image_backgrounds: ['auto', 'opaque', 'transparent'],
  nai_relay_urls: FALLBACK_NAI_RELAY_PRESETS,
};

export const DEFAULT_IMAGE_GEN_CONFIG: ImageGenConfig = {
  enabled: false,
  active_backend: 'sta1n',
  cache_max_mb: 1024,
  request_timeout: 180,
  sta1n: {
    base_url: '',
    has_token: false,
    token_hint: null,
    model: 'nai-diffusion-4-5-full',
    size_tier: '竖图',
    bypass_system_proxy: true,
  },
  nai_native: {
    base_url: 'https://image.novelai.net',
    has_api_key: false,
    api_key_hint: null,
    model: 'nai-diffusion-4-5-full',
    protocol_mode: 'native_ai',
    proxy_url: DEFAULT_IMAGE_GEN_PROXY_URL,
    enable_fallback: false,
    backup_base_url: '',
    has_backup_api_key: false,
    backup_api_key_hint: null,
    enable_char_reference: true,
    enable_user_char_reference: false,
    char_reference_strength: 0.85,
    char_reference_fidelity: 0.6,
  },
  gpt_image: {
    base_url: 'https://api.openai.com',
    has_api_key: false,
    api_key_hint: null,
    model: 'gpt-image-1',
    api_mode: 'images_api',
    size: '1024x1024',
    quality: 'auto',
    output_format: 'png',
    background: 'auto',
    proxy_url: DEFAULT_IMAGE_GEN_PROXY_URL,
  },
  configured_backends: {
    nai_native: false,
    sta1n: false,
    gpt_image: false,
  },
  artist_preset: 'kr_fresh',
  custom_artist: '',
  enable_artist_slots: true,
  artist_slots: FALLBACK_DEFAULT_ARTIST_SLOTS,
  active_artist_slot: FALLBACK_DEFAULT_ARTIST_SLOTS[0]?.id ?? '1',
  negative_prompt: DEFAULT_NEGATIVE_PROMPT,
  resolution: '832x1216',
  steps: 24,
  scale: 6.0,
  cfg_rescale: 1.0,
  sampler: 'k_dpmpp_2m_sde',
  noise_schedule: 'karras',
  seed: -1,
  cache_files: 0,
  cache_bytes: 0,
  presets: FALLBACK_IMAGE_GEN_PRESETS,
};

// --- URL & Formatting Helpers ---

function cleanEtagValue(etag: string | null | undefined): string {
  if (!etag) return '';
  return etag.trim().replace(/^W\//i, '').replace(/^"+|"+$/g, '');
}

function appendCacheVersion(url: string, etag?: string | null): string {
  const version = cleanEtagValue(etag);
  if (!version || /[?&]v=/.test(url)) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}v=${encodeURIComponent(version)}`;
}

/**
 * Build an authenticated generated-image asset URL via `buildApiUrl` with `?v=${etag}` cache busting.
 */
export function getImageGenAssetUrl(
  assetIdOrUrl: string | null | undefined,
  etag?: string | null,
): string {
  const trimmed = typeof assetIdOrUrl === 'string' ? assetIdOrUrl.trim() : '';
  if (!trimmed) return '';
  const basePath =
    /^https?:\/\//i.test(trimmed) || trimmed.startsWith('/')
      ? buildApiUrl(trimmed)
      : buildApiUrl(`/api/image-gen/assets/${encodeURIComponent(trimmed)}`);
  return appendCacheVersion(basePath, etag);
}

export function formatImageByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

// --- Defensive Normalizers ---

function asRecord(val: unknown): Record<string, unknown> {
  return val && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : {};
}

function asString(val: unknown, fallback = ''): string {
  return typeof val === 'string' ? val : fallback;
}

function asNullableString(val: unknown): string | null {
  return typeof val === 'string' && val.length > 0 ? val : null;
}

function asNumber(val: unknown, fallback: number): number {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string' && val.trim() !== '') {
    const parsed = Number(val);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

function asNullableNumber(val: unknown): number | null {
  if (val === null || val === undefined || val === '') return null;
  const parsed = Number(val);
  return Number.isFinite(parsed) ? parsed : null;
}

function asStringArray(val: unknown, fallback: string[]): string[] {
  if (!Array.isArray(val)) return fallback;
  const cleaned = val
    .map((item) => (typeof item === 'string' ? item.trim() : ''))
    .filter((item) => item.length > 0);
  return cleaned.length > 0 ? cleaned : fallback;
}

function normalizeBackend(val: unknown): ImageGenBackend {
  if (val === 'sta1n' || val === 'nai_native' || val === 'gpt_image') {
    return val;
  }
  return 'sta1n';
}

function normalizeArtistPresets(raw: unknown): ArtistPreset[] {
  if (!Array.isArray(raw)) return FALLBACK_ARTIST_PRESETS;
  const out: ArtistPreset[] = [];
  for (const item of raw) {
    const rec = asRecord(item);
    const id = asString(rec.id).trim();
    const label = asString(rec.label || rec.name).trim();
    const tags = asString(rec.tags || rec.prompt || rec.value);
    if (id && label) {
      out.push({ id, label, tags });
    }
  }
  return out.length > 0 ? out : FALLBACK_ARTIST_PRESETS;
}

function normalizeArtistSlots(
  raw: unknown,
  fallback: ArtistSlot[] = FALLBACK_DEFAULT_ARTIST_SLOTS,
): ArtistSlot[] {
  if (!Array.isArray(raw)) {
    return fallback.map((s) => ({ ...s }));
  }
  const out: ArtistSlot[] = [];
  const usedIds = new Set<string>();
  for (let i = 0; i < raw.length; i += 1) {
    const rec = asRecord(raw[i]);
    const name = asString(rec.name ?? rec.label).trim();
    if (!name) continue;
    let id = asString(rec.id).trim();
    if (!id || usedIds.has(id)) {
      let seq = i + 1;
      while (usedIds.has(String(seq))) seq += 1;
      id = String(seq);
    }
    usedIds.add(id);
    const model = asString(rec.model).trim();
    const artists = asString(rec.artists ?? rec.tags ?? rec.prompt ?? rec.value);
    out.push({ id, name, model, artists });
  }
  return out.length > 0 ? out : fallback.map((s) => ({ ...s }));
}

function normalizeRelayPresets(raw: unknown): NaiRelayPreset[] {
  if (!Array.isArray(raw)) return FALLBACK_NAI_RELAY_PRESETS;
  const out: NaiRelayPreset[] = [];
  for (let i = 0; i < raw.length; i += 1) {
    const rec = asRecord(raw[i]);
    const base_url = asString(rec.base_url || rec.url).trim();
    const label = asString(rec.label || rec.name).trim();
    const id = asString(rec.id).trim() || `relay_${i}`;
    if (base_url && label) {
      out.push({
        id,
        label,
        base_url,
        note: asNullableString(rec.note) ?? undefined,
      });
    }
  }
  return out.length > 0 ? out : FALLBACK_NAI_RELAY_PRESETS;
}

function normalizePresets(rawInput: unknown): ImageGenPresets {
  const raw = asRecord(rawInput);
  const artists = normalizeArtistPresets(raw.artists ?? raw.artist_presets);
  const fallbackDefaultSlots = buildDefaultArtistSlots(artists);
  return {
    artists,
    default_artist_slots: normalizeArtistSlots(raw.default_artist_slots, fallbackDefaultSlots),
    default_negative_prompt:
      asString(raw.default_negative_prompt ?? raw.negative_prompt) || DEFAULT_NEGATIVE_PROMPT,
    nai_models: asStringArray(raw.nai_models, FALLBACK_IMAGE_GEN_PRESETS.nai_models),
    sta1n_models: asStringArray(raw.sta1n_models, FALLBACK_IMAGE_GEN_PRESETS.sta1n_models),
    sta1n_size_tiers: asStringArray(
      raw.sta1n_size_tiers,
      FALLBACK_IMAGE_GEN_PRESETS.sta1n_size_tiers,
    ),
    resolutions: asStringArray(
      raw.resolutions ?? raw.nai_resolutions,
      FALLBACK_IMAGE_GEN_PRESETS.resolutions,
    ),
    samplers: asStringArray(
      raw.samplers ?? raw.nai_samplers,
      FALLBACK_IMAGE_GEN_PRESETS.samplers,
    ),
    noise_schedules: asStringArray(
      raw.noise_schedules ?? raw.nai_noise_schedules,
      FALLBACK_IMAGE_GEN_PRESETS.noise_schedules,
    ),
    gpt_image_models: asStringArray(
      raw.gpt_image_models,
      FALLBACK_IMAGE_GEN_PRESETS.gpt_image_models,
    ),
    gpt_image_sizes: asStringArray(
      raw.gpt_image_sizes,
      FALLBACK_IMAGE_GEN_PRESETS.gpt_image_sizes,
    ),
    gpt_image_qualities: asStringArray(
      raw.gpt_image_qualities,
      FALLBACK_IMAGE_GEN_PRESETS.gpt_image_qualities,
    ),
    gpt_image_formats: asStringArray(
      raw.gpt_image_formats ?? raw.gpt_image_output_formats,
      FALLBACK_IMAGE_GEN_PRESETS.gpt_image_formats,
    ),
    gpt_image_backgrounds: asStringArray(
      raw.gpt_image_backgrounds,
      FALLBACK_IMAGE_GEN_PRESETS.gpt_image_backgrounds,
    ),
    nai_relay_urls: normalizeRelayPresets(
      raw.nai_relay_urls ?? raw.relay_urls ?? raw.nai_relays ?? raw.nai_presets,
    ),
  };
}

export function normalizeImageGenConfig(rawInput: unknown): ImageGenConfig {
  const outer = asRecord(rawInput);
  const cfg = outer.config && typeof outer.config === 'object' ? asRecord(outer.config) : outer;
  const sta1nRaw = asRecord(cfg.sta1n);
  const naiRaw = asRecord(cfg.nai_native);
  const gptRaw = asRecord(cfg.gpt_image);
  const cacheObj = asRecord(cfg.cache ?? outer.cache ?? cfg.cache_stats ?? outer.cache_stats);
  const presets = normalizePresets(cfg.presets ?? outer.presets);
  const artist_slots = normalizeArtistSlots(cfg.artist_slots, presets.default_artist_slots);
  const rawActiveSlot = asString(cfg.active_artist_slot).trim();
  const active_artist_slot = artist_slots.some((s) => s.id === rawActiveSlot)
    ? rawActiveSlot
    : (artist_slots[0]?.id ?? '1');

  const sta1nBaseUrl = asString(sta1nRaw.base_url, '');
  const hasSta1nToken = Boolean(sta1nRaw.has_token);
  const hasNaiKey = Boolean(naiRaw.has_api_key ?? naiRaw.has_key);
  const hasGptKey = Boolean(gptRaw.has_api_key ?? gptRaw.has_key);
  const configuredRaw = asRecord(cfg.configured_backends);
  const configured_backends: ConfiguredImageGenBackends = {
    nai_native:
      configuredRaw.nai_native !== undefined ? Boolean(configuredRaw.nai_native) : hasNaiKey,
    sta1n:
      configuredRaw.sta1n !== undefined
        ? Boolean(configuredRaw.sta1n)
        : hasSta1nToken && Boolean(sta1nBaseUrl.trim()),
    gpt_image: configuredRaw.gpt_image !== undefined ? Boolean(configuredRaw.gpt_image) : hasGptKey,
  };

  return {
    enabled: Boolean(cfg.enabled),
    active_backend: normalizeBackend(cfg.active_backend),
    cache_max_mb: asNumber(cfg.cache_max_mb, 1024),
    request_timeout: asNumber(cfg.request_timeout, 180),
    sta1n: {
      base_url: sta1nBaseUrl,
      has_token: hasSta1nToken,
      token_hint: asNullableString(sta1nRaw.token_hint ?? sta1nRaw.token_masked),
      model: asString(sta1nRaw.model, 'nai-diffusion-4-5-full'),
      size_tier: asString(sta1nRaw.size_tier, '竖图'),
      bypass_system_proxy:
        sta1nRaw.bypass_system_proxy === undefined ? true : Boolean(sta1nRaw.bypass_system_proxy),
    },
    nai_native: {
      base_url: asString(naiRaw.base_url, 'https://image.novelai.net'),
      has_api_key: hasNaiKey,
      api_key_hint: asNullableString(
        naiRaw.api_key_hint ?? naiRaw.key_hint ?? naiRaw.api_key_masked,
      ),
      model: asString(naiRaw.model, 'nai-diffusion-4-5-full'),
      protocol_mode: asString(naiRaw.protocol_mode, 'native_ai') || 'native_ai',
      proxy_url: asString(naiRaw.proxy_url, DEFAULT_IMAGE_GEN_PROXY_URL),
      enable_fallback: Boolean(naiRaw.enable_fallback),
      backup_base_url: asString(naiRaw.backup_base_url, ''),
      has_backup_api_key: Boolean(naiRaw.has_backup_api_key),
      backup_api_key_hint: asNullableString(
        naiRaw.backup_api_key_hint ?? naiRaw.backup_api_key_masked,
      ),
      enable_char_reference:
        naiRaw.enable_char_reference === undefined ? true : Boolean(naiRaw.enable_char_reference),
      enable_user_char_reference:
        naiRaw.enable_user_char_reference === undefined
          ? false
          : Boolean(naiRaw.enable_user_char_reference),
      char_reference_strength: asNumber(naiRaw.char_reference_strength, 0.85),
      char_reference_fidelity: asNumber(naiRaw.char_reference_fidelity, 0.6),
    },
    gpt_image: {
      base_url: asString(gptRaw.base_url, 'https://api.openai.com'),
      has_api_key: hasGptKey,
      api_key_hint: asNullableString(
        gptRaw.api_key_hint ?? gptRaw.key_hint ?? gptRaw.api_key_masked,
      ),
      model: asString(gptRaw.model, 'gpt-image-1'),
      api_mode: asString(gptRaw.api_mode, 'images_api') || 'images_api',
      size: asString(gptRaw.size, '1024x1024'),
      quality: asString(gptRaw.quality, 'auto'),
      output_format: asString(gptRaw.output_format, 'png'),
      background: asString(gptRaw.background, 'auto'),
      proxy_url: asString(gptRaw.proxy_url, DEFAULT_IMAGE_GEN_PROXY_URL),
    },
    configured_backends,
    artist_preset: asString(cfg.artist_preset, 'kr_fresh') || 'kr_fresh',
    custom_artist: asString(cfg.custom_artist, ''),
    enable_artist_slots:
      cfg.enable_artist_slots === undefined ? true : Boolean(cfg.enable_artist_slots),
    artist_slots,
    active_artist_slot,
    negative_prompt:
      cfg.negative_prompt !== undefined
        ? asString(cfg.negative_prompt, '')
        : presets.default_negative_prompt,
    resolution: asString(cfg.resolution, '832x1216'),
    steps: asNumber(cfg.steps, 24),
    scale: asNumber(cfg.scale, 6.0),
    cfg_rescale: asNumber(cfg.cfg_rescale, 1.0),
    sampler: asString(cfg.sampler, 'k_dpmpp_2m_sde'),
    noise_schedule: asString(cfg.noise_schedule, 'karras'),
    seed: asNumber(cfg.seed, -1),
    cache_files: asNumber(
      cfg.cache_files ?? cacheObj.cache_files ?? cfg.cache_asset_count ?? cacheObj.files,
      0,
    ),
    cache_bytes: asNumber(
      cfg.cache_bytes ?? cacheObj.cache_bytes ?? cfg.cache_used_bytes ?? cacheObj.bytes,
      0,
    ),
    presets,
  };
}

export function normalizeGeneratedImageAsset(rawInput: unknown): GeneratedImageAsset {
  const raw = asRecord(rawInput);
  const assetId = asString(raw.asset_id ?? raw.id);
  const etag = asNullableString(raw.etag);
  const rawUrl = asNullableString(raw.url);
  const url = rawUrl
    ? getImageGenAssetUrl(rawUrl, etag)
    : assetId
      ? getImageGenAssetUrl(assetId, etag)
      : '';
  return {
    asset_id: assetId,
    url,
    etag,
    width: asNullableNumber(raw.width),
    height: asNullableNumber(raw.height),
    mime_type: asString(raw.mime_type ?? raw.mime, 'image/png'),
    bytes: asNumber(raw.bytes ?? raw.byte_size, 0),
  };
}

export function normalizeImageGenTestResponse(rawInput: unknown): ImageGenTestResponse {
  const raw = asRecord(rawInput);
  const imagesRaw = Array.isArray(raw.images) ? raw.images : [];
  return {
    ok: raw.ok === undefined ? imagesRaw.length > 0 : Boolean(raw.ok),
    backend: asString(raw.backend ?? raw.backend_type, 'sta1n'),
    model: asString(raw.model ?? raw.model_id, ''),
    final_prompt: asString(raw.final_prompt ?? raw.prompt, ''),
    negative_prompt: asString(raw.negative_prompt, ''),
    seed: asNullableNumber(raw.seed),
    elapsed_ms: asNumber(raw.elapsed_ms, 0),
    images: imagesRaw.map(normalizeGeneratedImageAsset).filter((img) => Boolean(img.asset_id || img.url)),
    error: asNullableString(raw.error),
    ...extractCharReferenceFields(raw),
  };
}

export function normalizeImageGenQuotaResponse(rawInput: unknown): ImageGenQuotaResponse {
  const raw = asRecord(rawInput);
  const data = raw.data && typeof raw.data === 'object' ? asRecord(raw.data) : raw;
  return {
    ok: Boolean(raw.ok),
    value: asNullableNumber(raw.value ?? data.value),
    balance: asNullableNumber(raw.balance ?? data.balance),
    enabled:
      raw.enabled !== undefined
        ? Boolean(raw.enabled)
        : data.enabled !== undefined
          ? Boolean(data.enabled)
          : null,
    message: asString(raw.message ?? raw.error, ''),
  };
}

export function normalizeImageGenHistoryItem(rawInput: unknown): ImageGenHistoryItem {
  const raw = asRecord(rawInput);
  const assetId = asString(raw.asset_id ?? raw.id);
  const etag = asNullableString(raw.etag);
  const rawUrl = asNullableString(raw.asset_url ?? raw.url);
  const resolvedUrl = rawUrl
    ? getImageGenAssetUrl(rawUrl, etag)
    : assetId
      ? getImageGenAssetUrl(assetId, etag)
      : '';
  const kind = asString(raw.kind, 'unknown').trim() || 'unknown';
  return {
    id: asString(raw.id ?? raw.asset_id),
    asset_id: assetId,
    url: resolvedUrl,
    asset_url: resolvedUrl,
    etag,
    backend_type: asString(raw.backend_type ?? raw.backend, 'sta1n'),
    model_id: asString(raw.model_id ?? raw.model, ''),
    prompt: asString(raw.prompt, ''),
    negative_prompt: asString(raw.negative_prompt, ''),
    width: asNullableNumber(raw.width),
    height: asNullableNumber(raw.height),
    seed: asNullableNumber(raw.seed),
    mime_type: asString(raw.mime_type ?? raw.mime, 'image/png'),
    bytes: asNumber(raw.bytes ?? raw.byte_size, 0),
    kind,
    pinned: Boolean(raw.pinned),
    character_id: asNullableString(raw.character_id),
    character_name: asNullableString(raw.character_name),
    message_id: asNullableNumber(raw.message_id),
    room_key: asNullableString(raw.room_key),
    message_recalled: Boolean(raw.message_recalled),
    created_at: asString(raw.created_at, ''),
    ...extractCharReferenceFields(raw),
  };
}

// --- REST Client Functions ---

export async function getImageGenConfig(): Promise<ImageGenConfig> {
  const raw = await apiRequest<unknown>('/api/image-gen/config');
  return normalizeImageGenConfig(raw);
}

export async function updateImageGenConfig(
  payload: ImageGenConfigUpdatePayload,
): Promise<ImageGenConfig> {
  const raw = await apiRequest<unknown>('/api/image-gen/config', {
    method: 'PUT',
    body: JSON.stringify(payload),
  });
  return normalizeImageGenConfig(raw);
}

export async function testImageGen(
  payload: ImageGenTestRequest,
): Promise<ImageGenTestResponse> {
  const raw = await apiRequest<unknown>('/api/image-gen/test', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return normalizeImageGenTestResponse(raw);
}

export async function querySta1nQuota(
  payload?: ImageGenQuotaRequest,
): Promise<ImageGenQuotaResponse> {
  const raw = await apiRequest<unknown>('/api/image-gen/quota', {
    method: 'POST',
    body: JSON.stringify(payload ?? {}),
  });
  return normalizeImageGenQuotaResponse(raw);
}

export async function getImageGenHistory(
  queryOrLimit?: number | ImageGenHistoryQuery,
): Promise<ImageGenHistoryPage> {
  const query: ImageGenHistoryQuery =
    typeof queryOrLimit === 'number'
      ? { limit: queryOrLimit }
      : queryOrLimit && typeof queryOrLimit === 'object'
        ? queryOrLimit
        : {};
  const qs = new URLSearchParams();
  if (typeof query.limit === 'number' && Number.isFinite(query.limit) && query.limit > 0) {
    qs.set('limit', String(Math.round(query.limit)));
  }
  if (typeof query.offset === 'number' && Number.isFinite(query.offset) && query.offset >= 0) {
    qs.set('offset', String(Math.round(query.offset)));
  }
  if (typeof query.character_id === 'string' && query.character_id.trim()) {
    qs.set('character_id', query.character_id.trim());
  }
  if (typeof query.kind === 'string' && query.kind.trim()) {
    qs.set('kind', query.kind.trim());
  }
  if (typeof query.backend_type === 'string' && query.backend_type.trim()) {
    qs.set('backend_type', query.backend_type.trim());
  }
  if (typeof query.pinned === 'boolean') {
    qs.set('pinned', query.pinned ? 'true' : 'false');
  }
  if (typeof query.q === 'string' && query.q.trim()) {
    qs.set('q', query.q.trim());
  }

  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const raw = await apiRequest<unknown>(`/api/image-gen/history${suffix}`);
  const outer = asRecord(raw);
  const list = Array.isArray(raw)
    ? raw
    : Array.isArray(outer.items)
      ? outer.items
      : Array.isArray(outer.history)
        ? outer.history
        : Array.isArray(outer.images)
          ? outer.images
          : [];
  const items = list
    .map(normalizeImageGenHistoryItem)
    .filter((item) => Boolean(item.asset_id));
  const offset =
    typeof query.offset === 'number' && Number.isFinite(query.offset) && query.offset > 0
      ? Math.round(query.offset)
      : 0;
  const total = asNumber(outer.total, items.length);
  const has_more =
    outer.has_more !== undefined ? Boolean(outer.has_more) : offset + items.length < total;
  const total_bytes = asNumber(
    outer.total_bytes,
    items.reduce((acc, item) => acc + (item.bytes || 0), 0),
  );
  const count = asNumber(outer.count, total);

  return {
    items,
    total,
    has_more,
    total_bytes,
    count,
  };
}

export async function setImageGenAssetPinned(
  assetId: string,
  pinned: boolean,
): Promise<ImageGenHistoryItem> {
  const raw = await apiRequest<unknown>(
    `/api/image-gen/assets/${encodeURIComponent(assetId)}`,
    {
      method: 'PATCH',
      body: JSON.stringify({ pinned }),
    },
  );
  const outer = asRecord(raw);
  return normalizeImageGenHistoryItem(outer.item ?? outer);
}

export async function deleteImageGenAsset(
  assetId: string,
): Promise<ImageGenDeleteAssetResponse> {
  const raw = asRecord(
    await apiRequest<unknown>(`/api/image-gen/assets/${encodeURIComponent(assetId)}`, {
      method: 'DELETE',
    }),
  );
  return {
    ok: raw.ok === undefined ? true : Boolean(raw.ok),
    deleted: raw.deleted === undefined ? true : Boolean(raw.deleted),
    asset_id: asString(raw.asset_id ?? raw.deleted_id, assetId),
    freed_bytes: asNumber(raw.freed_bytes, 0),
  };
}

export async function clearImageGenAssets(
  includePinned = false,
): Promise<ImageGenClearAssetsResponse> {
  const suffix = includePinned ? '?include_pinned=true' : '';
  const raw = asRecord(
    await apiRequest<unknown>(`/api/image-gen/assets${suffix}`, {
      method: 'DELETE',
    }),
  );
  return {
    ok: raw.ok === undefined ? true : Boolean(raw.ok),
    deleted_count: asNumber(raw.deleted_count ?? raw.deleted_assets ?? raw.deleted, 0),
    freed_bytes: asNumber(raw.freed_bytes, 0),
  };
}

export const imageGenApi = {
  getConfig: getImageGenConfig,
  updateConfig: updateImageGenConfig,
  testGenerate: testImageGen,
  queryQuota: querySta1nQuota,
  getHistory: getImageGenHistory,
  setAssetPinned: setImageGenAssetPinned,
  deleteAsset: deleteImageGenAsset,
  clearAssets: clearImageGenAssets,
  getAssetUrl: getImageGenAssetUrl,
};
